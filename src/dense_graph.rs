//! Reuse a predictor's GPU command graph for recurring input sizes.

use std::{
    any::{Any, TypeId},
    collections::VecDeque,
    sync::{
        Mutex, OnceLock,
        atomic::{AtomicU64, Ordering},
    },
};

use burn::{
    backend::{Backend, BackendGraph, Dispatch},
    tensor::{Device, Tensor as BurnTensor},
};
use burn_fusion::custom::StreamId;
use burn_wgpu::{CubeBackend, CubeTensor, Wgpu};
use cubecl::prelude::*;

use crate::{LetterboxedImage, ModelId, Result, models::decode::GraphGrid};

// The limit is shared by every predictor using the private runtime. The measured depth
// graphs guard considerably more allocator memory than their input/output tensors alone.
const MAX_GRAPHS: usize = 4;
const MAX_RESERVED: u64 = 512 << 20;
const HISTORY: usize = 12;

struct Runtime {
    device: Device,
    stream: StreamId,
    cache: Mutex<Cache>,
    budget: u64,
}

impl Runtime {
    fn with<T>(&self, f: impl FnOnce(&mut Cache) -> T) -> T {
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        self.stream.executes(|| f(&mut cache))
    }
}

static RUNTIME: OnceLock<Option<Runtime>> = OnceLock::new();

pub(super) fn prepare_adapter(model: ModelId) -> Option<String> {
    runtime(model).map(|runtime| crate::adapter_description(&runtime.device))
}

fn runtime(model: ModelId) -> Option<&'static Runtime> {
    if !matches!(
        model,
        ModelId::Yolo26NSem
            | ModelId::Yolo26NDepth
            | ModelId::Yolo26N
            | ModelId::Yolo26NCls
            | ModelId::Yolo11NCls
            | ModelId::Yolov8NCls
            | ModelId::Yolo12N
            | ModelId::Yolov10N
            | ModelId::Yolov8N
            | ModelId::Yolo11N
            | ModelId::Yolov8NSeg
            | ModelId::Yolo11NSeg
            | ModelId::Yolo26NSeg
    ) {
        return None;
    }
    RUNTIME.get_or_init(create_runtime).as_ref()
}

#[cfg(all(not(target_os = "macos"), not(target_family = "wasm")))]
fn configured_device(memory: burn_wgpu::MemoryConfiguration) -> Option<Device> {
    use burn::tensor::wgpu::{WgpuSetup, wgpu};
    let setup = crate::default_gpu_setup()?;
    if setup.backend != wgpu::Backend::Vulkan {
        return None;
    }
    // Sharing a native Device/Queue or using a caller-owned CubeCL runtime would let a
    // concurrent host upload land in the same pooled stream while it is recording.
    let (device, queue) = cubecl::future::reader::read_sync(
        cubecl::wgpu::vulkan::try_request_vulkan_device(&setup.adapter),
    )
    .ok()??;
    Device::wgpu_options()
        .memory_config(memory)
        .setup(WgpuSetup {
            device,
            queue,
            ..setup.clone()
        })
        .init()
        .ok()
}

// Distillation records one gradient graph at a time. Its allocation plan
// needs the standard pool so temporary buffers can be reused across steps.
#[cfg(all(feature = "training", not(target_os = "macos")))]
pub(crate) fn private_device() -> Option<Device> {
    configured_device(burn_wgpu::MemoryConfiguration::default())
}

#[cfg(target_os = "macos")]
pub(crate) fn private_device() -> Option<Device> {
    None
}

// On a fresh process acquire only the private Vulkan queue. If an adapter
// override or a public setup exists, let CubeCL resolve the same adapter.
#[cfg(not(target_os = "macos"))]
fn inference_device() -> Option<Device> {
    use burn::tensor::wgpu::{WgpuSetup, wgpu};
    if !wgpu::Instance::enabled_backend_features().contains(wgpu::Backends::VULKAN) {
        return None;
    }
    if crate::DEFAULT_GPU_SETUP.get().is_some()
        || std::env::var_os("CUBECL_WGPU_DEFAULT_DEVICE").is_some()
    {
        // Multiple recorded shapes must retain distinct allocation pages.
        return configured_device(burn_wgpu::MemoryConfiguration::ExclusivePages);
    }
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter =
        cubecl::future::reader::read_sync(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .ok()?;
    if adapter.get_info().device_type == wgpu::DeviceType::Cpu {
        return None;
    }
    let (device, queue) = cubecl::future::reader::read_sync(
        cubecl::wgpu::vulkan::try_request_vulkan_device(&adapter),
    )
    .ok()??;
    Device::wgpu_options()
        .memory_config(burn_wgpu::MemoryConfiguration::ExclusivePages)
        .setup(WgpuSetup {
            instance,
            adapter,
            device,
            queue,
            backend: wgpu::Backend::Vulkan,
        })
        .init()
        .ok()
}

fn create_runtime() -> Option<Runtime> {
    #[cfg(not(target_os = "macos"))]
    let device = inference_device()?;
    #[cfg(target_os = "macos")]
    let device = private_device()?;
    Some(Runtime {
        budget: device
            .description()
            .and_then(|d| d.max_memory)
            .map_or(MAX_RESERVED, |n| MAX_RESERVED.min(n / 8)),
        device,
        stream: StreamId::allocate(),
        cache: Mutex::default(),
    })
}

pub(super) struct Session {
    runtime: &'static Runtime,
    owner: u64,
}

impl Session {
    pub(super) fn load<T>(
        model: ModelId,
        f: impl FnOnce(Device) -> Result<T>,
    ) -> Result<(T, Option<Self>)> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let Some(runtime) = runtime(model) else {
            return Ok((f(crate::default_wgpu_device().0)?, None));
        };
        let owner = NEXT.fetch_add(1, Ordering::Relaxed);
        let value = runtime.with(|cache| -> Result<_> {
            let value = f(runtime.device.clone())?;
            runtime.device.sync()?;
            while !cache.entries.is_empty() && runtime.over_budget() {
                cache.entries.pop_front();
                runtime.device.memory_cleanup();
            }
            Ok(value)
        })?;
        Ok((value, Some(Self { runtime, owner })))
    }

    pub(super) fn run<T>(&self, f: impl FnOnce(Run<'_>) -> T) -> T {
        self.runtime.with(|cache| {
            f(Run {
                session: self,
                cache,
            })
        })
    }

    pub(super) fn predict<T>(
        &self,
        prepare: impl FnOnce() -> Result<(LetterboxedImage, BurnTensor<4>)>,
        forward: impl Fn(BurnTensor<4>) -> BurnTensor<4>,
        project: impl FnOnce(LetterboxedImage, [usize; 2], BurnTensor<4>) -> Result<T>,
    ) -> Result<T> {
        self.runtime.with(|cache| {
            let (prepared, input) = prepare()?;
            let [_, _, h, w] = input.dims();
            let out = cache.forward(self, input, forward)?;
            // Hold the session until the CPU has read the projected output. A later call can
            // now overwrite its canvas and replay into the same result buffer on this stream.
            let result = project(prepared, [w, h], out);
            if result.is_err() {
                self.runtime.device.sync()?;
            }
            result
        })
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        self.runtime.with(|cache| {
            cache.entries.retain(|entry| entry.key.0 != self.owner);
            cache.retry.retain(|(key, _)| key.0 != self.owner);
            // Destroy the underlying WGPU graphs before the caller can drop or reload weights.
            let _ = self.runtime.device.sync();
            self.runtime.device.memory_cleanup();
        });
    }
}

pub(super) struct Run<'a> {
    session: &'a Session,
    cache: &'a mut Cache,
}

impl Run<'_> {
    pub(super) fn forward<T: Clone + Send + 'static>(
        &mut self,
        input: BurnTensor<4>,
        f: impl Fn(BurnTensor<4>) -> T,
    ) -> T {
        self.cache
            .forward(self.session, input, f)
            .expect("GPU prediction failed")
    }
}

// Full NCHW dimensions distinguish batch sizes. The output type separates
// the plain box branch from the mask branch of the very same predictor.
type Key = (u64, [usize; 4], TypeId);

struct Entry {
    graph: BackendGraph<Dispatch>,
    canvas: CubeTensor,
    output: Box<dyn Any + Send>,
    _grid: GraphGrid,
    key: Key,
    last_used: u64,
}

#[derive(Default)]
struct Cache {
    entries: VecDeque<Entry>,
    retry: VecDeque<(Key, u64)>,
    calls: u64,
}

impl Cache {
    fn back_off(&mut self, key: Key, until: u64) {
        if self.retry.len() == HISTORY {
            self.retry.pop_front();
        }
        self.retry.push_back((key, until));
    }

    fn forward<T: Clone + Send + 'static>(
        &mut self,
        session: &Session,
        input: BurnTensor<4>,
        forward: impl Fn(BurnTensor<4>) -> T,
    ) -> Result<T> {
        let runtime = session.runtime;
        let key = (session.owner, input.dims(), TypeId::of::<T>());
        // Avoid retaining the larger activation sets of offline batches.
        if input.dims()[0] > 4 {
            return Ok(forward(input));
        }
        self.calls = self.calls.saturating_add(1);
        let device = &runtime.device;
        if let Some(i) = self.entries.iter().position(|e| e.key == key) {
            let mut entry = self.entries.remove(i).unwrap();
            if let Some(x) = resolve(input.clone())?
                && x.meta.strides() == entry.canvas.meta.strides()
                && x.is_contiguous_buffer()
                && x.is_nonoverlapping()
            {
                let client = x.client.clone();
                let dim = CubeDim::new_1d(256);
                refresh::launch(
                    &client,
                    cubecl::calculate_cube_count_elemwise(
                        &client,
                        x.meta.shape().num_elements(),
                        dim,
                    ),
                    dim,
                    x.into_tensor_arg(),
                    entry.canvas.clone().into_tensor_arg(),
                );
                // The private stream owns all reads/writes; the stored graph and canvas are
                // alive, and the predictor retains its weights until Session drops its entries.
                if unsafe { Dispatch::graph_replay(device.as_dispatch(), &entry.graph) }.is_ok() {
                    entry.last_used = self.calls;
                    let output = entry
                        .output
                        .downcast_ref::<T>()
                        .expect("graph key includes the output type")
                        .clone();
                    self.entries.push_back(entry);
                    return Ok(output);
                }
            }
            // A new physical layout or failed replay must not feed stale cached values.
            self.back_off(key, self.calls.saturating_add(HISTORY as u64));
            return Ok(forward(input));
        }
        if let Some(i) = self.retry.iter().position(|(k, _)| *k == key) {
            if self.calls < self.retry[i].1 {
                return Ok(forward(input));
            }
            self.retry.remove(i);
        }
        // A stream alternating more shapes than fit should keep its recurrent graphs. A
        // sustained change of shape eventually displaces the least recently used entry.
        if self.entries.len() == MAX_GRAPHS || runtime.over_budget() {
            if self
                .entries
                .front()
                .is_some_and(|e| self.calls - e.last_used <= HISTORY as u64)
            {
                return Ok(forward(input));
            }
            self.entries.pop_front();
            device.memory_cleanup();
        }
        if runtime.over_budget() {
            return Ok(forward(input));
        }
        let Some(canvas) = resolve(input.clone())? else {
            return Ok(forward(input));
        };
        if canvas.meta.is_tiled()
            || canvas.required_address_type() != AddressType::U32
            || !canvas.is_contiguous_buffer()
            || !canvas.is_nonoverlapping()
        {
            return Ok(forward(input));
        }
        // Planning compiles the kernels and initializes the decode grid. Recording
        // does not execute them, so replay once on the original canvas.
        let mut grid = GraphGrid::default();
        let captured = grid.bind(|| {
            let record = || capture(device, || forward(input.clone()));
            // The first capture can encounter one-time setup on the device.
            // Retry once while this shape and its grid are still live.
            record().or_else(record)
        });
        if let Some((graph, output)) = captured {
            // Return unused setup pages before checking the graph budget. Keeping
            // them until CubeCL's periodic sweep can stall a later prediction.
            device.memory_cleanup();
            // SAFETY: the private stream owns the input, grid and output. The cache
            // keeps them alive with the graph and the session retains its weights.
            if !runtime.over_budget()
                && unsafe { Dispatch::graph_replay(device.as_dispatch(), &graph) }.is_ok()
            {
                self.entries.push_back(Entry {
                    graph,
                    canvas,
                    output: Box::new(output.clone()),
                    _grid: grid,
                    key,
                    last_used: self.calls,
                });
                return Ok(output);
            }
            self.back_off(key, self.calls.saturating_add(HISTORY as u64));
        } else {
            self.back_off(key, u64::MAX);
        }
        Ok(forward(input))
    }
}

impl Runtime {
    fn over_budget(&self) -> bool {
        self.device
            .measure_memory()
            .is_none_or(|m| m.usage.bytes_reserved > self.budget)
    }
}

pub(crate) fn resolve(input: BurnTensor<4>) -> Result<Option<CubeTensor>> {
    let Ok(x) = input.try_into_primitive::<Wgpu>() else {
        return Ok(None);
    };
    Ok(Some(
        x.client.clone().resolve_tensor_float::<CubeBackend>(x)?,
    ))
}

pub(crate) fn capture<T>(
    device: &Device,
    forward: impl Fn() -> T,
) -> Option<(BackendGraph<Dispatch>, T)> {
    let d = device.as_dispatch();
    Dispatch::graph_prepare(d).ok()?;
    struct Close<'a>(Option<&'a Device>);
    impl Drop for Close<'_> {
        fn drop(&mut self) {
            if let Some(d) = self.0.take() {
                let _ = Dispatch::graph_stop_capture(d.as_dispatch());
            }
        }
    }
    let mut close = Close(Some(device));
    // Keep the output live through the drain so fusion cannot elide it.
    // The WGPU allocation plan settles in one run.
    let planned = forward();
    let settled = Dispatch::graph_end_run(d).ok()?;
    drop(planned);
    if !settled {
        return None;
    }
    Dispatch::graph_start_capture(d).ok()?;
    let output = forward();
    close.0 = None;
    Dispatch::graph_stop_capture(d).ok().map(|g| (g, output))
}

#[cube(launch)]
fn refresh(source: &Tensor<f32>, canvas: &mut Tensor<f32>) {
    if ABSOLUTE_POS < canvas.len() {
        canvas[ABSOLUTE_POS] = source[ABSOLUTE_POS];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;
    use std::sync::Barrier;

    fn check(session: &Session, size: usize, value: f32, bias: f32) {
        let device = &session.runtime.device;
        let source = image::DynamicImage::new_rgb8(1, 1);
        session
            .predict(
                || {
                    let geom = LetterboxedImage::ultralytics(&source, 1, 1);
                    let data = TensorData::new(vec![value; size * size], [1, 1, size, size]);
                    Ok((geom, BurnTensor::from_data(data, device)))
                },
                |x| x * 2. + bias,
                |_, _, out| {
                    assert!(
                        out.into_data()
                            .iter::<f32>()
                            .all(|v| v == value * 2. + bias)
                    );
                    Ok(())
                },
            )
            .unwrap();
    }

    #[test]
    #[ignore = "requires a WGPU device"]
    fn wgpu_replay_distinguishes_batch_size_and_output_branch() {
        let (_, Some(session)) = Session::load(ModelId::Yolo26NSeg, |_| Ok(())).unwrap() else {
            return;
        };
        let device = &session.runtime.device;
        for value in [2., 7., -4., 11.] {
            for n in [1, 4] {
                session.run(|mut run| {
                    let upload = || {
                        BurnTensor::<4>::from_data(
                            TensorData::new(vec![value; n * 16], [n, 1, 4, 4]),
                            device,
                        )
                    };
                    let read = |x: BurnTensor<4>, expected: f32| {
                        assert_eq!(x.dims(), [n, 1, 4, 4]);
                        assert!(x.into_data().iter::<f32>().all(|v| v == expected));
                    };
                    let (a, b) = run.forward(upload(), |x| (x.clone() * 2., x + 1.));
                    read(a, value * 2.);
                    read(b, value + 1.);
                    read(run.forward(upload(), |x| x - 3.), value - 3.);
                });
            }
        }
        session.runtime.with(|cache| {
            if !session.runtime.over_budget() {
                assert_eq!(
                    cache
                        .entries
                        .iter()
                        .filter(|e| e.key.0 == session.owner)
                        .count(),
                    4
                );
            }
        });
    }

    #[test]
    #[ignore = "requires a WGPU device"]
    fn wgpu_dense_graph_isolates_uploads_owners_and_releases_evicted_graphs() {
        let public = crate::default_wgpu_device().0;
        let (_, Some(a)) = Session::load(ModelId::Yolo26NSem, |_| Ok(())).unwrap() else {
            return; // A software or non-Vulkan adapter can legitimately use eager prediction.
        };
        assert_ne!(a.runtime.device, public);
        let (_, Some(b)) = Session::load(ModelId::Yolo26NDepth, |_| Ok(())).unwrap() else {
            unreachable!()
        };
        let runtime = a.runtime;
        let live = |id| runtime.with(|c| c.entries.iter().filter(|e| e.key.0 == id).count());
        let gate = Barrier::new(2);
        std::thread::scope(|s| {
            s.spawn(|| {
                gate.wait();
                for i in 0..64 {
                    let data = TensorData::new(vec![i as f32; 32], [32]);
                    let out = BurnTensor::<1>::from_data(data, &public) + 1.;
                    assert!(out.into_data().iter::<f32>().all(|v| v == (i + 1) as f32));
                }
            });
            gate.wait();
            for i in 0..3 {
                check(&a, 8, i as f32, 1.);
                check(&b, 8, i as f32, 2.);
            }
        });
        if live(a.owner) == 0 {
            // Constrained adapters can exceed the private cache budget even on a small capture.
            assert!(
                runtime.over_budget(),
                "expected a cached graph on the private Vulkan runtime"
            );
            return;
        }
        assert_eq!(live(b.owner), 1);
        for size in [9, 10] {
            for i in 0..2 {
                check(&a, size, i as f32, 1.);
            }
        }
        assert_eq!(runtime.with(|c| c.entries.len()), MAX_GRAPHS);
        let oldest = runtime.with(|c| c.entries.front().unwrap().key);
        for i in 0..HISTORY + 3 {
            check(&b, 11, i as f32, 2.);
        }
        runtime.with(|cache| {
            assert_eq!(cache.entries.len(), MAX_GRAPHS);
            assert!(cache.entries.iter().all(|e| e.key != oldest));
            assert!(
                cache
                    .entries
                    .iter()
                    .any(|e| e.key.0 == b.owner && e.key.1 == [1, 1, 11, 11])
            );
        });
        let (old_a, old_b) = (a.owner, b.owner);
        let before = runtime.device.measure_memory().unwrap().usage;
        drop(a);
        assert_eq!(live(old_a), 0);
        check(&b, 11, 27., 2.);
        drop(b);
        assert_eq!(live(old_b), 0);
        assert!(runtime.device.measure_memory().unwrap().usage.bytes_in_use < before.bytes_in_use);
        let (_, Some(again)) = Session::load(ModelId::Yolo26NSem, |_| Ok(())).unwrap() else {
            unreachable!()
        };
        for v in [3., 9., 7.] {
            check(&again, 8, v, -1.);
        }
    }
}
