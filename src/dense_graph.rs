//! Reuse a dense predictor's GPU command graph for recurring input sizes.

use std::{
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

use crate::{LetterboxedImage, ModelId, Result};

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

fn runtime(model: ModelId) -> Option<&'static Runtime> {
    if !matches!(model, ModelId::Yolo26NSem | ModelId::Yolo26NDepth) {
        return None;
    }
    RUNTIME.get_or_init(create_runtime).as_ref()
}

#[cfg(all(not(target_os = "macos"), not(target_family = "wasm")))]
pub(crate) fn private_device() -> Option<Device> {
    use burn::tensor::wgpu::{WgpuSetup, wgpu};
    use cubecl::config::{CubeClRuntimeConfig, RuntimeConfig, profiling::ProfilingLogLevel};
    // Per-dispatch timing inserts GPU queries that cannot be recorded in a dispatch-only graph.
    if !matches!(
        CubeClRuntimeConfig::get().profiling.logger.level,
        ProfilingLogLevel::Disabled | ProfilingLogLevel::Minimal
    ) {
        return None;
    }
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
        .setup(WgpuSetup {
            device,
            queue,
            ..setup.clone()
        })
        .init()
        .ok()
}

#[cfg(any(target_os = "macos", target_family = "wasm"))]
pub(crate) fn private_device() -> Option<Device> {
    None
}

fn create_runtime() -> Option<Runtime> {
    let device = private_device()?;
    Some(Runtime {
        budget: device
            .memory_capacity()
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

    pub(super) fn predict<T>(
        &self,
        prepare: impl FnOnce() -> Result<(LetterboxedImage, BurnTensor<4>)>,
        forward: impl Fn(BurnTensor<4>) -> BurnTensor<4>,
        project: impl FnOnce(LetterboxedImage, [usize; 2], BurnTensor<4>) -> Result<T>,
    ) -> Result<T> {
        self.runtime.with(|cache| {
            let (prepared, input) = prepare()?;
            let [_, _, h, w] = input.dims();
            let out = cache.forward(self.runtime, (self.owner, [h, w]), input, forward)?;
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
            cache.seen.retain(|(key, _)| key.0 != self.owner);
            // Destroy the underlying WGPU graphs before the caller can drop or reload weights.
            let _ = self.runtime.device.sync();
            self.runtime.device.memory_cleanup();
        });
    }
}

type Key = (u64, [usize; 2]);

struct Entry {
    graph: BackendGraph<Dispatch>,
    canvas: CubeTensor,
    output: BurnTensor<4>,
    key: Key,
    last_used: u64,
}

#[derive(Default)]
struct Cache {
    entries: VecDeque<Entry>,
    seen: VecDeque<(Key, u64)>,
    calls: u64,
}

impl Cache {
    fn remember(&mut self, key: Key, retry: u64) -> Option<u64> {
        let previous = self
            .seen
            .iter()
            .position(|&(k, _)| k == key)
            .and_then(|i| self.seen.remove(i))
            .map(|(_, retry)| retry);
        self.seen.push_back((key, retry.max(previous.unwrap_or(0))));
        if self.seen.len() > HISTORY {
            self.seen.pop_front();
        }
        previous
    }

    fn forward(
        &mut self,
        runtime: &Runtime,
        key: Key,
        input: BurnTensor<4>,
        forward: impl Fn(BurnTensor<4>) -> BurnTensor<4>,
    ) -> Result<BurnTensor<4>> {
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
                    let output = entry.output.clone();
                    self.entries.push_back(entry);
                    return Ok(output);
                }
            }
            // A new physical layout or failed replay must not feed stale cached values.
            self.remember(key, self.calls.saturating_add(HISTORY as u64));
            return Ok(forward(input));
        }
        if self.remember(key, 0).is_none_or(|retry| self.calls < retry) {
            return Ok(forward(input));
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
        // Back off after any failed attempt, including a capture that would pin too much.
        self.seen.back_mut().unwrap().1 = self.calls.saturating_add(HISTORY as u64);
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
        let Some((graph, output)) = capture(device, || forward(input.clone()), |_| Ok(()))? else {
            // An unsupported capture stays eager while this shape is in the bounded history.
            self.seen.back_mut().unwrap().1 = u64::MAX;
            return Ok(forward(input));
        };
        if !runtime.over_budget()
            // The input is the same one just uploaded. Replay once, since the capture commands
            // themselves were only recorded by the software graph backend.
            && unsafe { Dispatch::graph_replay(device.as_dispatch(), &graph) }.is_ok()
        {
            self.entries.push_back(Entry {
                graph,
                canvas,
                output: output.clone(),
                key,
                last_used: self.calls,
            });
            return Ok(output);
        }
        drop(graph);
        drop(output);
        device.memory_cleanup();
        Ok(forward(input))
    }
}

impl Runtime {
    fn over_budget(&self) -> bool {
        self.device
            .memory_pool_usage()
            .is_none_or(|m| m.bytes_reserved > self.budget)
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

pub(crate) fn capture(
    device: &Device,
    forward: impl Fn() -> BurnTensor<4>,
    mut warmup: impl FnMut(&BurnTensor<4>) -> Result<()>,
) -> Result<Option<(BackendGraph<Dispatch>, BurnTensor<4>)>> {
    let d = device.as_dispatch();
    if Dispatch::graph_prepare(d).is_err() {
        return Ok(None);
    }
    struct Close<'a>(Option<&'a Device>);
    impl Drop for Close<'_> {
        fn drop(&mut self) {
            if let Some(d) = self.0.take() {
                // Closing an unsealed recording also releases the stream's prepare state.
                let _ = Dispatch::graph_stop_capture(d.as_dispatch());
            }
        }
    }
    let mut close = Close(Some(device));
    // As in Burn's capture API, warm the steady-state fused kernels and allocator before
    // the recording. Keep each output live through the drain or fusion can elide it.
    for _ in 0..3 {
        let warm = forward();
        warmup(&warm)?;
        device.sync()?;
        drop(warm);
    }
    if Dispatch::graph_start_capture(d).is_err() {
        return Ok(None);
    }
    let output = forward();
    close.0 = None;
    Ok(Dispatch::graph_stop_capture(d).ok().map(|g| (g, output)))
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
            assert!(cache.entries.iter().any(|e| e.key == (b.owner, [11, 11])));
        });
        let (old_a, old_b) = (a.owner, b.owner);
        let before = runtime.device.memory_pool_usage().unwrap();
        drop(a);
        assert_eq!(live(old_a), 0);
        check(&b, 11, 27., 2.);
        drop(b);
        assert_eq!(live(old_b), 0);
        assert!(runtime.device.memory_pool_usage().unwrap().bytes_in_use < before.bytes_in_use);
        let (_, Some(again)) = Session::load(ModelId::Yolo26NSem, |_| Ok(())).unwrap() else {
            unreachable!()
        };
        for v in [3., 9., 7.] {
            check(&again, 8, v, -1.);
        }
    }
}
