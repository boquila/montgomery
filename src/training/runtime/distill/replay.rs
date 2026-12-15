//! Replay the pixel gradient on a private Vulkan stream while both networks are frozen.
use crate::dense_graph::{capture, resolve};
use burn::{
    backend::{Backend, Dispatch},
    tensor::Tensor as BurnTensor,
};
use cubecl::prelude::*;

pub(super) fn run(
    noise: &BurnTensor<4>,
    steps: usize,
    gradient: &impl Fn(BurnTensor<4>) -> BurnTensor<4>,
) -> crate::Result<Option<BurnTensor<4>>> {
    let device = noise.device();
    let pixels = noise.clone() + 0.0;
    let Some(x) = resolve(pixels.clone())? else {
        return Ok(None);
    };
    if !x.is_contiguous() || x.meta.is_tiled() || x.required_address_type() != AddressType::U32 {
        return Ok(None);
    }
    let zeros = || resolve(BurnTensor::zeros(noise.dims(), &device));
    let (Some(m), Some(v)) = (zeros()?, zeros()?) else {
        return Ok(None);
    };
    let dim = CubeDim::new_1d(256);
    let count =
        cubecl::calculate_cube_count_elemwise(&x.client, pixels.dims().iter().product(), dim);
    let Some(dx) = zeros()? else { return Ok(None) };
    let update = |step: usize, g: &burn_wgpu::CubeTensor| {
        // Read every neighbour before Adam starts changing pixels.
        regularize::launch(
            &x.client,
            count.clone(),
            dim,
            x.clone().into_tensor_arg(),
            g.clone().into_tensor_arg(),
            dx.clone().into_tensor_arg(),
            g.is_contiguous(),
        );
        let root = (1. - 0.999f32.powi(step as i32)).sqrt();
        adam::launch(
            &x.client,
            count.clone(),
            dim,
            x.clone().into_tensor_arg(),
            dx.clone().into_tensor_arg(),
            m.clone().into_tensor_arg(),
            v.clone().into_tensor_arg(),
            root / (1. - 0.9f32.powi(step as i32)),
            1e-5 * root,
        );
    };
    // Warm-up gradients are genuine steps too. Work on a private copy so a failed
    // recording always falls back to the original noise and a fresh Adam state.
    let mut done = 0;
    let warmup = |grad: &BurnTensor<4>| {
        if let Some(g) = resolve(grad.clone())?
            && g.required_address_type() == AddressType::U32
            && !g.meta.is_tiled()
        {
            done += 1;
            update(done, &g);
        }
        Ok(())
    };
    let Some((graph, output)) = capture(&device, || gradient(pixels.clone()), warmup)? else {
        return Ok(None);
    };
    let Some(g) = resolve(output)? else {
        return Ok(None);
    };
    if g.required_address_type() != AddressType::U32 || g.meta.is_tiled() {
        return Ok(None);
    }
    for step in done + 1..=steps {
        // SAFETY: all inputs, the gradient and model parameters stay alive through sync.
        // CubeCL pins intermediate pages. The private stream orders all reads and writes.
        unsafe { Dispatch::graph_replay(device.as_dispatch(), &graph) }?;
        update(step, &g);
    }
    device.sync()?;
    Ok(Some(pixels))
}

// Burn Adam defaults, with bias correction and projection into the RGB range in one pass.
#[cube(launch)]
fn adam(
    x: &mut Tensor<f32>,
    g: &Tensor<f32>,
    m: &mut Tensor<f32>,
    v: &mut Tensor<f32>,
    factor: f32,
    eps: f32,
) {
    let i = ABSOLUTE_POS;
    if i < x.len() {
        let grad = g[i];
        let first = m[i] * 0.9 + grad * (1.0f32 - 0.9);
        let second = v[i] * 0.999 + (grad * grad) * (1.0f32 - 0.999);
        m[i] = first;
        v[i] = second;
        x[i] = f32::clamp(
            x[i] - first * factor / (f32::sqrt(second) + eps) * 0.01,
            0.0,
            1.0,
        );
    }
}

// Gradient of 0.1 times the sum of vertical and horizontal mean squared
// differences. Border pixels participate in only one edge along that axis.
#[cube(launch)]
fn regularize(
    x: &Tensor<f32>,
    g: &Tensor<f32>,
    dx: &mut Tensor<f32>,
    #[comptime] contiguous: bool,
) {
    let i = ABSOLUTE_POS;
    if i >= x.len() {
        terminate!();
    }
    let width = x.shape(3);
    let height = x.shape(2);
    let col = i % width;
    let row = i / width % height;
    let value = x[i];
    let offset = if comptime!(contiguous) {
        i
    } else {
        let c = i / (height * width);
        c / g.shape(1) * g.stride(0)
            + c % g.shape(1) * g.stride(1)
            + row * g.stride(2)
            + col * g.stride(3)
    };
    let mut grad = g[offset];
    #[unroll]
    for axis in 0..2usize {
        let (p, len, stride) = if comptime!(axis == 0) {
            (row, height, width)
        } else {
            (col, width, usize::cast_from(1u32))
        };
        let factor = 0.2f32 / f32::cast_from(x.len() / len * (len - 1));
        if p > 0 {
            grad += (value - x[i - stride]) * factor;
        }
        if p + 1 < len {
            grad += (value - x[i + stride]) * factor;
        }
    }
    dx[i] = grad;
}
