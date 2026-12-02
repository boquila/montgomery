//! FP32 Winograd F(2×2, 3×3). Sixteen batched products produce each 2×2 output tile.

use burn::tensor::Tensor as BurnTensor;
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;
use cubek::matmul::{
    definition::MatmulElems, launch::launch_ref, multi_level::Strategy, routine::BlueprintStrategy,
};
use cubek::std::InputBinding;

/// Transform both spatial axes of the folded OIHW filter by G and keep [16,I,O] on-device.
pub(super) fn weight(weight: &BurnTensor<4>) -> BurnTensor<3> {
    let [outputs, inputs, _, _] = weight.dims();
    // Two half factors can underflow a finite spatial tap. Mark its transformed channel so
    // the output kernel uses the original coefficients, even when the input amplifies the tap.
    let tiny = weight
        .clone()
        .abs()
        .lower_elem(4.0 * f32::MIN_POSITIVE)
        .bool_and(weight.clone().not_equal_elem(0.0f32));
    let mut w = weight
        .clone()
        .mask_fill(tiny, f32::NAN)
        .permute([2, 3, 1, 0]);
    for axis in [0, 1] {
        let a = w.clone().slice_dim(axis, 0..1);
        let b = w.clone().slice_dim(axis, 1..2) * 0.5;
        let c = w.slice_dim(axis, 2..3);
        let center = a.clone() * 0.5 + c.clone() * 0.5;
        w = BurnTensor::cat(vec![a, center.clone() + b.clone(), center - b, c], axis);
    }
    w.reshape([16, inputs, outputs])
}

#[cube]
fn sample(input: &Tensor<f32>, n: usize, c: usize, y: usize, x: usize) -> f32 {
    // Coordinates include one virtual pixel of zero padding at the top and left.
    if y > 0 && y <= input.shape(2) && x > 0 && x <= input.shape(3) {
        input[n * input.stride(0)
            + c * input.stride(1)
            + (y - 1) * input.stride(2)
            + (x - 1) * input.stride(3)]
    } else {
        0.0f32
    }
}

#[cube(launch)]
fn transform_input(input: &Tensor<f32>, transformed: &mut Tensor<f32>) {
    let idx = ABSOLUTE_POS;
    let count = transformed.shape(1) * transformed.shape(2);
    if idx >= count {
        terminate!();
    }
    let channels = input.shape(1);
    let tile_w = input.shape(3).div_ceil(2);
    let tile_h = input.shape(2).div_ceil(2);
    let c = idx % channels;
    let tile = idx / channels;
    let x = 2 * (tile % tile_w);
    let y = 2 * (tile / tile_w % tile_h);
    let n = tile / (tile_w * tile_h);
    let mut rows = Array::<f32>::new(16usize);
    #[unroll]
    for r in 0..4usize {
        let a = sample(input, n, c, y + r, x);
        let b = sample(input, n, c, y + r, x + 1);
        let d = sample(input, n, c, y + r, x + 2);
        let e = sample(input, n, c, y + r, x + 3);
        rows[r * 4] = a - d;
        rows[r * 4 + 1] = b + d;
        rows[r * 4 + 2] = d - b;
        rows[r * 4 + 3] = b - e;
    }
    #[unroll]
    for k in 0..4usize {
        let a = rows[k];
        let b = rows[k + 4];
        let d = rows[k + 8];
        let e = rows[k + 12];
        transformed[k * count + idx] = a - d;
        transformed[(k + 4) * count + idx] = b + d;
        transformed[(k + 8) * count + idx] = d - b;
        transformed[(k + 12) * count + idx] = b - e;
    }
}

#[cube]
fn activate(x: f32) -> f32 {
    x / (1.0f32 + f32::exp(-x))
}

#[derive(CubeType, CubeLaunch)]
struct OutputPixel {
    n: usize,
    c: usize,
    y: usize,
    x: usize,
}

#[cube]
fn finish(value: f32, bias: f32, x: &Tensor<f32>, weight: &Tensor<f32>, pos: OutputPixel) -> f32 {
    if f32::abs(value) <= f32::new(f32::MAX as f64) {
        return activate(value);
    }
    // An extreme input can overflow a Winograd sum although the spatial convolution is finite.
    // Recover just that pixel from the original FP32 inputs, including its zero-padded edges.
    let mut value = bias;
    for r in 0..3usize {
        for s in 0..3usize {
            for i in 0..x.shape(1) {
                let offset = pos.c * weight.stride(0)
                    + i * weight.stride(1)
                    + r * weight.stride(2)
                    + s * weight.stride(3);
                value += sample(x, pos.n, i, pos.y + r, pos.x + s) * weight[offset];
            }
        }
    }
    activate(value)
}

#[cube(launch)]
fn transform_output(
    input: &Tensor<f32>,
    bias: &Tensor<f32>,
    x_in: &Tensor<f32>,
    weight: &Tensor<f32>,
    output: &mut Tensor<f32>,
) {
    let idx = ABSOLUTE_POS;
    let count = input.shape(1) * input.shape(2);
    if idx >= count {
        terminate!();
    }
    let channels = output.shape(3);
    let h = output.shape(1);
    let w = output.shape(2);
    let tile_w = w.div_ceil(2);
    let tile_h = h.div_ceil(2);
    let tile = idx / channels;
    let c = idx % channels;
    let x = 2 * (tile % tile_w);
    let y = 2 * (tile / tile_w % tile_h);
    let n = tile / (tile_w * tile_h);
    let b = bias[c];
    let mut rows = Array::<f32>::new(8usize);
    #[unroll]
    for r in 0..4usize {
        let start = 4 * r * count + idx;
        let m0 = input[start];
        let m1 = input[start + count];
        let m2 = input[start + 2 * count];
        let m3 = input[start + 3 * count];
        rows[r * 2] = m0 + m1 + m2;
        rows[r * 2 + 1] = m1 - m2 - m3;
    }
    #[unroll]
    for k in 0..2usize {
        if x + k < w {
            let top = ((n * h + y) * w + x + k) * channels + c;
            output[top] = finish(
                rows[k] + rows[2 + k] + rows[4 + k] + b,
                b,
                x_in,
                weight,
                OutputPixel { n, c, y, x: x + k },
            );
            if y + 1 < h {
                output[top + w * channels] = finish(
                    rows[2 + k] - rows[4 + k] - rows[6 + k] + b,
                    b,
                    x_in,
                    weight,
                    OutputPixel {
                        n,
                        c,
                        y: y + 1,
                        x: x + k,
                    },
                );
            }
        }
    }
}

pub(super) fn launch(
    x: &CubeTensor,
    kernel: &CubeTensor,
    w: CubeTensor,
    b: &CubeTensor,
    [n, oc, h, width]: [usize; 4],
) -> Option<CubeTensor> {
    if [x, kernel, &w, b]
        .iter()
        .any(|t| t.meta.is_tiled() || t.required_address_type() != AddressType::U32)
        || b.meta.strides()[0] != 1
    {
        return None;
    }
    let client = &x.client;
    let ic = x.meta.shape()[1];
    let tiles = n
        .checked_mul(h.div_ceil(2))?
        .checked_mul(width.div_ceil(2))?;
    let tx_bytes = tiles.checked_mul(ic)?.checked_mul(16 * 4)?;
    let ty_bytes = tiles.checked_mul(oc)?.checked_mul(16 * 4)?;
    let out_bytes = n
        .checked_mul(h)?
        .checked_mul(width)?
        .checked_mul(oc)?
        .checked_mul(4)?;
    let scratch = tx_bytes.checked_add(ty_bytes)?;
    // The full-resolution stride-4 depth layer needs 108 MiB at a square 768 px input.
    // For larger batches or smaller devices use the implicit convolution without these buffers.
    if scratch > 128 * 1024 * 1024
        || scratch as u64 > client.properties().memory.max_page_size
        || u32::try_from(out_bytes).is_err()
        || out_bytes as u64 > client.properties().memory.max_page_size
    {
        return None;
    }
    let empty = |shape: &[usize], bytes| {
        CubeTensor::new_contiguous(
            client.clone(),
            x.device.clone(),
            shape.to_vec().into(),
            client.empty(bytes),
            x.dtype,
        )
    };
    let tx = empty(&[16, tiles, ic], tx_bytes);
    let ty = empty(&[16, tiles, oc], ty_bytes);
    let mut out = empty(&[n, h, width, oc], out_bytes);
    let dim = CubeDim::new_1d(64);
    transform_input::launch(
        client,
        cubecl::calculate_cube_count_elemwise(client, tiles * ic, dim),
        dim,
        x.clone().into_tensor_arg(),
        tx.clone().into_tensor_arg(),
    );
    let dt = f32::elem_type_native();
    let strategy = if oc >= 128 {
        Strategy::SimpleUnit(BlueprintStrategy::Inferred(Default::default()))
    } else {
        Strategy::DoubleUnit(BlueprintStrategy::Inferred(Default::default()))
    };
    launch_ref(
        &strategy.into(),
        client,
        InputBinding::new(tx.binding(), dt),
        InputBinding::new(w.binding(), dt),
        ty.clone().binding(),
        &mut MatmulElems::from_single_dtype(dt),
    )
    .ok()?;
    transform_output::launch(
        client,
        cubecl::calculate_cube_count_elemwise(client, tiles * oc, dim),
        dim,
        ty.into_tensor_arg(),
        b.clone().into_tensor_arg(),
        x.clone().into_tensor_arg(),
        kernel.clone().into_tensor_arg(),
        out.clone().into_tensor_arg(),
    );
    out.meta.permute(&[0, 3, 1, 2]).ok()?;
    Some(out)
}
