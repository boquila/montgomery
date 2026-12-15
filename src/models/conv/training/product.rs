//! FP32 matrix tiles for dense 1x1 and 3x3 convolution. Inputs use NHWC storage.
//! For depthwise filters the backward pass reverses the taps.
use super::activation::channel_stats::{empty, packed_channels};
use burn::tensor::{DType, ops::ConvOptions};
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

pub(super) fn launch(
    x: &CubeTensor,
    w: &CubeTensor,
    shape: [usize; 4],
    options: &ConvOptions<2>,
    backward: bool,
) -> Option<CubeTensor> {
    let [batch, n, h, width] = shape;
    let [_, k, _, _] = x.meta.shape().dims();
    let kernel = w.meta.shape()[2];
    let stride = options.stride[0];
    let m = batch.checked_mul(h)?.checked_mul(width)?;
    let bytes = m.checked_mul(n)?.checked_mul(4)?;
    // A stride-two input gradient has four pixel parities. Each z slice
    // writes one parity, skipping taps that would multiply inserted zeros.
    let phases = if backward && stride == 2 {
        if kernel != 3 || h != 2 * x.meta.shape()[2] || width != 2 * x.meta.shape()[3] {
            return None;
        }
        4
    } else {
        1
    };
    let m = m / phases;
    // Avoid padding small projections and heavily reused rectangular filters.
    // The tile must divide K and each load must cover a full group of vectors.
    let narrow = n <= 32 || (n > 64 && (1..=32).contains(&(n % 64)) && k > n && kernel == 1);
    let (lanes, tile) = match (kernel, backward, n) {
        (3, true, 80) if k.is_multiple_of(40) => (20, 40),
        (3, true, 48) if k.is_multiple_of(24) => (12, 24),
        (1, _, _) if !narrow && k.is_multiple_of(32) => (16, 32),
        _ => (
            if narrow { 8 } else { 16 },
            if k.is_multiple_of(16) { 16 } else { 8 },
        ),
    };
    let pad_a = usize::from(k.is_multiple_of(16));
    let block_width = 4 * lanes;
    let hardware = &x.client.properties().hardware;
    let shared_bytes = (ROWS * (tile / 4 + pad_a) + lanes * tile) * 16;
    let expected = if backward {
        [k, n, kernel, kernel]
    } else {
        [n, k, kernel, kernel]
    };
    if (options.groups == 1 && w.meta.shape().dims::<4>() != expected)
        || batch != x.meta.shape()[0]
        || !matches!(kernel, 1 | 3)
        || (kernel == 1 && [h, width] != [x.meta.shape()[2], x.meta.shape()[3]])
        || shared_bytes > hardware.max_shared_memory_size
        || ROWS * lanes / R > hardware.max_units_per_cube as usize
        || ROWS * lanes / R > hardware.max_cube_dim.0 as usize
        || !k.is_multiple_of(8)
        || !n.is_multiple_of(4)
        || n < 16
        || m < 64
        || m.div_ceil(ROWS) > 65535
        || n.div_ceil(block_width) > 65535
        || [x, w]
            .iter()
            .any(|t| t.meta.is_tiled() || t.required_address_type() != AddressType::U32)
        || bytes as u64
            > x.client
                .properties()
                .memory
                .max_page_size
                .min(u32::MAX as u64)
        || x.client.name() != "wgpu<spirv>"
        || x.client
            .properties()
            .identity
            .name
            .starts_with("SwiftShader")
    {
        return None;
    }
    // Channel splits can leave gaps between adjacent pixels.
    let contiguous;
    let x = if packed_channels(x) {
        x
    } else {
        let nhwc = burn_cubecl::ops::permute(x.clone(), &[0, 2, 3, 1]);
        contiguous =
            burn_cubecl::ops::permute_nhwc_to_nchw(burn_cubecl::kernel::into_contiguous(nhwc));
        if !packed_channels(&contiguous) {
            return None;
        }
        &contiguous
    };
    if options.groups > 1 {
        if stride != 1 || shape != x.meta.shape().dims::<4>() || options.groups != n {
            return None;
        }
        let len = [7, 8, 4].into_iter().find(|l| width.is_multiple_of(*l))?;
        let y = empty(x, [batch, h, width, n], DType::F32);
        let dim = CubeDim::new_1d(128);
        strip::launch(
            &x.client,
            cubecl::calculate_cube_count_elemwise(&x.client, m * n / len, dim),
            dim,
            x.clone().into_tensor_arg(),
            w.clone().into_tensor_arg(),
            y.clone().into_tensor_arg(),
            backward,
            len,
        );
        return Some(burn_cubecl::ops::permute_nhwc_to_nchw(y));
    }
    let order = if backward { [2, 3, 0, 1] } else { [2, 3, 1, 0] };
    let weight = burn_cubecl::kernel::into_contiguous(burn_cubecl::ops::permute(w.clone(), &order));
    if !super::activation::channel_stats::packed_parameter(&weight) {
        return None;
    }
    let y = empty(x, [batch, h, width, n], DType::F32);
    let count = CubeCount::new_3d(
        n.div_ceil(block_width) as u32,
        m.div_ceil(ROWS) as u32,
        phases as u32,
    );
    // SAFETY: packed NHWC and HWIO, no partial K tiles. Each lane guards
    // spatial padding, the last row tile and the last output vector.
    unsafe {
        project::launch_unchecked(
            &x.client,
            count,
            CubeDim::new_1d((ROWS * lanes / R) as u32),
            x.clone().into_tensor_arg(),
            weight.into_tensor_arg(),
            y.clone().into_tensor_arg(),
            m as u32,
            k as u32,
            n as u32,
            kernel,
            if kernel == 3 {
                [h, width, x.meta.shape()[2], x.meta.shape()[3]]
            } else {
                [1; 4]
            },
            stride,
            options.padding_begin()[0],
            backward && kernel == 3,
            tile,
            lanes,
            pad_a,
        );
    }
    Some(burn_cubecl::ops::permute_nhwc_to_nchw(y))
}

type Q = Vector<f32, Const<4>>;
const ROWS: usize = 64;
const R: usize = 8;

// Each lane accumulates eight rows of four consecutive channels.
#[cube(launch_unchecked)]
#[allow(clippy::too_many_arguments)]
fn project(
    x: &Tensor<Q>,
    w: &Tensor<Q>,
    y: &mut Tensor<Q>,
    m: u32,
    k: u32,
    n: u32,
    #[comptime] kernel: usize,
    #[comptime] spatial: [usize; 4],
    #[comptime] stride: usize,
    #[comptime] pad: usize,
    #[comptime] reverse: bool,
    #[comptime] tile: usize,
    #[comptime] lanes: usize,
    #[comptime] pad_a: usize,
) {
    let k = k as usize;
    let n = n as usize;
    let m = m as usize;
    let row = CUBE_POS_Y as usize * ROWS;
    let col = CUBE_POS_X as usize * (4 * lanes);
    let t = UNIT_POS as usize;
    let mut a = Shared::<[Q]>::new_slice(ROWS * (tile / 4 + pad_a));
    let mut b = Shared::<[Q]>::new_slice(lanes * tile);
    let mut acc = Array::<Q>::new(R);
    #[unroll]
    for i in 0..R {
        acc[i] = Q::new(0.0);
    }
    let py = CUBE_POS_Z as usize / 2;
    let px = CUBE_POS_Z as usize % 2;
    for tap in 0..kernel * kernel {
        if comptime!(reverse && stride == 2) {
            let parity = (py + pad + tap / 3) | (px + pad + tap % 3);
            if parity & 1 != 0 {
                continue;
            }
        }
        for p in 0..k / tile {
            #[unroll]
            for l in 0..tile * 2 / lanes {
                let idx = t + l * (ROWS * lanes / R);
                let r = row + idx / (tile / 4);
                let u = idx % (tile / 4);
                let mut v = Q::new(0.0);
                if r < m {
                    if comptime!(kernel == 1) {
                        v = x[r * (k / 4) + p * (tile / 4) + u];
                    } else if comptime!(reverse && stride == 2) {
                        let iy = r / spatial[3] % spatial[2] + (py + pad + tap / 3) / 2;
                        let ix = r % spatial[3] + (px + pad + tap % 3) / 2;
                        if iy > 0 && iy <= spatial[2] && ix > 0 && ix <= spatial[3] {
                            let offset = r
                                + ((py + pad + tap / 3) / 2) * spatial[3]
                                + (px + pad + tap % 3) / 2
                                - spatial[3]
                                - 1;
                            v = x[offset * (k / 4) + p * (tile / 4) + u];
                        }
                    } else {
                        let iy = (r / spatial[1]) % spatial[0] * stride + tap / 3;
                        let ix = (r % spatial[1]) * stride + tap % 3;
                        if iy >= pad && ix >= pad && iy < spatial[2] + pad && ix < spatial[3] + pad
                        {
                            let offset = if comptime!(stride == 1) {
                                r + tap / 3 * spatial[3] + tap % 3 - spatial[3] - 1
                            } else {
                                let batch = r / (spatial[1] * spatial[0]);
                                (batch * spatial[2] + (iy - pad)) * spatial[3] + (ix - pad)
                            };
                            v = x[offset * (k / 4) + p * (tile / 4) + u];
                        }
                    }
                }
                a[idx / (tile / 4) * (tile / 4 + pad_a) + u] = v;
            }
            let filter = if comptime!(reverse) {
                8usize - tap
            } else {
                tap
            };
            #[unroll]
            for l in 0..(tile / 8) {
                let idx = t + l * (ROWS * lanes / R);
                let mut z = Q::new(0.0);
                if col / 4 + idx % lanes < n / 4 {
                    z = w[(filter * k + p * tile + idx / lanes) * (n / 4) + col / 4 + idx % lanes];
                }
                b[idx] = z;
            }
            sync_cube();
            #[unroll]
            for s in 0..tile {
                #[unroll]
                for i in 0..R {
                    let v =
                        a[(t / lanes + i * (ROWS / R)) * (tile / 4 + pad_a) + s / 4].extract(s % 4);
                    acc[i] += Q::new(v) * b[s * lanes + t % lanes];
                }
            }
            sync_cube();
        }
    }
    #[unroll]
    for i in 0..R {
        let r = row + t / lanes + i * (ROWS / R);
        let c = col / 4 + t % lanes;
        if r < m && c < n / 4 {
            let dst = if comptime!(reverse && stride == 2) {
                (r / spatial[3] * 2 + py) * spatial[1] + (r % spatial[3]) * 2 + px
            } else {
                r
            };
            y[dst * (n / 4) + c] = acc[i];
        }
    }
}

// A thread owns a horizontal strip and one channel. It reuses six of the
// nine samples between neighboring outputs. The input gradient is the
// same stride-one convolution with both axes of the filter reversed.
#[cube(launch)]
fn strip(
    x: &Tensor<f32>,
    w: &Tensor<f32>,
    y: &mut Tensor<f32>,
    #[comptime] backward: bool,
    #[comptime] len: usize,
) {
    let idx = ABSOLUTE_POS;
    if idx >= y.len() / len {
        terminate!();
    }
    let channels = x.shape(1);
    let c = idx % channels;
    let width = x.shape(3);
    let height = x.shape(2);
    let p = idx / channels * len;
    let row = p / width % height;
    let col = p % width;
    let start = p * channels + c;
    let mut res = Array::<f32>::new(len);
    #[unroll]
    for i in 0..len {
        res[i] = 0.0;
    }
    #[unroll]
    for ky in 0..3usize {
        if row + ky > 0 && row + ky <= height {
            let base = start + width * channels * ky - width * channels;
            let f = c * w.stride(0);
            let mut weight = Array::<f32>::new(3usize);
            #[unroll]
            for j in 0..3usize {
                let k = if comptime!(backward) {
                    8 - ky * 3 - j
                } else {
                    ky * 3 + j
                };
                weight[j] = w[f + (k / 3) * w.stride(2) + (k % 3) * w.stride(3)];
            }
            let mut left = 0.0f32;
            if col > 0 {
                left = x[base - channels];
            }
            let mut middle = x[base];
            #[unroll]
            for i in 0..len {
                let mut right = 0.0f32;
                if col + i + 1 < width {
                    right = x[base + (i + 1) * channels];
                }
                res[i] += left * weight[0];
                res[i] += middle * weight[1];
                res[i] += right * weight[2];
                left = middle;
                middle = right;
            }
        }
    }
    #[unroll]
    for i in 0..len {
        y[start + i * channels] = res[i];
    }
}
