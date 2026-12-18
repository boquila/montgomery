//! Single-pass FP32 RGB and depthwise convolutions with folded bias and optional SiLU.
use burn::tensor::DType;
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn direct(
    input: &Tensor<f32>,
    weight: &Tensor<f32>,
    bias: &Tensor<f32>,
    output: &mut Tensor<f32>,
    #[comptime] inputs: usize,
    #[comptime] kernel: usize,
    #[comptime] stride: usize,
    #[comptime] activate: bool,
    #[comptime] channel_last: bool,
) {
    let index = ABSOLUTE_POS;
    if index >= output.len() {
        terminate!();
    }
    let pad = kernel / 2;
    let width = output.shape(3);
    let height = output.shape(2);
    let channels = output.shape(1);
    let pixel = if comptime!(channel_last) {
        index / channels
    } else {
        index
    };
    let channel = if comptime!(channel_last) {
        index % channels
    } else {
        index / (height * width) % channels
    };
    let batch = index / (channels * height * width);
    let y = pixel / width % height;
    let x = pixel % width;
    let mut base = batch * input.stride(0);
    if comptime!(inputs == 1) {
        base += channel * input.stride(1);
    }
    let filter = channel * weight.stride(0);
    // Match the native direct convolution's bias-first, row-major accumulation.
    let mut sum = bias[channel * bias.stride(0)];
    #[unroll]
    for ky in 0..kernel {
        let source_y = y * stride + ky;
        if source_y >= pad && source_y < input.shape(2) + pad {
            let row = base + (source_y - pad) * input.stride(2);
            #[unroll]
            for kx in 0..kernel {
                let source_x = x * stride + kx;
                if source_x >= pad && source_x < input.shape(3) + pad {
                    let offset = row + (source_x - pad) * input.stride(3);
                    let tap = filter + ky * weight.stride(2) + kx * weight.stride(3);
                    #[unroll]
                    for i in 0..inputs {
                        sum += input[offset + i * input.stride(1)]
                            * weight[tap + i * weight.stride(1)];
                    }
                }
            }
        }
    }
    output[index] = if comptime!(activate) {
        sum / (1.0 + f32::exp(-sum))
    } else {
        sum
    };
}

pub(super) fn launch(
    input: &CubeTensor,
    weight: &CubeTensor,
    bias: &CubeTensor,
    shape: [usize; 4],
    stride: usize,
    activate: bool,
) -> Option<CubeTensor> {
    let [batch, channels, height, width] = shape;
    let elements = shape.into_iter().try_fold(1usize, usize::checked_mul)?;
    let bytes = elements.checked_mul(size_of::<f32>())?;
    let client = &input.client;
    if bytes > u32::MAX as usize
        || bytes as u64 > client.properties().memory.max_page_size
        || [input, weight, bias]
            .iter()
            .any(|t| t.meta.is_tiled() || t.required_address_type() != AddressType::U32)
    {
        return None;
    }

    // Assign neighboring lanes to contiguous input channels or columns. Preserve that
    // storage order for the next convolution while keeping its logical NCHW shape.
    let channel_last = weight.meta.shape()[1] == 3 || input.meta.strides()[1] == 1;
    let storage = if channel_last {
        [batch, height, width, channels]
    } else {
        shape
    };
    let mut output = CubeTensor::new_contiguous(
        client.clone(),
        input.device.clone(),
        storage.into(),
        client.empty(bytes),
        DType::F32,
    );
    if channel_last {
        output.meta.permute(&[0, 3, 1, 2]).ok()?;
    }
    let dim = CubeDim::new_1d(64);
    direct::launch(
        client,
        cubecl::calculate_cube_count_elemwise(client, elements, dim),
        dim,
        input.clone().into_tensor_arg(),
        weight.clone().into_tensor_arg(),
        bias.clone().into_tensor_arg(),
        output.clone().into_tensor_arg(),
        weight.meta.shape()[1],
        weight.meta.shape()[2],
        stride,
        activate,
        channel_last,
    );
    Some(output)
}
