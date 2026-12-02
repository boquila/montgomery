//! Single-pass FP32 3x3 depthwise convolution with folded bias and optional SiLU.
use burn::tensor::DType;
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

#[cube(launch)]
fn depthwise_3x3(
    input: &Tensor<f32>,
    weight: &Tensor<f32>,
    bias: &Tensor<f32>,
    output: &mut Tensor<f32>,
    #[comptime] stride: usize,
    #[comptime] activate: bool,
    #[comptime] channel_last: bool,
) {
    let index = ABSOLUTE_POS;
    if index >= output.len() {
        terminate!();
    }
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
    let base = batch * input.stride(0) + channel * input.stride(1);
    let filter = channel * weight.stride(0);
    // Match the native direct convolution's bias-first, row-major accumulation.
    let mut sum = bias[channel * bias.stride(0)];
    #[unroll]
    for ky in 0..3 {
        let source_y = y * stride + ky;
        if source_y != 0 && source_y <= input.shape(2) {
            let row = base + (source_y - 1) * input.stride(2);
            #[unroll]
            for kx in 0..3 {
                let source_x = x * stride + kx;
                if source_x != 0 && source_x <= input.shape(3) {
                    sum += input[row + (source_x - 1) * input.stride(3)]
                        * weight[filter + ky * weight.stride(2) + kx * weight.stride(3)];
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
    let channel_last = input.meta.strides()[1] == 1;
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
    depthwise_3x3::launch(
        client,
        cubecl::calculate_cube_count_elemwise(client, elements, dim),
        dim,
        input.clone().into_tensor_arg(),
        weight.clone().into_tensor_arg(),
        bias.clone().into_tensor_arg(),
        output.clone().into_tensor_arg(),
        stride,
        activate,
        channel_last,
    );
    Some(output)
}
