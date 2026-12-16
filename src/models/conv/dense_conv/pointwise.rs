//! Fused FP32 1x1 convolution, bias and optional SiLU for prepared inference.
use burn::tensor::DType;
use burn_wgpu::CubeTensor;
use cubecl::prelude::*;

#[cube(launch)]
fn pointwise(
    input: &Tensor<f32>,
    weight: &Tensor<f32>,
    bias: &Tensor<f32>,
    output: &mut Tensor<f32>,
    #[comptime] activate: bool,
    #[comptime] rows: usize,
    #[comptime] cols: usize,
) {
    let index = ABSOLUTE_POS;
    if index >= output.len() / (rows * cols) {
        terminate!();
    }
    let channels = output.shape(3);
    let pixel = index / (channels / cols) * rows;
    let channel = index % (channels / cols) * cols;
    let x = pixel % output.shape(2);
    let y = pixel / output.shape(2) % output.shape(1);
    let batch = pixel / (output.shape(2) * output.shape(1));
    let offset = batch * input.stride(0) + y * input.stride(2) + x * input.stride(3);
    let mut acc = Array::<f32>::new(rows * cols);
    #[unroll]
    for i in 0..rows * cols {
        acc[i] = 0.0;
    }
    for block in 0..input.shape(1) / 8 {
        #[unroll]
        for j in 0..8usize {
            let k = block * 8 + j;
            let mut filters = Array::<f32>::new(cols);
            #[unroll]
            for c in 0..cols {
                filters[c] = weight[k * weight.stride(1) + (channel + c) * weight.stride(0)];
            }
            #[unroll]
            for r in 0..rows {
                let v = input[offset + r * input.stride(3) + k * input.stride(1)];
                #[unroll]
                for c in 0..cols {
                    acc[r * cols + c] += v * filters[c];
                }
            }
        }
    }
    #[unroll]
    for r in 0..rows {
        #[unroll]
        for c in 0..cols {
            let value = acc[r * cols + c] + bias[(channel + c) * bias.stride(0)];
            output[(pixel + r) * channels + channel + c] = if comptime!(activate) {
                value / (1.0 + f32::exp(-value))
            } else {
                value
            };
        }
    }
}

pub(super) fn launch(
    input: &CubeTensor,
    weight: &CubeTensor,
    bias: &CubeTensor,
    [batch, channels, height, width]: [usize; 4],
    activate: bool,
) -> Option<CubeTensor> {
    let elements = [batch, channels, height, width]
        .into_iter()
        .try_fold(1usize, usize::checked_mul)?;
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
    let mut output = CubeTensor::new_contiguous(
        client.clone(),
        input.device.clone(),
        [batch, height, width, channels].into(),
        client.empty(bytes),
        DType::F32,
    );
    let dim = CubeDim::new_1d(64);
    // Reuse inputs for two output channels and weights across adjacent pixels.
    // A tile must not cross a row boundary in a strided or cropped input.
    let rows = if width.is_multiple_of(2) { 2 } else { 1 };
    let cols = if batch == 1 { 1 } else { 2 };
    pointwise::launch(
        client,
        cubecl::calculate_cube_count_elemwise(client, elements / (rows * cols), dim),
        dim,
        input.clone().into_tensor_arg(),
        weight.clone().into_tensor_arg(),
        bias.clone().into_tensor_arg(),
        output.clone().into_tensor_arg(),
        activate,
        rows,
        cols,
    );
    output.meta.permute(&[0, 3, 1, 2]).ok()?;
    Some(output)
}
