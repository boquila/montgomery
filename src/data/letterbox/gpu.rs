//! Resize packed RGB bytes directly into the normalized, letterboxed model input.

use burn::{
    backend::DispatchDevice,
    tensor::{DType, Device, FloatDType, Int, Tensor as BurnTensor, TensorData},
};
use burn_fusion::custom::{
    CustomOpIr, HandleContainer, OperationFn, OperationIr, StreamId, TensorIr,
};
use burn_wgpu::{CubeBackend, CubeTensor, Wgpu};
use cubecl::prelude::*;
use image::DynamicImage;

#[derive(CubeLaunch, CubeType)]
struct ResizeAxis {
    source: usize,
    size: usize,
    pad: usize,
}

#[cube]
fn sample(index: usize, source: usize, size: usize) -> (usize, usize, f32) {
    // ((index + 0.5) * source / size - 0.5), retaining its exact fractional numerator.
    let center = (2 * index + 1) * source;
    let position = usize::max(center, size) - size;
    let denominator = 2 * size;
    let lo = position / denominator;
    let fraction = (position - lo * denominator) as f32 / denominator as f32;
    (lo, usize::min(lo + 1, source - 1), fraction)
}

#[cube(launch)]
fn letterbox(
    rgb: &Tensor<u8>,
    out: &mut Tensor<f32>,
    x: ResizeAxis,
    y: ResizeAxis,
    #[comptime] resize: bool,
    // Burn normalizes detection bytes through a runtime scalar. Using a constant here
    // can change the last bit on Vulkan, including for the padding color.
    #[comptime] dense_normalization: bool,
    divisor: f32,
) {
    let pixel = ABSOLUTE_POS;
    let width = out.shape(2);
    if pixel >= out.shape(1) * width {
        terminate!();
    }
    let dx = pixel % width;
    let dy = pixel / width;
    let dst = pixel * 3;
    if dx < x.pad || dx >= x.pad + x.size || dy < y.pad || dy >= y.pad + y.size {
        #[unroll]
        for c in 0..3 {
            if comptime!(dense_normalization) {
                out[dst + c] = 114.0_f32 / 255.0;
            } else {
                out[dst + c] = 114.0_f32 / divisor;
            }
        }
        terminate!();
    }
    let sw = x.source;
    if comptime!(!resize) {
        let start = ((dy - y.pad) * sw + (dx - x.pad)) * 3;
        #[unroll]
        for c in 0..3 {
            let value = f32::cast_from(rgb[start + c]);
            out[dst + c] = if comptime!(dense_normalization) {
                value / 255.0
            } else {
                value / divisor
            };
        }
        terminate!();
    }
    let (x0, x1, fx) = sample(dx - x.pad, sw, x.size);
    let (y0, y1, fy) = sample(dy - y.pad, y.source, y.size);
    let a = (y0 * sw + x0) * 3;
    let b = (y0 * sw + x1) * 3;
    let c = (y1 * sw + x0) * 3;
    let d = (y1 * sw + x1) * 3;
    #[unroll]
    for channel in 0..3 {
        let top =
            f32::cast_from(rgb[a + channel]) * (1.0 - fx) + f32::cast_from(rgb[b + channel]) * fx;
        let bottom =
            f32::cast_from(rgb[c + channel]) * (1.0 - fx) + f32::cast_from(rgb[d + channel]) * fx;
        out[dst + channel] = f32::floor(top * (1.0 - fy) + bottom * fy + 0.5) / 255.0;
    }
}

pub(super) fn prepare(
    source: &DynamicImage,
    [w, h]: [u32; 2],
    [cw, ch]: [u32; 2],
    [left, top]: [u32; 2],
    device: &Device,
    allow_gpu_resize: bool,
) -> Option<BurnTensor<4>> {
    let DispatchDevice::Cube(cube) = device.as_dispatch() else {
        return None;
    };
    let original = [source.width(), source.height()];
    let resize_on_host = !allow_gpu_resize && original != [w, h];
    let upload = if resize_on_host { [w, h] } else { original };
    if device.is_autodiff()
        || device.settings().float_dtype != FloatDType::F32
        || !device.supports_dtype(DType::U8)
        || !super::dense_gpu_buffers_fit(
            upload,
            [cw, ch],
            cube.client().properties().memory.max_page_size,
        )
    {
        return None;
    }
    let [sw, sh] = upload.map(|v| v as usize);
    let bytes = if resize_on_host {
        super::resize_opencv_linear(source, w, h).into_raw()
    } else if let Some(rgb) = source.as_rgb8() {
        // ImageBuffer permits backing storage past its last visible row.
        rgb.as_raw()[..sw * sh * 3].to_vec()
    } else {
        source.to_rgb8().into_raw()
    };
    let count = bytes.len();
    let input =
        BurnTensor::<1, Int>::from_data(TensorData::new(bytes, [count]), (device, DType::U8))
            .try_into_primitive::<Wgpu>()
            .ok()?;
    let fusion = input.client.clone();
    let output_id = fusion.create_empty_handle();
    let output_shape = [1, 3, ch as usize, cw as usize];
    let output = TensorIr::uninit(output_id, output_shape.into(), DType::F32);
    let args = [input.into_ir()];
    let op = CustomOpIr::new("montgomery::rgb_letterbox", &args, &[output]);
    let run = OperationFn(move |handles: &mut HandleContainer<_>| {
        let input = handles.get_int_tensor::<CubeBackend>(&args[0]);
        let client = input.client.clone();
        let pixels = cw as usize * ch as usize;
        // Channels-last storage feeds the first convolution without a layout copy.
        let mut output = CubeTensor::new_contiguous(
            client.clone(),
            input.device.clone(),
            [1, ch as usize, cw as usize, 3].into(),
            client.empty(pixels * size_of::<[f32; 3]>()),
            DType::F32,
        );
        let dim = CubeDim::new_1d(64);
        letterbox::launch(
            &client,
            cubecl::calculate_cube_count_elemwise(&client, pixels, dim),
            dim,
            input.into_tensor_arg(),
            output.clone().into_tensor_arg(),
            ResizeAxisLaunch::new(sw, w as usize, left as usize),
            ResizeAxisLaunch::new(sh, h as usize, top as usize),
            upload != [w, h],
            allow_gpu_resize,
            255.0_f32,
        );
        output.meta.permute(&[0, 3, 1, 2]).expect("rank-4 canvas");
        handles.register_float_tensor::<CubeBackend>(&output_id, output);
        Ok(())
    });
    let output = fusion
        .register(StreamId::current(), OperationIr::Custom(op), run)
        .pop()?;
    Some(BurnTensor::from_primitive::<Wgpu>(output))
}
