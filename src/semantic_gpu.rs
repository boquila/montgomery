//! Project semantic logits directly to source-image labels on the inference GPU.

use burn::tensor::{DType, Tensor as BurnTensor, TensorData};
use burn_wgpu::{CubeBackend, CubeTensor, Wgpu};
use cubecl::prelude::*;

use crate::SemanticMask;

#[derive(CubeLaunch, CubeType)]
struct CropAxis {
    canvas: usize,
    start: usize,
    extent: usize,
}

#[cube]
fn sample_axis(
    index: usize,
    input: usize,
    start: usize,
    extent: usize,
    output: usize,
) -> (usize, usize, f32) {
    let scale = extent as f32 / output as f32;
    let coord =
        f32::clamp((index as f32 + 0.5) * scale - 0.5, 0.0, (extent - 1) as f32) + start as f32;
    let lo = coord as usize;
    (lo, usize::min(lo + 1, input - 1), coord - lo as f32)
}

#[cube]
fn interpolate(a: f32, b: f32, fraction: f32) -> f32 {
    a * (1.0 - fraction) + b * fraction
}

#[cube]
fn sample_canvas(
    logits: &Tensor<f32>,
    plane: usize,
    x: (usize, usize, f32),
    y: (usize, usize, f32),
) -> f32 {
    let (left, right, fx) = x;
    let (top, bottom, fy) = y;
    let left = left * logits.stride(3);
    let right = right * logits.stride(3);
    let top = plane + top * logits.stride(2);
    let bottom = plane + bottom * logits.stride(2);
    let a = interpolate(logits[top + left], logits[top + right], fx);
    let b = interpolate(logits[bottom + left], logits[bottom + right], fx);
    interpolate(a, b, fy)
}

#[cube(launch)]
fn project_labels(logits: &Tensor<f32>, labels: &mut Tensor<u32>, x: CropAxis, y: CropAxis) {
    let pixel = ABSOLUTE_POS;
    if pixel >= labels.len() {
        terminate!();
    }
    let width = labels.shape(1);
    let (cx0, cx1, fx) = sample_axis(pixel % width, x.canvas, x.start, x.extent, width);
    let (cy0, cy1, fy) = sample_axis(pixel / width, y.canvas, y.start, y.extent, labels.shape(0));
    let logit_width = logits.shape(3);
    let logit_height = logits.shape(2);
    let x0 = sample_axis(cx0, logit_width, 0, logit_width, x.canvas);
    let x1 = sample_axis(cx1, logit_width, 0, logit_width, x.canvas);
    let y0 = sample_axis(cy0, logit_height, 0, logit_height, y.canvas);
    let y1 = sample_axis(cy1, logit_height, 0, logit_height, y.canvas);

    let classes = logits.shape(1);
    let mut best = f32::new(f64::NEG_INFINITY);
    let mut label = 0u32;
    for class in 0..classes {
        let plane = class * logits.stride(1);
        let a = interpolate(
            sample_canvas(logits, plane, x0, y0),
            sample_canvas(logits, plane, x1, y0),
            fx,
        );
        let b = interpolate(
            sample_canvas(logits, plane, x0, y1),
            sample_canvas(logits, plane, x1, y1),
            fx,
        );
        let score = interpolate(a, b, fy);
        if score > best {
            best = score;
            label = class as u32;
        }
    }
    labels[pixel] = if classes == 1 {
        u32::cast_from(best > 0.0)
    } else {
        label
    };
}

/// Return `None` if this tensor or output needs the portable projection path.
pub(crate) fn project(
    logits: &BurnTensor<4>,
    canvas: [usize; 2],
    [left, top, crop_w, crop_h]: [usize; 4],
    [width, height]: [u32; 2],
) -> crate::Result<Option<SemanticMask>> {
    let [batch, classes, h, w] = logits.dims();
    if batch != 1
        || [classes, h, w, crop_w, crop_h].contains(&0)
        || left.checked_add(crop_w).is_none_or(|end| end > canvas[0])
        || top.checked_add(crop_h).is_none_or(|end| end > canvas[1])
        || width == 0
        || height == 0
    {
        return Err("invalid semantic projection dimensions".into());
    }
    let Some(bytes) = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
    else {
        return Ok(None);
    };
    if logits.dtype() != DType::F32 || u32::try_from(bytes).is_err() {
        return Ok(None);
    }
    let Ok(fused) = logits.clone().try_into_primitive::<Wgpu>() else {
        return Ok(None);
    };
    let input = fused
        .client
        .clone()
        .resolve_tensor_float::<CubeBackend>(fused)?;
    let client = input.client.clone();
    if input.meta.is_tiled()
        || input.required_address_type() != AddressType::U32
        || bytes as u64 > client.properties().memory.max_page_size
    {
        return Ok(None);
    }

    let buffer = client.empty(bytes);
    let output = CubeTensor::new_contiguous(
        client.clone(),
        input.device.clone(),
        [height as usize, width as usize].into(),
        buffer.clone(),
        DType::U32,
    );
    let dim = CubeDim::new_1d(64);
    project_labels::launch(
        &client,
        cubecl::calculate_cube_count_elemwise(&client, bytes / 4, dim),
        dim,
        input.into_tensor_arg(),
        output.into_tensor_arg(),
        CropAxisLaunch::new(canvas[0], left, crop_w),
        CropAxisLaunch::new(canvas[1], top, crop_h),
    );
    let bytes = client.read_one(buffer)?;
    let data = TensorData::from_bytes(bytes, [height as usize, width as usize], DType::U32)
        .try_into_vec::<u32>()?;
    Ok(Some(SemanticMask {
        width,
        height,
        data,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flex_uses_the_portable_projection() {
        let logits =
            BurnTensor::<4>::from_floats([[[[1.0]], [[2.0]]]], &burn::tensor::Device::flex());
        assert!(
            project(&logits, [1, 1], [0, 0, 1, 1], [1, 1])
                .unwrap()
                .is_none()
        );
        assert_eq!(logits.into_data().as_slice::<f32>().unwrap(), [1.0, 2.0]);
    }

    #[test]
    #[ignore = "requires a WGPU device"]
    fn wgpu_dense_semantic_projection_matches_two_bilinear_resizes() {
        let (device, _) = crate::default_wgpu_device();
        // NHWC backing storage viewed as NCHW. Equal logits for classes 1 and 2
        // exercise lower-index tie breaking through both interpolation stages.
        let logits = BurnTensor::<4>::from_floats(
            [[
                [[0.0, 4.0, 4.0], [1.0, 3.0, 3.0], [2.0, 2.0, 2.0]],
                [[2.0, 2.0, 2.0], [3.0, 1.0, 1.0], [4.0, 0.0, 0.0]],
            ]],
            &device,
        )
        .permute([0, 3, 1, 2]);
        assert!(
            project(&logits, [7, 5], [1, 1, 5, 3], [u32::MAX, 2])
                .unwrap()
                .is_none()
        );
        let mask = project(&logits, [7, 5], [1, 1, 5, 3], [6, 4])
            .unwrap()
            .unwrap();
        // PyTorch interpolate to 5x7, crop rows 1:4 / columns 1:6, then resize to 4x6.
        assert_eq!(
            mask.data,
            [
                1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0
            ]
        );

        let logits = BurnTensor::<4>::from_floats([[[[-1.0, 1.0]]]], &device);
        let binary = project(&logits, [5, 3], [0, 0, 5, 3], [7, 1])
            .unwrap()
            .unwrap();
        assert_eq!(binary.data, [0, 0, 0, 0, 1, 1, 1]);
    }
}
