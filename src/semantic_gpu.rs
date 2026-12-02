//! Project stride-resolution semantic logits or depth to source-image pixels.

use burn::tensor::{DType, Tensor as BurnTensor, TensorData};
use burn_wgpu::{CubeBackend, CubeTensor, Wgpu};
use cubecl::prelude::*;

use crate::{DepthMap, SemanticMask};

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

#[derive(Clone, Copy, CubeType)]
#[expand(derive(Clone))]
struct Samples {
    lo: usize,
    mid: usize,
    hi: usize,
    lo_weight: f32,
    mid_weight: f32,
    hi_weight: f32,
}

#[cube]
fn samples(index: usize, output: usize, crop: CropAxis, input: usize, stride: usize) -> Samples {
    let (a, b, f) = sample_axis(index, crop.canvas, crop.start, crop.extent, output);
    let (lo, mid, fa) = sample_axis(a, input, 0, input, crop.canvas);
    let (next, hi, fb) = sample_axis(b, input, 0, input, crop.canvas);
    // Adjacent canvas pixels reach at most three original samples when the canvas upsamples
    // the head. Combine both interpolation stages' weights once for every class.
    let mut lo_weight = (1.0 - fa) * (1.0 - f);
    let mut mid_weight = fa * (1.0 - f) + (1.0 - fb) * f;
    let mut hi_weight = fb * f;
    if next == lo {
        mid_weight = fa * (1.0 - f) + fb * f;
        lo_weight = 1.0 - mid_weight;
        hi_weight = 0.0;
    }
    Samples {
        lo: lo * stride,
        mid: mid * stride,
        hi: hi * stride,
        lo_weight,
        mid_weight,
        hi_weight,
    }
}

#[cube]
fn sample_row(logits: &Tensor<f32>, row: usize, x: &Samples) -> f32 {
    let mut value = logits[row + x.lo] * x.lo_weight + logits[row + x.mid] * x.mid_weight;
    if x.hi_weight != 0.0 {
        value += logits[row + x.hi] * x.hi_weight;
    }
    value
}

#[cube]
fn sample_plane(logits: &Tensor<f32>, plane: usize, x: &Samples, y: &Samples) -> f32 {
    let mut value = sample_row(logits, plane + y.lo, x) * y.lo_weight
        + sample_row(logits, plane + y.mid, x) * y.mid_weight;
    if y.hi_weight != 0.0 {
        value += sample_row(logits, plane + y.hi, x) * y.hi_weight;
    }
    value
}

#[cube(launch)]
fn project_map<T: Numeric>(
    logits: &Tensor<f32>,
    out: &mut Tensor<T>,
    x: CropAxis,
    y: CropAxis,
    #[comptime] depth: bool,
) {
    let pixel = ABSOLUTE_POS;
    if pixel >= out.len() {
        terminate!();
    }
    let width = out.shape(1);
    let x = samples(pixel % width, width, x, logits.shape(3), logits.stride(3));
    let y = samples(
        pixel / width,
        out.shape(0),
        y,
        logits.shape(2),
        logits.stride(2),
    );
    if comptime!(depth) {
        out[pixel] = T::cast_from(sample_plane(logits, 0, &x, &y));
        terminate!();
    }

    let classes = logits.shape(1);
    let mut best = f32::new(f64::NEG_INFINITY);
    let mut label = 0u32;
    for class in 0..classes {
        let plane = class * logits.stride(1);
        let score = sample_plane(logits, plane, &x, &y);
        if score > best {
            best = score;
            label = class as u32;
        }
    }
    out[pixel] = if classes == 1 {
        T::cast_from(best > 0.0)
    } else {
        T::cast_from(label)
    };
}

/// Return `None` if this tensor or output needs the portable projection path.
pub(crate) fn project(
    logits: &BurnTensor<4>,
    canvas: [usize; 2],
    crop: [usize; 4],
    [width, height]: [u32; 2],
) -> crate::Result<Option<SemanticMask>> {
    Ok(
        project_values(logits, canvas, crop, [width, height])?.map(|data| SemanticMask {
            width,
            height,
            data,
        }),
    )
}

pub(crate) fn project_depth(
    depth: &BurnTensor<4>,
    canvas: [usize; 2],
    crop: [usize; 4],
    [width, height]: [u32; 2],
) -> crate::Result<Option<DepthMap>> {
    Ok(
        project_values(depth, canvas, crop, [width, height])?.map(|data| DepthMap {
            width,
            height,
            data,
        }),
    )
}

fn project_values<T: Numeric + burn::tensor::Element>(
    logits: &BurnTensor<4>,
    canvas: [usize; 2],
    [left, top, crop_w, crop_h]: [usize; 4],
    [width, height]: [u32; 2],
) -> crate::Result<Option<Vec<T>>> {
    let [batch, classes, h, w] = logits.dims();
    let dtype = T::dtype();
    let depth = dtype == DType::F32;
    if batch != 1
        || (depth && classes != 1)
        || [classes, h, w, crop_w, crop_h].contains(&0)
        || left.checked_add(crop_w).is_none_or(|end| end > canvas[0])
        || top.checked_add(crop_h).is_none_or(|end| end > canvas[1])
        || width == 0
        || height == 0
    {
        return Err("invalid dense projection dimensions".into());
    }
    let Some(bytes) = (width as usize)
        .checked_mul(height as usize)
        .and_then(|n| n.checked_mul(4))
    else {
        return Ok(None);
    };
    if logits.dtype() != DType::F32
        || u32::try_from(bytes).is_err()
        || canvas[0] < w
        || canvas[1] < h
    {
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
        dtype,
    );
    let dim = CubeDim::new_1d(64);
    project_map::launch::<T>(
        &client,
        cubecl::calculate_cube_count_elemwise(&client, bytes / 4, dim),
        dim,
        input.into_tensor_arg(),
        output.into_tensor_arg(),
        CropAxisLaunch::new(canvas[0], left, crop_w),
        CropAxisLaunch::new(canvas[1], top, crop_h),
        depth,
    );
    let bytes = client.read_one(buffer)?;
    let data = TensorData::from_bytes(bytes, [height as usize, width as usize], dtype)
        .try_into_vec::<T>()?;
    Ok(Some(data))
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

        let depth = BurnTensor::<4>::from_floats([[[[-1.0, 4.0, 1.0], [2.0, -3.0, 5.0]]]], &device);
        let map = project_depth(&depth, [7, 5], [1, 1, 5, 3], [6, 4])
            .unwrap()
            .unwrap();
        let expected = [
            -0.12857, 1.15714, 2.58571, 2.96071, 2.28214, 1.67143, 0.26429, 0.74643, 1.28214,
            1.70179, 2.00536, 2.27857, 0.73571, 0.25357, -0.28214, 0.19107, 1.67321, 3.00714,
            1.12857, -0.15714, -1.58571, -1.06786, 1.39643, 3.61429,
        ];
        assert_eq!([map.width, map.height], [6, 4]);
        assert!(
            map.data
                .iter()
                .zip(expected)
                .all(|(a, b)| (a - b).abs() < 1e-5)
        );
    }
}
