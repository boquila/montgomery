//! Register-tiled FP32 convolutions for the YOLO26 dense predictors.

use burn::{
    backend::{
        DispatchDevice,
        ops::{ConvOptions, ModuleOps},
    },
    tensor::{DType, Tensor},
};
use burn_fusion::custom::{
    CustomOpIr, HandleContainer, OperationFn, OperationIr, StreamId, TensorIr,
};
use burn_wgpu::{CubeBackend, CubeTensor, Wgpu};
use cubecl::{
    ir::{ElemType, FloatKind},
    prelude::AddressType,
};
use cubek::{
    convolution::{
        ConvolutionArgs, ConvolutionInputs, Strategy, UnitStrategy, UnitTiling, launch_ref,
    },
    matmul::definition::{MatmulElems, MatmulGlobalElems},
    std::InputBinding,
};

mod winograd;

pub(super) fn winograd_weight(weight: &Tensor<4>) -> Tensor<3> {
    winograd::weight(weight)
}

/// Burn's native tuner already offers accelerated implicit convolutions wherever FP32/TF32 tiles exist.
pub(super) fn supported(weight: &Tensor<4>) -> bool {
    let device = weight.device();
    let DispatchDevice::Cube(device) = device.as_dispatch() else {
        return false;
    };
    let client = device.client();
    let matrix = &client.properties().features.matmul;
    weight.dtype() == DType::F32
        && client.name() == "wgpu<spirv>"
        && !matrix.cmma.iter().chain(&matrix.mma).any(|tile| {
            matches!(
                tile.a_type,
                ElemType::Float(FloatKind::F32 | FloatKind::TF32)
            ) && tile.a_type == tile.b_type
                && tile.cd_type == ElemType::Float(FloatKind::F32)
        })
}

/// Queue one prepared convolution and optional SiLU on the input's Burn fusion stream.
pub(super) fn conv3x3(
    input: &Tensor<4>,
    weight: Tensor<4>,
    bias: Tensor<1>,
    stride: usize,
    activate: bool,
    packed: Option<Tensor<3>>,
) -> Option<Tensor<4>> {
    let [batch, channels, height, width] = input.dims();
    let [outputs, weight_channels, kh, kw] = weight.dims();
    if [batch, channels, height, width, outputs].contains(&0)
        || !matches!(stride, 1 | 2)
        || [kh, kw] != [3, 3]
        || channels != weight_channels
        || bias.dims() != [outputs]
        || [input.dtype(), weight.dtype(), bias.dtype()] != [DType::F32; 3]
        || input.device() != weight.device()
        || input.device() != bias.device()
    {
        return None;
    }
    let x = input.clone().try_into_primitive::<Wgpu>().ok()?;
    let w = weight.try_into_primitive::<Wgpu>().ok()?;
    let b = bias.try_into_primitive::<Wgpu>().ok()?;
    let packed = match packed {
        Some(tensor) => {
            if stride != 1
                || !activate
                || tensor.dims() != [16, channels, outputs]
                || tensor.dtype() != DType::F32
                || tensor.device() != input.device()
            {
                return None;
            }
            Some(tensor.try_into_primitive::<Wgpu>().ok()?)
        }
        None => None,
    };
    let client = x.client.clone();
    let out_id = client.create_empty_handle();
    let shape = [
        batch,
        outputs,
        height.div_ceil(stride),
        width.div_ceil(stride),
    ];
    let out = TensorIr::uninit(out_id, shape.into(), DType::F32);
    let mut inputs = vec![x.into_ir(), w.into_ir(), b.into_ir()];
    let name = if let Some(packed) = packed {
        inputs.push(packed.into_ir());
        "montgomery::winograd_conv3x3_silu"
    } else if activate {
        "montgomery::dense_conv3x3_silu"
    } else {
        "montgomery::dense_conv3x3"
    };
    let op = CustomOpIr::new(name, &inputs, &[out]);
    let run = OperationFn(move |handles: &mut HandleContainer<_>| {
        let [x, w, b] = [0, 1, 2].map(|i| handles.get_float_tensor::<CubeBackend>(&inputs[i]));
        let packed = inputs.get(3);
        let fast = packed.and_then(|t| {
            winograd::launch(
                &x,
                &w,
                handles.get_float_tensor::<CubeBackend>(t),
                &b,
                shape,
            )
        });
        let result = fast.unwrap_or_else(|| {
            let x = launch(&x, &w, &b, shape, stride).unwrap_or_else(|| {
                CubeBackend::conv2d(
                    x,
                    w,
                    Some(b),
                    ConvOptions::new([stride; 2], [1; 2], [1; 2], 1),
                )
            });
            if activate {
                super::dense_activation::launch(x)
            } else {
                x
            }
        });
        handles.register_float_tensor::<CubeBackend>(&out_id, result);
        Ok(())
    });
    let output = client
        .register(StreamId::current(), OperationIr::Custom(op), run)
        .pop()?;
    Some(Tensor::from_primitive::<Wgpu>(output))
}

/// CubeK accepts NHWC/OHWI and returns NHWC. Permuting these bindings only changes metadata.
fn launch(
    x: &CubeTensor,
    w: &CubeTensor,
    b: &CubeTensor,
    [n, c, h, width]: [usize; 4],
    stride: usize,
) -> Option<CubeTensor> {
    if [x, w, b]
        .iter()
        .any(|t| t.meta.is_tiled() || t.required_address_type() != AddressType::U32)
        || b.meta.strides()[0] != 1
    {
        return None;
    }
    let client = &x.client;
    let bytes = [n, c, h, width, size_of::<f32>()]
        .into_iter()
        .try_fold(1usize, usize::checked_mul)?;
    if u32::try_from(bytes).is_err() || bytes as u64 > client.properties().memory.max_page_size {
        return None;
    }
    let dtype = ElemType::Float(FloatKind::F32);
    let nhwc = |t: &CubeTensor| {
        let mut t = t.clone();
        t.meta.permute(&[0, 2, 3, 1]).ok()?;
        Some(InputBinding::new(t.binding(), dtype))
    };
    let input = nhwc(x)?;
    let weight = nhwc(w)?;
    let mut output = CubeTensor::new_contiguous(
        client.clone(),
        x.device.clone(),
        [n, h, width, c].into(),
        client.empty(bytes),
        DType::F32,
    );
    launch_ref(
        &Strategy::Unit(UnitStrategy::Fixed(UnitTiling::BALANCED)),
        client,
        ConvolutionInputs::Forward {
            input,
            weight,
            bias: Some(InputBinding::new(b.clone().binding(), dtype)),
            out: output.clone().binding(),
        },
        ConvolutionArgs {
            stride: [stride; 2],
            padding: [1; 2],
            dilation: [1; 2],
        },
        MatmulElems::from_globals(&MatmulGlobalElems {
            lhs: dtype,
            rhs: dtype,
            out: dtype,
        }),
    )
    .ok()?;
    output.meta.permute(&[0, 3, 1, 2]).ok()?;
    Some(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, TensorData, module::conv2d};

    #[test]
    fn flex_keeps_the_native_convolution() {
        let device = Device::flex();
        let input = Tensor::<4>::ones([1, 4, 5, 6], &device);
        let weight = Tensor::<4>::ones([8, 4, 3, 3], &device);
        assert!(!supported(&weight));
        assert!(conv3x3(&input, weight, Tensor::zeros([8], &device), 1, true, None).is_none());
    }

    #[test]
    fn winograd_marks_taps_that_would_underflow_the_filter_transform() {
        let device = Device::flex();
        let mut kernel = vec![0.0; 18];
        kernel[4] = f32::from_bits(1);
        kernel[13] = 1.0;
        let weight = Tensor::<4>::from_data(TensorData::new(kernel, [2, 1, 3, 3]), &device);
        let transformed = winograd_weight(&weight)
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let (pairs, remainder) = transformed.as_chunks::<2>();
        assert!(remainder.is_empty());
        assert!(pairs.iter().any(|[tiny, _]| tiny.is_nan()));
        assert!(pairs.iter().all(|[_, normal]| normal.is_finite()));
    }

    #[test]
    #[ignore = "requires a WGPU device"]
    fn wgpu_dense_winograd_matches_convolution_silu_at_edges_and_extreme_input() {
        let (device, _) = crate::default_wgpu_device();
        let [n, ic, h, width, oc] = [2, 16, 5, 7, 32];
        let values = |n: usize, prime: usize| {
            (0..n)
                .map(|i| ((i * prime % 251) as f32 - 125.) / 127.)
                .collect()
        };
        let channels = Tensor::<4>::from_data(
            TensorData::new(values(n * ic * h * width, 59), [n, ic, h, width]),
            &device,
        );
        let weight = Tensor::<4>::from_data(
            TensorData::new(values(oc * ic * 9, 47), [oc, ic, 3, 3]),
            &device,
        );
        let bias = Tensor::<1>::from_data(TensorData::new(values(oc, 23), [oc]), &device);
        let reference = conv2d(
            channels.clone(),
            weight.clone(),
            Some(bias.clone()),
            ConvOptions::new([1; 2], [1; 2], [1; 2], 1),
        );
        let reference = (reference.clone() / ((-reference).exp() + 1.0))
            .into_data()
            .try_into_vec::<f32>()
            .unwrap();
        let actual = conv3x3(
            &channels,
            weight.clone(),
            bias,
            1,
            true,
            Some(winograd_weight(&weight)),
        )
        .unwrap();
        assert_eq!(actual.dims(), [n, oc, h, width]);
        for (observed, expected) in actual
            .into_data()
            .try_into_vec::<f32>()
            .unwrap()
            .into_iter()
            .zip(reference)
        {
            assert!(
                (observed - expected).abs() < 3e-4,
                "{observed} vs {expected}"
            );
        }

        // The middle Winograd coordinates overflow when two adjacent 2e38 inputs are added.
        // The original convolution with this center tap and the resulting SiLU are finite.
        let channels = Tensor::<4>::full([1, ic, h, width], 2e38f32, &device);
        let mut kernel = vec![0.0f32; oc * ic * 9];
        for o in 0..oc {
            kernel[(o * ic + o % ic) * 9 + 4] = 0.125;
        }
        let weight = Tensor::<4>::from_data(TensorData::new(kernel, [oc, ic, 3, 3]), &device);
        let actual = conv3x3(
            &channels,
            weight.clone(),
            Tensor::zeros([oc], &device),
            1,
            true,
            Some(winograd_weight(&weight)),
        )
        .unwrap();
        assert!(
            actual
                .into_data()
                .try_into_vec::<f32>()
                .unwrap()
                .into_iter()
                .all(|v| v == 2e38f32 * 0.125)
        );

        // Match the native spatial kernel's denormal mode on this backend.
        let channels = Tensor::<4>::full([1, ic, h, width], 2.0f32.powi(120), &device);
        let mut kernel = vec![0.0; oc * ic * 9];
        for o in 0..oc {
            kernel[(o * ic + o % ic) * 9 + 4] = f32::from_bits(1);
        }
        let weight = Tensor::<4>::from_data(TensorData::new(kernel, [oc, ic, 3, 3]), &device);
        let reference = conv2d(
            channels.clone(),
            weight.clone(),
            None,
            ConvOptions::new([1; 2], [1; 2], [1; 2], 1),
        );
        let reference = (reference.clone() / ((-reference).exp() + 1.0)).into_data();
        let actual = conv3x3(
            &channels,
            weight.clone(),
            Tensor::zeros([oc], &device),
            1,
            true,
            Some(winograd_weight(&weight)),
        )
        .unwrap()
        .into_data();
        assert_eq!(
            actual.as_slice::<f32>().unwrap(),
            reference.as_slice::<f32>().unwrap()
        );
    }

    #[test]
    #[ignore = "requires a WGPU device"]
    fn wgpu_dense_unit_conv_matches_native_with_padding_bias_and_rectangular_batches() {
        let (device, _) = crate::default_wgpu_device();
        let [n, h, width, ic, oc] = [2, 5, 7, 16, 32];
        let values = |n: usize, prime: usize| {
            (0..n)
                .map(|i| ((i * prime % 251) as f32 - 125.) / 127.)
                .collect()
        };
        let input = Tensor::<4>::from_data(
            TensorData::new(values(n * h * width * ic, 73), [n, h, width, ic]),
            &device,
        )
        .permute([0, 3, 1, 2]);
        let weight = Tensor::<4>::from_data(
            TensorData::new(values(oc * 9 * ic, 89), [oc, 3, 3, ic]),
            &device,
        )
        .permute([0, 3, 1, 2]);
        let bias = Tensor::<1>::from_data(TensorData::new(values(oc, 59), [oc]), &device);
        let reference = conv2d(
            input.clone(),
            weight.clone(),
            Some(bias.clone()),
            ConvOptions::new([1; 2], [1; 2], [1; 2], 1),
        );
        let actual = conv3x3(&input, weight.clone(), bias.clone(), 1, false, None).unwrap();
        let expected = reference.into_data().try_into_vec::<f32>().unwrap();
        let observed = actual.into_data().try_into_vec::<f32>().unwrap();
        assert_eq!(observed.len(), expected.len());
        assert!(
            observed
                .iter()
                .zip(&expected)
                .all(|(a, b)| (a - b).abs() < 3e-4)
        );

        let stride_two = conv3x3(&input, weight.clone(), bias.clone(), 2, false, None).unwrap();
        assert_eq!(stride_two.dims(), [n, oc, h.div_ceil(2), width.div_ceil(2)]);
        let reference_two = conv2d(
            input.clone(),
            weight.clone(),
            Some(bias.clone()),
            ConvOptions::new([2; 2], [1; 2], [1; 2], 1),
        )
        .into_data();
        for (got, expected) in stride_two
            .into_data()
            .iter::<f32>()
            .zip(reference_two.iter::<f32>())
        {
            assert!((got - expected).abs() < 3e-4);
        }
        let activated = conv3x3(&input, weight.clone(), bias.clone(), 2, true, None).unwrap();
        for (got, expected) in activated
            .into_data()
            .iter::<f32>()
            .zip(reference_two.iter::<f32>())
        {
            let expected = expected / (1.0 + (-expected).exp());
            assert!((got - expected).abs() < 3e-4);
        }

        // Exercise the real low-level kernel separately from the inference fallback.
        let resolve = |t: Tensor<4>| {
            let t = t.try_into_primitive::<Wgpu>().unwrap();
            t.client
                .clone()
                .resolve_tensor_float::<CubeBackend>(t)
                .unwrap()
        };
        let bias = bias.try_into_primitive::<Wgpu>().unwrap();
        let bias = bias
            .client
            .clone()
            .resolve_tensor_float::<CubeBackend>(bias)
            .unwrap();
        let x = resolve(input);
        let w = resolve(weight);
        assert!(launch(&x, &w, &bias, [n, oc, usize::MAX, width], 1).is_none());
        let Some(raw) = launch(&x, &w, &bias, [n, oc, h, width], 1) else {
            // Some software adapters lack the resources for this particular tiling.
            // The registered operation above must still have matched the native result.
            return;
        };
        let bytes = raw.client.read_one(raw.handle).unwrap();
        let packed = TensorData::from_bytes(bytes, [n, h, width, oc], DType::F32)
            .try_into_vec::<f32>()
            .unwrap();
        for (index, &value) in expected.iter().enumerate() {
            let pixel = index % (h * width);
            let channel = index / (h * width) % oc;
            let batch = index / (h * width * oc);
            assert!((packed[(batch * h * width + pixel) * oc + channel] - value).abs() < 3e-4);
        }
    }
}
