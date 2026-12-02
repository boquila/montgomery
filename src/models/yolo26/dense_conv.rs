//! Register-tiled FP32 convolutions in the YOLO26 depth and semantic heads.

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

/// Queue one convolution on the input's Burn fusion stream. The caller applies its normal activation.
pub(super) fn conv3x3(input: &Tensor<4>, weight: Tensor<4>, bias: Tensor<1>) -> Option<Tensor<4>> {
    let [batch, channels, height, width] = input.dims();
    let [outputs, weight_channels, kh, kw] = weight.dims();
    if [batch, channels, height, width, outputs].contains(&0)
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
    let client = x.client.clone();
    let out_id = client.create_empty_handle();
    let shape = [batch, outputs, height, width];
    let out = TensorIr::uninit(out_id, shape.into(), DType::F32);
    let inputs = [x.into_ir(), w.into_ir(), b.into_ir()];
    let op = CustomOpIr::new("montgomery::dense_conv3x3", &inputs, &[out]);
    let run = OperationFn(move |handles: &mut HandleContainer<_>| {
        let [x, w, b] = inputs
            .each_ref()
            .map(|t| handles.get_float_tensor::<CubeBackend>(t));
        let result = launch(&x, &w, &b, shape).unwrap_or_else(|| {
            CubeBackend::conv2d(x, w, Some(b), ConvOptions::new([1; 2], [1; 2], [1; 2], 1))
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
            stride: [1; 2],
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
        assert!(conv3x3(&input, weight, Tensor::zeros([8], &device)).is_none());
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
        let actual = conv3x3(&input, weight.clone(), bias.clone()).unwrap();
        let expected = reference.into_data().try_into_vec::<f32>().unwrap();
        let observed = actual.into_data().try_into_vec::<f32>().unwrap();
        assert_eq!(observed.len(), expected.len());
        assert!(
            observed
                .iter()
                .zip(&expected)
                .all(|(a, b)| (a - b).abs() < 3e-4)
        );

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
        assert!(launch(&x, &w, &bias, [n, oc, usize::MAX, width]).is_none());
        let Some(raw) = launch(&x, &w, &bias, [n, oc, h, width]) else {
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
