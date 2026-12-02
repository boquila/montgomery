//! FP32 SiLU for the prepared YOLO26 dense inference graphs.

use burn::{
    backend::ops::FloatTensorOps,
    tensor::{DType, Tensor as BurnTensor},
};
use burn_fusion::custom::{
    CustomOpIr, HandleContainer, OperationFn, OperationIr, StreamId, TensorIr,
};
use burn_wgpu::{CubeBackend, CubeTensor, Wgpu};
use cubecl::prelude::*;

#[cube(launch)]
fn apply_silu(input: &Tensor<f32>, output: &mut Tensor<f32>, #[comptime] physical: bool) {
    let p = ABSOLUTE_POS;
    if p >= output.len() {
        terminate!();
    }
    let offset = if comptime!(physical) {
        p
    } else {
        let w = p % input.shape(3);
        let row = p / input.shape(3);
        let h = row % input.shape(2);
        let plane = row / input.shape(2);
        let c = plane % input.shape(1);
        let n = plane / input.shape(1);
        n * input.stride(0) + c * input.stride(1) + h * input.stride(2) + w * input.stride(3)
    };
    let x = input[offset];
    output[p] = x / (1.0 + f32::exp(-x));
}

pub(super) fn launch(x: CubeTensor) -> CubeTensor {
    let elements = x.meta.shape().num_elements();
    if elements == 0
        || x.meta.is_tiled()
        || x.required_address_type() != AddressType::U32
        || elements as u64 > x.client.properties().memory.max_page_size / 4
    {
        let denominator = CubeBackend::float_exp(CubeBackend::float_neg(x.clone()));
        return CubeBackend::float_div(x, CubeBackend::float_add_scalar(denominator, 1.0.into()));
    }
    let client = x.client.clone();
    // Both NCHW and channels-last convolutions can be activated in physical memory order.
    // Broadcast and padded views need their original strides and a fresh compact destination.
    let physical = x.is_contiguous() || (x.is_contiguous_buffer() && x.is_nonoverlapping());
    let inplace = physical && x.can_mut();
    let output = if inplace {
        x.clone()
    } else {
        let mut out = CubeTensor::new_contiguous(
            client.clone(),
            x.device.clone(),
            x.meta.shape().clone(),
            client.empty(elements * size_of::<f32>()),
            DType::F32,
        );
        if physical {
            out.meta = x.meta.clone();
        }
        out
    };
    let out_arg = if inplace {
        x.as_tensor_alias(0)
    } else {
        output.clone().into_tensor_arg()
    };
    let dim = CubeDim::new_1d(256);
    apply_silu::launch(
        &client,
        cubecl::calculate_cube_count_elemwise(&client, elements, dim),
        dim,
        x.into_tensor_arg(),
        out_arg,
        physical,
    );
    output
}

pub(super) fn silu(input: BurnTensor<4>) -> BurnTensor<4> {
    let portable = |x: BurnTensor<4>| x.clone() / ((-x).exp() + 1.0);
    if input.dtype() != DType::F32 {
        return portable(input);
    }
    let Ok(x) = input.clone().try_into_primitive::<Wgpu>() else {
        return portable(input);
    };
    drop(input);
    let client = x.client.clone();
    let id = client.create_empty_handle();
    let out = TensorIr::uninit(id, x.shape.clone(), DType::F32);
    let x = x.into_ir();
    let op = CustomOpIr::new("montgomery::dense_silu", std::slice::from_ref(&x), &[out]);
    let run = OperationFn(move |handles: &mut HandleContainer<_>| {
        let input = handles.get_float_tensor::<CubeBackend>(&x);
        handles.register_float_tensor::<CubeBackend>(&id, launch(input));
        Ok(())
    });
    let output = client
        .register(StreamId::current(), OperationIr::Custom(op), run)
        .pop()
        .expect("SiLU has one output");
    BurnTensor::from_primitive::<Wgpu>(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, TensorData};

    fn check_layouts(device: &Device) {
        let input = BurnTensor::<4>::from_data(
            TensorData::new(
                (0..210).map(|i| (i as f32 - 100.) / 5.).collect(),
                [2, 5, 7, 3],
            ),
            device,
        );
        let nchw = input.clone().permute([0, 3, 1, 2]);
        let expanded = nchw
            .clone()
            .slice([0..1, 0..3, 1..4, 1..6])
            .expand([2, 3, 3, 5]);
        for x in [input, nchw, expanded] {
            let original = x.clone().into_data().try_into_vec::<f32>().unwrap();
            let actual = silu(x.clone()).into_data().try_into_vec::<f32>().unwrap();
            for (&value, got) in original.iter().zip(actual) {
                let expected = value / (1. + (-value).exp());
                assert!((got - expected).abs() <= 2e-6 * expected.abs().max(1.));
            }
            assert_eq!(x.into_data().try_into_vec::<f32>().unwrap(), original);
        }
    }

    #[test]
    fn flex_matches_the_silu_formula() {
        check_layouts(&Device::flex());
    }

    #[test]
    #[ignore = "requires a WGPU device"]
    fn wgpu_dense_silu_handles_channels_last_and_shared_strided_views() {
        check_layouts(&crate::default_wgpu_device().0);
    }
}
