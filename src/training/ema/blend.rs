//! One WGPU operation per parameter, including the first update of each shape.
use burn::tensor::{DType, Tensor as BurnTensor};
use burn_fusion::custom::{
    CustomOpIr, HandleContainer, OperationFn, OperationIr, StreamId, TensorIr,
};
use burn_wgpu::{CubeBackend, CubeTensor, Wgpu};
use cubecl::prelude::*;

#[cube(launch)]
fn blend(
    ema: &Tensor<f32>,
    current: &Tensor<f32>,
    output: &mut Tensor<f32>,
    decay: f32,
    incoming: f32,
) {
    let i = ABSOLUTE_POS;
    if i < output.len() {
        output[i] = ema[i] * decay + current[i] * incoming;
    }
}

pub(super) fn apply<const D: usize>(
    ema: &BurnTensor<D>,
    current: &BurnTensor<D>,
    decay: f32,
) -> Option<BurnTensor<D>> {
    let n = ema.shape().num_elements();
    if n == 0
        || n > u32::MAX as usize / 4
        || ema.dtype() != DType::F32
        || current.dtype() != DType::F32
        || current.device() != ema.device()
    {
        return None;
    }
    let a = ema.clone().try_into_primitive::<Wgpu>().ok()?;
    let b = current.clone().try_into_primitive::<Wgpu>().ok()?;
    let client = a.client.clone();
    if n as u64 * 4 > client.device().client().properties().memory.max_page_size {
        return None;
    }
    let output_id = client.create_empty_handle();
    let output = TensorIr::uninit(output_id, a.shape.clone(), DType::F32);
    let inputs = [a.into_ir(), b.into_ir()];
    let op = CustomOpIr::new("montgomery::ema", &inputs, &[output]);
    let run = OperationFn(move |handles: &mut HandleContainer<_>| {
        let [a, b] = inputs.each_ref().map(|t| {
            burn_cubecl::kernel::into_contiguous(burn_cubecl::kernel::untile(
                handles.get_float_tensor::<CubeBackend>(t),
            ))
        });
        let client = a.client.clone();
        let out = CubeTensor::new_contiguous(
            client.clone(),
            a.device.clone(),
            a.meta.shape().clone(),
            client.empty(n * 4),
            DType::F32,
        );
        let dim = CubeDim::new_1d(128);
        blend::launch(
            &client,
            cubecl::calculate_cube_count_elemwise(&client, n, dim),
            dim,
            a.into_tensor_arg(),
            b.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            decay,
            1.0 - decay,
        );
        handles.register_float_tensor::<CubeBackend>(&output_id, out);
        Ok(())
    });
    let out = client
        .register(StreamId::current(), OperationIr::Custom(op), run)
        .pop()?;
    Some(BurnTensor::from_primitive::<Wgpu>(out))
}

#[test]
#[ignore = "requires a WGPU device"]
fn wgpu_ema_blends_strided_weights_without_updating_the_model() {
    use burn::tensor::{TensorData, Tolerance};
    let device = crate::default_wgpu_device().0;
    let values = (0..35).map(|i| i as f32 * 0.07 - 1.0).collect();
    let weights = BurnTensor::<2>::from_data(TensorData::new(values, [5, 7]), &device).transpose();
    let saved = weights.to_data();
    let mut ema = BurnTensor::<2>::ones([7, 5], &device);
    for decay in [0., 0.35, 0.9999] {
        let expected = ema.clone() * decay + weights.clone() * (1.0 - decay);
        ema = apply(&ema, &weights, decay).unwrap();
        ema.to_data()
            .assert_approx_eq::<f32>(&expected.into_data(), Tolerance::rel_abs(1e-6, 1e-6));
        assert_eq!(saved, weights.to_data());
    }
}
