//! Fold an FP32 Conv-BN pair with a single dispatch when loading WGPU weights.
use burn::tensor::{DType, Tensor as BurnTensor};
use burn_fusion::custom::{
    CustomOpIr, HandleContainer, OperationFn, OperationIr, StreamId, TensorIr,
};
use burn_wgpu::{CubeBackend, CubeTensor, Wgpu};
use cubecl::prelude::*;

#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn fold(
    weight: &Tensor<f32>,
    gamma: &Tensor<f32>,
    beta: &Tensor<f32>,
    mean: &Tensor<f32>,
    var: &Tensor<f32>,
    out: &mut Tensor<f32>,
    bias: &mut Tensor<f32>,
    epsilon: f32,
) {
    let i = ABSOLUTE_POS;
    if i >= out.len() {
        terminate!();
    }
    let width = out.len() / bias.len();
    let c = i / width;
    let scale = gamma[c] / f32::sqrt(var[c] + epsilon);
    out[i] = weight[i] * scale;
    if i == c * width {
        bias[c] = beta[c] - mean[c] * scale;
    }
}

pub(super) fn prepare(
    weight: &BurnTensor<4>,
    stats: &[BurnTensor<1>; 4],
    epsilon: f32,
) -> Option<(BurnTensor<4>, BurnTensor<1>)> {
    let n = weight.shape().num_elements();
    let c = weight.dims()[0];
    if n == 0
        || n > u32::MAX as usize / 4
        || stats
            .iter()
            .any(|t| t.dims() != [c] || t.device() != weight.device())
    {
        return None;
    }
    let w = weight.clone().try_into_primitive::<Wgpu>().ok()?;
    let [Some(gamma), Some(beta), Some(mean), Some(var)] = stats
        .each_ref()
        .map(|t| t.clone().try_into_primitive::<Wgpu>().ok())
    else {
        return None;
    };
    let client = w.client.clone();
    if n as u64 * 4 > client.device().client().properties().memory.max_page_size {
        return None;
    }
    let outputs = [w.shape.clone(), gamma.shape.clone()]
        .map(|shape| TensorIr::uninit(client.create_empty_handle(), shape, DType::F32));
    let inputs = [w, gamma, beta, mean, var].map(|t| t.into_ir());
    let op = CustomOpIr::new("montgomery::fold_bn", &inputs, &outputs);
    let run = OperationFn(move |handles: &mut HandleContainer<_>| {
        let [w, g, b, m, v] = inputs.each_ref().map(|t| {
            burn_cubecl::kernel::into_contiguous(burn_cubecl::kernel::untile(
                handles.get_float_tensor::<CubeBackend>(t),
            ))
        });
        let client = w.client.clone();
        let [out, bias] = outputs.each_ref().map(|o| {
            CubeTensor::new_contiguous(
                client.clone(),
                w.device.clone(),
                o.shape.clone(),
                client.empty(o.shape.num_elements() * 4),
                DType::F32,
            )
        });
        let dim = CubeDim::new_1d(128);
        fold::launch(
            &client,
            cubecl::calculate_cube_count_elemwise(&client, n, dim),
            dim,
            w.into_tensor_arg(),
            g.into_tensor_arg(),
            b.into_tensor_arg(),
            m.into_tensor_arg(),
            v.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            bias.clone().into_tensor_arg(),
            epsilon,
        );
        handles.register_float_tensor::<CubeBackend>(&outputs[0].id, out);
        handles.register_float_tensor::<CubeBackend>(&outputs[1].id, bias);
        Ok(())
    });
    let [weight, bias]: [_; 2] = client
        .register(StreamId::current(), OperationIr::Custom(op), run)
        .try_into()
        .ok()?;
    Some((
        BurnTensor::from_primitive::<Wgpu>(weight),
        BurnTensor::from_primitive::<Wgpu>(bias),
    ))
}

#[test]
#[ignore = "requires a WGPU device"]
fn wgpu_fold_matches_unfused_weight_and_bias() {
    use burn::tensor::{TensorData, Tolerance};
    let device = crate::default_wgpu_device().0;
    let w = BurnTensor::<4>::from_data(
        TensorData::new(
            (0..270).map(|i| i as f32 / 270. - 0.5).collect(),
            [5, 6, 3, 3],
        ),
        &device,
    )
    .swap_dims(2, 3);
    let params = [
        [1.0, -0.5, 0.0, 1.3, 1.1],
        [0.2, 0., 0.1, -0.4, 1.],
        [-1., -2., 0., 1., 2.],
        [0.0, 0.05, 1., 1.4, 5.],
    ]
    .map(|x| BurnTensor::<1>::from_floats(x, &device));
    let [gamma, beta, mean, var] = params.clone();
    for eps in [1.0e-3f32, 1.0e-5] {
        let (actual, bias) = prepare(&w, &params, eps).unwrap();
        let scale = gamma.clone() / (var.clone() + eps).sqrt();
        let expected_bias = beta.clone() - mean.clone() * scale.clone();
        let expected = w.clone() * scale.reshape([5, 1, 1, 1]);
        let tol = Tolerance::rel_abs(1e-6, 1e-6);
        actual
            .into_data()
            .assert_approx_eq::<f32>(&expected.into_data(), tol);
        bias.into_data()
            .assert_approx_eq::<f32>(&expected_bias.into_data(), tol);
    }
}
