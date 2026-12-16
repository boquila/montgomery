//! Burn tracks gradients at the dispatch layer. Only the inner float tensors
//! cross into the WGPU kernels, keeping the original autodiff nodes intact.
use burn::{
    backend::{BackendTensor, BackendTypes, Dispatch, DispatchKindConversion, DispatchTensor},
    tensor::Tensor,
};
use burn_autodiff::{Autodiff, ops::NodeGuard};
use burn_wgpu::Wgpu;

pub(crate) type Primitive = <Wgpu as BackendTypes>::FloatTensorPrimitive;

fn wgpu(tensor: DispatchTensor) -> Option<Primitive> {
    match <DispatchTensor as DispatchKindConversion<Wgpu>>::try_into_backend(tensor).ok()? {
        BackendTensor::Float(x) => Some(x),
        _ => None,
    }
}

pub(crate) fn tracked<const D: usize>(input: Tensor<D>) -> Option<(Primitive, NodeGuard)> {
    let (inner, node) = input
        .try_into_primitive::<Autodiff<Dispatch>>()
        .ok()?
        .into_parts();
    Some((wgpu(inner)?, node))
}

pub(crate) fn dispatch(x: Primitive) -> DispatchTensor {
    DispatchTensor::from_backend(BackendTensor::<Wgpu>::Float(x))
}

pub(crate) fn gradient(tensor: DispatchTensor) -> Primitive {
    wgpu(tensor).expect("a WGPU operation must receive a WGPU gradient")
}
