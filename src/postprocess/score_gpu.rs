//! Emit at most four words per anchor before transferring a large GPU score matrix.
use super::Selection;
use burn::tensor::{DType, Int, Tensor as BurnTensor};
use burn_fusion::custom::{
    CustomOpIr, HandleContainer, OperationFn, OperationIr, StreamId, TensorIr,
};
use burn_wgpu::{CubeBackend, CubeTensor, Wgpu};
use cubecl::prelude::*;

pub(super) const EMPTY: u32 = u32::MAX;
pub(super) const OVERFLOW: u32 = u32::MAX - 1;

#[cube]
fn total_key(bits: u32) -> u32 {
    if bits >= 0x80000000u32 {
        !bits
    } else {
        bits ^ 0x80000000u32
    }
}

#[cube(launch)]
fn reduce(
    scores: &Tensor<f32>,
    out: &mut Tensor<u32>,
    threshold: u32,
    #[comptime] end_to_end: bool,
) {
    let n = ABSOLUTE_POS;
    let anchors = out.shape(1);
    if n >= out.shape(0) * anchors {
        terminate!();
    }
    let row = n / anchors * scores.stride(0) + (n % anchors) * scores.stride(1);
    let dst = n * out.shape(2);
    if comptime!(end_to_end) {
        // Only positive thresholds enter this path. Positive floats compare in bit order,
        // and the upper bound excludes every NaN and every negative number.
        let mut first = 0xffffffffu32;
        let mut second = 0xffffffffu32;
        let mut first_score = 0u32;
        let mut second_score = 0u32;
        for class in 0..scores.shape(2) {
            let bits = u32::reinterpret(scores[row + class * scores.stride(2)]);
            if bits >= threshold && bits <= 0x7f800000u32 {
                if first == 0xffffffffu32 {
                    first = class as u32;
                    first_score = bits;
                } else if second == 0xffffffffu32 {
                    second = class as u32;
                    second_score = bits;
                } else {
                    // Keep the true row maximum for the first top-k when more classes qualify.
                    first = 0xfffffffeu32;
                    first_score = first_score.max(second_score).max(bits);
                }
            }
        }
        out[dst] = first;
        out[dst + 1] = first_score;
        out[dst + 2] = second;
        out[dst + 3] = second_score;
    } else {
        let mut best = u32::reinterpret(scores[row]);
        let mut key = total_key(best);
        let mut label = 0u32;
        for class in 1..scores.shape(2) {
            let bits = u32::reinterpret(scores[row + class * scores.stride(2)]);
            let candidate = total_key(bits);
            if candidate >= key {
                key = candidate;
                best = bits;
                label = class as u32;
            }
        }
        out[dst] = best;
        out[dst + 1] = label;
    }
}

pub(super) fn compact(
    scores: &BurnTensor<3>,
    selection: Selection,
    threshold: f32,
) -> Option<BurnTensor<3, Int>> {
    let [batch, anchors, classes] = scores.dims();
    let end_to_end = matches!(selection, Selection::EndToEnd(_));
    let width = if end_to_end { 4 } else { 2 };
    let count = batch.checked_mul(anchors)?;
    let elements = count.checked_mul(classes)?;
    // Below this size the full matrix is cheaper to read directly.
    if elements < 65_536
        || classes <= width
        || (end_to_end && (threshold <= 0.0 || threshold.is_nan()))
        || elements > u32::MAX as usize / 4
        || scores.dtype() != DType::F32
        || scores.device().is_autodiff()
    {
        return None;
    }
    let fused = scores.clone().try_into_primitive::<Wgpu>().ok()?;
    let fusion = fused.client.clone();
    let input = fusion
        .clone()
        .resolve_tensor_float::<CubeBackend>(fused.clone())
        .ok()?;
    let bytes = count * width * 4;
    if input.meta.is_tiled()
        || input.required_address_type() != AddressType::U32
        || bytes as u64 > input.client.properties().memory.max_page_size
    {
        return None;
    }
    drop(input);
    let id = fusion.create_empty_handle();
    let output = TensorIr::uninit(id, [batch, anchors, width].into(), DType::U32);
    let args = [fused.into_ir()];
    let op = CustomOpIr::new("montgomery::compact_scores", &args, &[output]);
    let run = OperationFn(move |handles: &mut HandleContainer<_>| {
        let input = handles.get_float_tensor::<CubeBackend>(&args[0]);
        let client = input.client.clone();
        let out = CubeTensor::new_contiguous(
            client.clone(),
            input.device.clone(),
            [batch, anchors, width].into(),
            client.empty(bytes),
            DType::U32,
        );
        let dim = CubeDim::new_1d(64);
        reduce::launch(
            &client,
            cubecl::calculate_cube_count_elemwise(&client, count, dim),
            dim,
            input.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            threshold.to_bits(),
            end_to_end,
        );
        handles.register_int_tensor::<CubeBackend>(&id, out);
        Ok(())
    });
    let out = fusion
        .register(StreamId::current(), OperationIr::Custom(op), run)
        .pop()?;
    Some(BurnTensor::from_primitive::<Wgpu>(out))
}
