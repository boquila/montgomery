use burn::{
    backend::{BackendTypes, ops::FloatTensorOps},
    tensor::{DType, Tensor as BurnTensor},
};
use burn_autodiff::{
    Autodiff,
    checkpoint::{base::Checkpointer, strategy::NoCheckpointing},
    grads::Gradients,
    ops::{Backward, Ops, OpsKind},
};
use burn_fusion::custom::{
    CustomOpIr, HandleContainer, OperationFn, OperationIr, StreamId, TensorIr,
};
use burn_wgpu::{CubeBackend, CubeTensor, Wgpu};
use cubecl::prelude::*;

#[derive(CubeType)]
struct Axis {
    span: f32,
    truth: f32,
    intersection: f32,
    enclosing: f32,
    center: f32,
    low_sign: f32,
    high_sign: f32,
}

#[cube]
fn edge_sign(x: f32) -> f32 {
    f32::cast_from(x > 0.0) - f32::cast_from(x < 0.0)
}

#[cube]
fn axis(lo: f32, hi: f32, tlo: f32, thi: f32) -> Axis {
    let span = hi - lo;
    let truth = thi - tlo;
    let gap = f32::abs(hi - thi) + f32::abs(lo - tlo);
    Axis {
        span,
        truth,
        intersection: (span + truth - gap) * 0.5,
        enclosing: (span + truth + gap) * 0.5,
        center: (lo + hi) * 0.5 - (tlo + thi) * 0.5,
        low_sign: edge_sign(lo - tlo),
        high_sign: edge_sign(hi - thi),
    }
}

// Accumulate the derivatives through interval length, intersection, enclosure and center.
// Coincident edges split the intersection and enclosure derivatives equally.
#[cube]
fn edge_grad(
    axis: &Axis,
    span_grad: f32,
    inner_grad: f32,
    enclosing_grad: f32,
    center_grad: f32,
) -> (f32, f32) {
    let inner = if axis.intersection >= 0.0 {
        inner_grad * 0.5
    } else {
        0.0f32
    };
    let span = if axis.span >= 0.0 { span_grad } else { 0.0f32 };
    let extent = span + inner + enclosing_grad * 0.5;
    let gap = enclosing_grad * 0.5 - inner;
    (
        center_grad - extent + gap * axis.low_sign,
        center_grad + extent + gap * axis.high_sign,
    )
}

#[cube(launch)]
fn ciou_boxes(
    pred: &Tensor<f32>,
    truth: &Tensor<f32>,
    out: &mut Tensor<f32>,
    slope: &mut Tensor<f32>,
) {
    let p = ABSOLUTE_POS;
    if p >= out.len() {
        terminate!();
    }
    let image = p / pred.shape(1);
    let anchor = p % pred.shape(1);
    let a = image * pred.stride(0) + anchor * pred.stride(1);
    let b = image * truth.stride(0) + anchor * truth.stride(1);
    let ps = pred.stride(2);
    let ts = truth.stride(2);
    let x = axis(pred[a], pred[a + 2 * ps], truth[b], truth[b + 2 * ts]);
    let y = axis(
        pred[a + ps],
        pred[a + 3 * ps],
        truth[b + ts],
        truth[b + 3 * ts],
    );
    let w = f32::max(x.span, 0.0);
    let h = f32::max(y.span, 0.0) + 1e-7;
    let tw = f32::max(x.truth, 0.0);
    let th = f32::max(y.truth, 0.0) + 1e-7;
    let iw = f32::max(x.intersection, 0.0);
    let ih = f32::max(y.intersection, 0.0);
    let intersection = iw * ih;
    let union = w * h + tw * th - intersection + 1e-7;
    let iou = intersection / union;
    let dist = x.center * x.center + y.center * y.center;
    let diag = x.enclosing * x.enclosing + y.enclosing * y.enclosing + 1e-7;
    let angle = f32::atan2(tw, th) - f32::atan2(w, h);
    let k = comptime!((4.0 / std::f64::consts::PI.powi(2)) as f32);
    let v = angle * angle * k;
    let alpha = v / ((1.0 - iou) + v + 1e-7);
    out[p] = iou - dist / diag - alpha * v;
    // alpha is detached in the training criterion.
    let aspect = alpha * (2.0 * k) * angle / (w * w + h * h);
    let area_grad = -iou / union;
    let intersection_grad = (1.0 + iou) / union;
    let enclosure_grad = 2.0 * (dist / diag) / diag;
    let (left, right) = edge_grad(
        &x,
        area_grad * h + aspect * h,
        intersection_grad * ih,
        enclosure_grad * x.enclosing,
        -x.center / diag,
    );
    let (top, bottom) = edge_grad(
        &y,
        area_grad * w - aspect * w,
        intersection_grad * iw,
        enclosure_grad * y.enclosing,
        -y.center / diag,
    );
    slope[p * 4] = left;
    slope[p * 4 + 1] = top;
    slope[p * 4 + 2] = right;
    slope[p * 4 + 3] = bottom;
}

type Primitive = <Wgpu as BackendTypes>::FloatTensorPrimitive;

pub(super) fn matched(pred: &BurnTensor<3>, truth: &BurnTensor<3>) -> Option<BurnTensor<3>> {
    let [b, n, coords] = pred.dims();
    if b == 0
        || n == 0
        || coords != 4
        || truth.dims() != [b, n, 4]
        || truth.is_require_grad()
        || pred.dtype() != DType::F32
        || truth.dtype() != DType::F32
        || pred.device() != truth.device()
    {
        return None;
    }
    let (x, node) = pred
        .clone()
        .try_into_primitive::<Autodiff<Wgpu>>()
        .ok()?
        .into_parts();
    let t = truth.clone().inner().try_into_primitive::<Wgpu>().ok()?;
    let client = x.client.clone();
    if x.shape.num_elements() as u64
        > client
            .device()
            .client()
            .properties()
            .memory
            .max_page_size
            .min(u32::MAX as u64)
            / 4
    {
        return None;
    }
    let outputs = [
        TensorIr::uninit(client.create_empty_handle(), [b, n, 1].into(), DType::F32),
        TensorIr::uninit(client.create_empty_handle(), x.shape.clone(), DType::F32),
    ];
    let inputs = [x, t].map(|t| t.into_ir());
    let op = CustomOpIr::new("montgomery::matched_ciou", &inputs, &outputs);
    let run = OperationFn(move |handles: &mut HandleContainer<_>| {
        let [x, t] = inputs
            .each_ref()
            .map(|ir| burn_cubecl::kernel::untile(handles.get_float_tensor::<CubeBackend>(ir)));
        let [out, slope] = outputs.each_ref().map(|ir| {
            CubeTensor::new_contiguous(
                x.client.clone(),
                x.device.clone(),
                ir.shape.clone(),
                x.client.empty(ir.shape.num_elements() * 4),
                DType::F32,
            )
        });
        let client = x.client.clone();
        let dim = CubeDim::new_1d(128);
        ciou_boxes::launch(
            &client,
            cubecl::calculate_cube_count_elemwise(&client, b * n, dim),
            dim,
            x.into_tensor_arg(),
            t.into_tensor_arg(),
            out.clone().into_tensor_arg(),
            slope.clone().into_tensor_arg(),
        );
        handles.register_float_tensor::<CubeBackend>(&outputs[0].id, out);
        handles.register_float_tensor::<CubeBackend>(&outputs[1].id, slope);
        Ok(())
    });
    let [value, slope]: [_; 2] = client
        .register(StreamId::current(), OperationIr::Custom(op), run)
        .try_into()
        .ok()?;
    let op = MatchedCiou
        .prepare::<NoCheckpointing>([node])
        .compute_bound()
        .stateful();
    let value = match op {
        OpsKind::Tracked(op) => op.finish(slope, value),
        OpsKind::UnTracked(op) => op.finish(value),
    };
    Some(BurnTensor::from_primitive::<Autodiff<Wgpu>>(value))
}

#[derive(Debug)]
struct MatchedCiou;
impl Backward<Wgpu, 1> for MatchedCiou {
    type State = Primitive;
    fn backward(self, ops: Ops<Primitive, 1>, grads: &mut Gradients, _: &mut Checkpointer) {
        if let [Some(parent)] = ops.parents {
            let upstream = grads.consume::<Wgpu>(&ops.node);
            grads.register::<Wgpu>(parent.id, Wgpu::float_mul(ops.state, upstream));
        }
    }
}
