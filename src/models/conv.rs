//! Shared Ultralytics convolution and inference-time batch-normalization folding.
use burn::{
    module::Module,
    nn::{
        BatchNorm, BatchNormConfig, PaddingConfig2d,
        conv::{Conv2d, Conv2dConfig, ConvTranspose2d},
    },
    tensor::{Device, Tensor},
};
#[cfg(all(feature = "pretrained", feature = "gpu"))]
mod dense_activation;
#[cfg(all(feature = "pretrained", feature = "gpu"))]
mod dense_conv;
mod flex;
#[cfg(all(feature = "pretrained", feature = "gpu"))]
mod fold;
#[cfg(feature = "training")]
pub(super) mod training;

// Flex exposes the underlying storage, so a uniquely owned convolution output needs
// one elementwise pass. Shared views retain Flex's copy-on-write semantics.
fn flex_activation(
    input: Tensor<4>,
    apply: impl Fn(&mut [f32]) + Sync + Send,
    fallback: impl FnOnce(Tensor<4>) -> Tensor<4>,
) -> Tensor<4> {
    use burn_flex::Flex;
    use rayon::prelude::*;
    if input.dtype() != burn::tensor::DType::F32 {
        return fallback(input);
    }
    let Ok(mut x) = input.clone().try_into_primitive::<Flex>() else {
        return fallback(input);
    };
    let Some((start, end)) = x.layout().contiguous_offsets() else {
        drop(x);
        return fallback(input);
    };
    drop(input);
    let values = &mut x.storage_mut::<f32>()[start..end];
    if values.len() < 32_768 {
        apply(values);
    } else {
        values.par_chunks_mut(16_384).for_each(apply);
    }
    Tensor::from_primitive::<Flex>(x)
}

// Reduce -x to n*ln(2) + r with |r| <= ln(2)/2. The split logarithm
// keeps the subtraction accurate and the fixed-size loop can vectorize.
fn apply_prepared_silu(values: &mut [f32]) {
    const SHIFT: f32 = 12_582_912.;
    let scalar = |x: &mut f32| *x /= 1. + (-*x).exp();
    let (blocks, tail) = values.as_chunks_mut::<16>();
    for block in blocks {
        if !block.iter().fold(true, |valid, x| valid & (x.abs() <= 80.)) {
            block.iter_mut().for_each(scalar);
            continue;
        }
        for x in block {
            let biased = SHIFT - *x * std::f32::consts::LOG2_E;
            let n = biased - SHIFT;
            let r = (-*x - n * 0.6933594) + n * 0.00021219444;
            let scale = f32::from_bits((biased.to_bits().wrapping_add(127)) << 23);
            let mut p = 1. / 5040.;
            p = 1. / 720. + r * p;
            p = 1. / 120. + r * p;
            p = 1. / 24. + r * p;
            p = 1. / 6. + r * p;
            p = 0.5 + r * p;
            *x /= 1. + scale * (1. + (r + r * r * p));
        }
    }
    tail.iter_mut().for_each(scalar);
}

fn prepared_silu(input: Tensor<4>) -> Tensor<4> {
    flex_activation(input, apply_prepared_silu, |x| {
        x.clone() / ((-x).exp() + 1.)
    })
}

pub(super) fn silu(input: Tensor<4>) -> Tensor<4> {
    #[cfg(feature = "training")]
    if input.device().is_autodiff()
        && input.dtype() == burn::tensor::DType::F32
        && let Some(output) = training::silu(&input)
    {
        return output;
    }
    flex_activation(
        input,
        |values| {
            for x in values {
                let sigmoid = if *x >= 0. {
                    1. / (1. + (-*x).exp())
                } else {
                    let e = x.exp();
                    e / (1. + e)
                };
                *x *= sigmoid;
            }
        },
        burn::tensor::activation::silu,
    )
}

pub(super) fn batch_norm_silu(bn: &BatchNorm, input: Tensor<4>) -> Tensor<4> {
    #[cfg(feature = "training")]
    if let Some(output) = training::batch_norm_silu(bn, &input) {
        return output;
    }
    silu(bn.forward(input))
}

/// Apply an unpadded, stride-one 1x1 prediction layer to every spatial position.
pub(super) fn pointwise_predictions(conv: &Conv2d, input: Tensor<4>) -> Tensor<3> {
    #[cfg(all(feature = "pretrained", feature = "gpu"))]
    if !input.device().is_autodiff()
        && let Some(bias) = &conv.bias
        && dense_conv::supported(&input)
        && let Some(y) =
            dense_conv::prepared_conv(&input, conv.weight.val(), bias.val(), 1, false, None)
    {
        return y.flatten(2, 3);
    }
    #[cfg(feature = "training")]
    if input.device().is_autodiff() && input.dtype() == burn::tensor::DType::F32 {
        let weight = conv.weight.val();
        let [outputs, inputs, kh, kw] = weight.dims();
        debug_assert_eq!([kh, kw], [1, 1]);
        let [batch, _, height, width] = input.dims();
        let pixels = height * width;
        // A one-channel head is a dot product at each pixel. Using a reduction
        // also avoids degenerate batched GEMMs for the input gradient.
        if outputs == 1 {
            let projection = (input * weight.reshape([1, inputs, 1, 1]))
                .sum_dim(1)
                .reshape([batch, 1, pixels]);
            return match &conv.bias {
                Some(bias) => projection + bias.val().reshape([1, 1, 1]),
                None => projection,
            };
        }
        // Split the spatial axis so autodiff can sum filter gradients over
        // images and tiles instead of serializing a large spatial reduction.
        let blocks = if pixels >= 4096
            && pixels.is_multiple_of(256)
            && batch * (pixels / 256) <= (128 << 20) / size_of::<f32>() / inputs / outputs
        {
            pixels / 256
        } else {
            1
        };
        let output = weight
            .reshape([1, 1, outputs, inputs])
            .matmul(
                input
                    .reshape([batch, inputs, blocks, pixels / blocks])
                    .swap_dims(1, 2),
            )
            .swap_dims(1, 2)
            .reshape([batch, outputs, pixels]);
        return match &conv.bias {
            Some(bias) => output + bias.val().reshape([1, outputs, 1]),
            None => output,
        };
    }
    conv.forward(input).flatten(2, 3)
}

/// The prototype heads use a 2x2 transposed convolution with stride two.
/// Each input pixel therefore writes four independent output pixels.
pub(super) fn upsample_prototypes(conv: &ConvTranspose2d, input: Tensor<4>) -> Tensor<4> {
    #[cfg(feature = "training")]
    if input.device().is_autodiff() && input.dtype() == burn::tensor::DType::F32 {
        let [batch, channels, height, width] = input.dims();
        let weight = conv.weight.val();
        let outputs = weight.dims()[1];
        debug_assert_eq!(weight.dims(), [channels, outputs, 2, 2]);
        debug_assert_eq!(conv.stride, [2, 2]);
        // Bound the partial filter gradients to 128 MiB. A single product over
        // all pixels leaves too little parallel work for its backward pass.
        let rows = batch * height * width;
        let max_blocks = (128 << 20) / (4 * channels * outputs * size_of::<f32>());
        let blocks = if rows.is_multiple_of(256) && rows / 256 <= max_blocks {
            rows / 256
        } else if batch <= max_blocks {
            batch
        } else {
            return conv.forward(input);
        };
        let pixels = input
            .permute([0, 2, 3, 1])
            .reshape([blocks, rows / blocks, channels]);
        let filters = weight
            .permute([0, 2, 3, 1])
            .reshape([1, channels, 4 * outputs]);
        let mut y = pixels
            .matmul(filters)
            .reshape([batch, height, width, 2, 2, outputs])
            .swap_dims(2, 3)
            .reshape([batch, 2 * height, 2 * width, outputs]);
        if let Some(bias) = &conv.bias {
            y = y + bias.val().reshape([1, 1, 1, outputs]);
        }
        return y.permute([0, 3, 1, 2]);
    }
    conv.forward(input)
}

pub(super) fn spatial_conv(conv: &Conv2d, input: Tensor<4>) -> Tensor<4> {
    #[cfg(feature = "training")]
    if input.device().is_autodiff()
        && let Some(output) = training::forward(conv, &input)
    {
        return output;
    }
    conv.forward(input)
}

/// Ultralytics `Conv` module: convolution, batch normalization, and optional SiLU activation.
///
/// Field names deliberately match the official checkpoint (`conv`, `bn`) so imported keys map
/// onto the native graph without renaming.
#[derive(Module, Debug)]
pub struct Conv {
    conv: Conv2d,
    bn: BatchNorm,
    act: bool,
    #[module(skip)]
    folded: bool,
    #[cfg(all(feature = "pretrained", feature = "gpu"))]
    #[module(skip)]
    use_prepared_conv: bool,
    #[cfg(all(feature = "pretrained", feature = "gpu"))]
    #[module(skip)]
    winograd_weight: Option<Tensor<3>>,
}

impl Conv {
    pub fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        #[cfg(all(feature = "pretrained", feature = "gpu"))]
        if self.use_prepared_conv
            && let Some(bias) = &self.conv.bias
            && let Some(output) = dense_conv::prepared_conv(
                &input,
                self.conv.weight.val(),
                bias.val(),
                self.conv.stride[0],
                self.act,
                self.winograd_weight.clone(),
            )
        {
            return output;
        }
        let x = if self.folded
            && let Some(y) = flex::convolution(&self.conv, &input)
        {
            y
        } else {
            spatial_conv(&self.conv, input)
        };
        if self.folded {
            // The prepared FP32 inference graph can express SiLU directly, avoiding
            // the extra log and exp used by Burn's general sigmoid implementation.
            if !self.act {
                return x;
            }
            #[cfg(all(feature = "pretrained", feature = "gpu"))]
            return dense_activation::silu(x);
            #[cfg(not(all(feature = "pretrained", feature = "gpu")))]
            return prepared_silu(x);
        }
        #[cfg(feature = "training")]
        if !self.bn.training.is_enabled() && x.device().is_autodiff() {
            if let Some(y) = training::activation::frozen::forward(&self.bn, &x, self.act) {
                return y;
            }
            super::inversion::observe(&self.bn, &x);
        }
        if self.act {
            batch_norm_silu(&self.bn, x)
        } else {
            self.bn.forward(x)
        }
    }

    #[cfg(feature = "pretrained")]
    pub(crate) fn prepare_dense_conv(&mut self, wide_head: bool) {
        self.prepare_conv(wide_head, inference::KernelPolicy::Standard);
    }

    /// Use the selected task kernels only when the convolution geometry matches.
    #[cfg(feature = "pretrained")]
    fn prepare_conv(&mut self, wide_head: bool, policy: inference::KernelPolicy) {
        self.fold_batch_norm();
        #[cfg(not(feature = "gpu"))]
        let _ = (wide_head, policy);
        #[cfg(feature = "gpu")]
        if self.folded && !self.use_prepared_conv && self.conv.dilation == [1, 1] {
            let weight = self.conv.weight.val();
            let [outputs, channels, h, w] = weight.dims();
            let spatial = policy != inference::KernelPolicy::Standard;
            let pointwise = self.conv.groups == 1
                && self.conv.stride == [1, 1]
                && [h, w] == [1, 1]
                && matches!(self.conv.padding, PaddingConfig2d::Explicit(0, 0, 0, 0))
                && dense_conv::pointwise_widths(channels, outputs);
            let padded = [h, w] == [3, 3]
                && matches!(self.conv.padding, PaddingConfig2d::Explicit(1, 1, 1, 1))
                && matches!(self.conv.stride, [1, 1] | [2, 2]);
            let padded_seven = [h, w] == [7, 7]
                && matches!(self.conv.padding, PaddingConfig2d::Explicit(3, 3, 3, 3))
                && self.conv.stride == [1, 1];
            let depthwise = spatial
                && (padded || padded_seven)
                && self.conv.groups > 1
                && self.conv.groups == outputs
                && channels == 1;
            // The native tile search is expensive for narrow 3x3 layers, including
            // the eight-channel bottlenecks and the box regression towers.
            let unit = padded
                && self.conv.groups == 1
                && (channels == 3
                    || match self.conv.stride {
                        [1, 1] => wide_head || (spatial && channels >= 8 && outputs >= 8),
                        [2, 2] => channels >= 16,
                        _ => false,
                    });
            if (pointwise || depthwise || unit) && dense_conv::supported(&weight) {
                if pointwise {
                    self.conv.weight =
                        burn::module::Param::from_tensor(dense_conv::pointwise_weight(weight));
                } else if unit {
                    // Materialize the channels-last kernel once; preserve Conv2d's logical OIHW axes.
                    let packed = weight
                        .permute([0, 2, 3, 1])
                        .reshape([outputs, h * w * channels])
                        .reshape([outputs, h, w, channels])
                        .permute([0, 3, 1, 2]);
                    // Bound every transformed filter to 4 MiB, including callers
                    // that request wide kernels directly. Larger Winograd products
                    // triggered Vulkan device loss in mixed-shape inference.
                    if wide_head
                        && channels != 3
                        && self.act
                        && self.conv.stride == [1, 1]
                        && channels
                            .checked_mul(outputs)
                            .is_some_and(|n| n <= 256 * 256)
                    {
                        self.winograd_weight = Some(dense_conv::winograd_weight(&packed));
                    }
                    self.conv.weight = burn::module::Param::from_tensor(packed);
                }
                self.use_prepared_conv = true;
            }
        }
    }

    #[cfg(feature = "pretrained")]
    fn fold_batch_norm(&mut self) {
        use burn::{module::Param, tensor::DType};

        if self.folded {
            return;
        }
        let weight = self.conv.weight.val();
        let stats = [
            self.bn.gamma.val(),
            self.bn.beta.val(),
            self.bn.running_mean.value(),
            self.bn.running_var.value(),
        ];
        if weight.dtype() != DType::F32
            || stats.iter().any(|value| value.dtype() != DType::F32)
            || self
                .conv
                .bias
                .as_ref()
                .is_some_and(|bias| bias.val().dtype() != DType::F32)
        {
            return;
        }
        #[cfg(all(feature = "pretrained", feature = "gpu"))]
        if self.conv.bias.is_none()
            && let Some((weight, bias)) = fold::prepare(&weight, &stats, self.bn.epsilon as f32)
        {
            self.conv.weight = Param::from_tensor(weight);
            self.conv.bias = Some(Param::from_tensor(bias));
            self.folded = true;
            return;
        }
        let [gamma, beta, mean, var] = stats;
        let scale = gamma / (var + self.bn.epsilon).sqrt();
        let bias = if let Some(bias) = &self.conv.bias {
            beta + (bias.val() - mean) * scale.clone()
        } else {
            beta - mean * scale.clone()
        };
        let [channels] = scale.dims();
        let weight = weight * scale.reshape([channels, 1, 1, 1]);
        self.conv.weight = Param::from_tensor(weight.detach());
        self.conv.bias = Some(Param::from_tensor(bias.detach()));
        self.folded = true;
    }

    /// Merge the parallel 7×7 and 3×3 depthwise filters in YOLOv10's RepVGGDW block.
    #[cfg(feature = "pretrained")]
    pub(crate) fn fuse_repvgg_depthwise(&mut self, small: &mut Self) -> bool {
        use burn::{module::Param, tensor::ops::PadMode};

        self.fold_batch_norm();
        small.fold_batch_norm();
        if !self.folded || !small.folded {
            return false;
        }
        let weight = self.conv.weight.val()
            + small
                .conv
                .weight
                .val()
                .pad((2, 2, 2, 2), PadMode::Constant(0.0));
        let bias = self.conv.bias.as_ref().expect("folded bias").val()
            + small.conv.bias.as_ref().expect("folded bias").val();
        self.conv.weight = Param::from_tensor(weight.detach());
        self.conv.bias = Some(Param::from_tensor(bias.detach()));
        self.act = true;
        true
    }
}

/// Batch-normalization flavor of a `Conv` module.
///
/// Ultralytics' `initialize_weights` overrides PyTorch's BatchNorm defaults (eps 1e-3, momentum
/// 0.03) and the detect/seg/pose/obb checkpoints were trained that way, but the official
/// YOLO26-cls checkpoints carry plain PyTorch BatchNorm defaults (eps 1e-5, momentum 0.1) — the
/// epsilon is part of the checkpoint's inference graph, so the flavor is a checkpoint attribute,
/// not a global constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BnFlavor {
    /// Ultralytics convention: eps 1e-3, momentum 0.03.
    #[default]
    Ultralytics,
    /// PyTorch `nn.BatchNorm2d` defaults: eps 1e-5, momentum 0.1.
    Pytorch,
    /// TorchVision EfficientNetV2 uses epsilon 1e-3 and momentum 0.1.
    EfficientNet,
}

impl BnFlavor {
    fn eps(self) -> f64 {
        match self {
            Self::Ultralytics | Self::EfficientNet => 1e-3,
            Self::Pytorch => 1e-5,
        }
    }

    fn momentum(self) -> f64 {
        match self {
            Self::Ultralytics => 0.03,
            Self::Pytorch | Self::EfficientNet => 0.1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ConvConfig {
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    stride: usize,
    groups: usize,
    act: bool,
    bn: BnFlavor,
    padding: PaddingConfig2d,
    bias: bool,
}

impl ConvConfig {
    pub fn new(in_channels: usize, out_channels: usize, kernel_size: usize, stride: usize) -> Self {
        let pad = (kernel_size - 1) / 2;
        Self {
            in_channels,
            out_channels,
            kernel_size,
            stride,
            groups: 1,
            act: true,
            bn: BnFlavor::default(),
            padding: PaddingConfig2d::Explicit(pad, pad, pad, pad),
            bias: false,
        }
    }

    pub(super) fn with_padding(mut self, padding: PaddingConfig2d) -> Self {
        self.padding = padding;
        self
    }

    pub fn depthwise(self) -> Self {
        let groups = self.out_channels;
        self.with_groups(groups)
    }

    pub(super) fn with_groups(mut self, groups: usize) -> Self {
        self.groups = groups;
        self
    }

    /// Preserve the positional-convolution bias stored in YOLO12 attention checkpoints.
    pub fn with_bias(mut self, bias: bool) -> Self {
        self.bias = bias;
        self
    }

    pub fn without_act(mut self) -> Self {
        self.act = false;
        self
    }

    pub fn with_bn_flavor(mut self, bn: BnFlavor) -> Self {
        self.bn = bn;
        self
    }

    pub fn init(&self, device: &Device) -> Conv {
        let conv = Conv2dConfig::new(
            [self.in_channels, self.out_channels],
            [self.kernel_size, self.kernel_size],
        )
        .with_stride([self.stride, self.stride])
        .with_padding(self.padding.clone())
        .with_groups(self.groups)
        .with_bias(self.bias)
        .init(device);
        let bn = BatchNormConfig::new(self.out_channels)
            .with_epsilon(self.bn.eps())
            .with_momentum(self.bn.momentum())
            .init(device);
        Conv {
            conv,
            bn,
            act: self.act,
            folded: false,
            #[cfg(all(feature = "pretrained", feature = "gpu"))]
            use_prepared_conv: false,
            #[cfg(all(feature = "pretrained", feature = "gpu"))]
            winograd_weight: None,
        }
    }
}

#[cfg(feature = "pretrained")]
pub(crate) mod inference {
    use super::Conv;
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub(crate) enum KernelPolicy {
        Standard,
        Spatial,
        SpatialWithWinograd,
    }

    impl From<crate::ModelId> for KernelPolicy {
        fn from(model: crate::ModelId) -> Self {
            match model.task() {
                crate::ModelTask::Detection | crate::ModelTask::Segmentation => {
                    Self::SpatialWithWinograd
                }
                _ => Self::Spatial,
            }
        }
    }

    pub(crate) trait PrepareForInference {
        fn prepare_for_inference(&mut self, policy: KernelPolicy);
    }

    impl PrepareForInference for Conv {
        fn prepare_for_inference(&mut self, policy: KernelPolicy) {
            #[cfg(feature = "gpu")]
            let wide = policy == KernelPolicy::SpatialWithWinograd && self.act && {
                let [outputs, inputs, _, _] = self.conv.weight.val().dims();
                inputs >= 32 && outputs >= 32
            };
            #[cfg(not(feature = "gpu"))]
            let wide = false;
            self.prepare_conv(wide, policy);
        }
    }

    impl<T: PrepareForInference> PrepareForInference for Option<T> {
        fn prepare_for_inference(&mut self, policy: KernelPolicy) {
            if let Some(block) = self {
                block.prepare_for_inference(policy);
            }
        }
    }

    impl<T: PrepareForInference> PrepareForInference for Vec<T> {
        fn prepare_for_inference(&mut self, policy: KernelPolicy) {
            for block in self {
                block.prepare_for_inference(policy);
            }
        }
    }

    impl<A: PrepareForInference, B: PrepareForInference> PrepareForInference for (A, B) {
        fn prepare_for_inference(&mut self, policy: KernelPolicy) {
            self.0.prepare_for_inference(policy);
            self.1.prepare_for_inference(policy);
        }
    }

    impl<A, B, C, D, E> PrepareForInference for (A, B, C, D, E)
    where
        A: PrepareForInference,
        B: PrepareForInference,
        C: PrepareForInference,
        D: PrepareForInference,
        E: PrepareForInference,
    {
        fn prepare_for_inference(&mut self, policy: KernelPolicy) {
            self.0.prepare_for_inference(policy);
            self.1.prepare_for_inference(policy);
            self.2.prepare_for_inference(policy);
            self.3.prepare_for_inference(policy);
            self.4.prepare_for_inference(policy);
        }
    }
}

#[cfg(all(test, feature = "pretrained"))]
mod tests {
    use super::*;

    #[test]
    fn prepared_silu_matches_scalar_across_range_reductions_and_outliers() {
        let mut values: Vec<_> = (-81920..81920).map(|i| i as f32 / 1024.).collect();
        values.extend([
            f32::MIN_POSITIVE,
            -0.,
            0.,
            1e-8,
            -1e-8,
            -0.5,
            0.5,
            1.,
            2.,
            4.,
            8.,
            16.,
            32.,
            64.,
            -80.,
            80.,
        ]);
        values.extend([90., -100., f32::INFINITY, f32::NEG_INFINITY, f32::NAN]);
        values.extend([1.; 14]);
        let original = values.clone();
        apply_prepared_silu(&mut values);
        for (x, actual) in original.into_iter().zip(values) {
            let expected = x / (1. + (-x).exp());
            if !expected.is_normal() {
                assert!(
                    expected.to_bits() == actual.to_bits()
                        || (expected.is_nan() && actual.is_nan())
                );
            } else {
                assert!(
                    (actual - expected).abs() <= 4. * f32::EPSILON * expected.abs(),
                    "{x}: {actual} vs {expected}"
                );
            }
        }
    }

    #[cfg(feature = "training")]
    #[test]
    fn tiled_predictions_match_convolution_and_its_gradients() {
        for outputs in [1, 2, 4] {
            check_tiled_predictions(Device::flex(), 32, 128, outputs);
        }
    }

    #[cfg(feature = "training")]
    #[test]
    #[ignore = "requires a WGPU device"]
    fn wgpu_tiled_predictions_match_convolution_and_its_gradients() {
        for outputs in [1, 2, 4] {
            check_tiled_predictions(crate::default_wgpu_device().0, 160, 160, outputs);
        }
    }

    #[cfg(feature = "training")]
    fn check_tiled_predictions(device: Device, h: usize, w: usize, outputs: usize) {
        use burn::{module::Param, tensor::TensorData};
        let evaluate = |device: Device, tiled: bool| {
            let device = device.autodiff();
            // Binary fractions keep the products and sums exact across reduction orders.
            let data = |shape: [usize; 4]| {
                let samples = (0..shape.iter().product())
                    .map(|i: usize| (i % 17) as f32 / 16. - 0.5)
                    .collect();
                Tensor::<4>::from_data(TensorData::new(samples, shape), &device)
            };
            let mut conv = Conv2dConfig::new([16, outputs], [1, 1]).init(&device);
            conv.weight = Param::from_tensor(data([outputs, 16, 1, 1]));
            conv.bias = Some(Param::from_tensor(Tensor::zeros([outputs], &device)));
            let x = data([2, 16, h, w]).require_grad();
            let dy = data([2, outputs, h, w]).flatten(2, 3);
            let y = if tiled {
                pointwise_predictions(&conv, x.clone())
            } else {
                conv.forward(x.clone()).flatten(2, 3)
            };
            let output = y.to_data();
            let grads = (y * dy).sum().backward();
            [
                output,
                x.grad(&grads).unwrap().into_data(),
                conv.weight.val().grad(&grads).unwrap().into_data(),
                conv.bias.unwrap().val().grad(&grads).unwrap().into_data(),
            ]
        };
        // Keep the reference independent of WGPU's native convolution backward kernels.
        let reference = evaluate(Device::flex(), false);
        let result = evaluate(device, true);
        for ((actual, expected), name) in result.into_iter().zip(reference).zip([
            "output",
            "input gradient",
            "weight gradient",
            "bias gradient",
        ]) {
            // A single multiplication can produce -0 where a convolution
            // accumulates into +0. Compare values exactly, including all nonzeros.
            assert_eq!(actual.shape(), expected.shape());
            for (index, (a, b)) in actual
                .as_slice::<f32>()
                .unwrap()
                .iter()
                .zip(expected.as_slice::<f32>().unwrap())
                .enumerate()
            {
                assert_eq!(a, b, "{outputs} outputs, {name} element {index}");
            }
        }
    }

    #[cfg(feature = "training")]
    #[test]
    fn prototype_projection_matches_transposed_convolution_and_its_gradients() {
        use burn::{
            nn::conv::ConvTranspose2dConfig,
            tensor::{TensorData, Tolerance},
        };

        let device = Device::flex().autodiff();
        let conv = ConvTranspose2dConfig::new([2, 3], [2, 2])
            .with_stride([2, 2])
            .init(&device);
        let samples = |shape: [usize; 4]| {
            let values = (0..shape.iter().product())
                .map(|i: usize| (i % 23) as f32 / 16. - 0.5)
                .collect();
            Tensor::<4>::from_data(TensorData::new(values, shape), &device)
        };
        for [h, w] in [[3, 5], [16, 24]] {
            let x = samples([2, 2, h, w]).require_grad();
            let dy = samples([2, 3, 2 * h, 2 * w]);
            let expected = conv.forward(x.clone());
            let actual = upsample_prototypes(&conv, x.clone());
            let reference = (expected.clone() * dy.clone()).sum().backward();
            let grads = (actual.clone() * dy).sum().backward();
            let weight = conv.weight.val();
            let bias = conv.bias.as_ref().unwrap().val();
            for (a, b) in [
                (actual.inner().into_data(), expected.inner().into_data()),
                (
                    x.grad(&grads).unwrap().into_data(),
                    x.grad(&reference).unwrap().into_data(),
                ),
                (
                    weight.grad(&grads).unwrap().into_data(),
                    weight.grad(&reference).unwrap().into_data(),
                ),
                (
                    bias.grad(&grads).unwrap().into_data(),
                    bias.grad(&reference).unwrap().into_data(),
                ),
            ] {
                a.assert_approx_eq::<f32>(&b, Tolerance::rel_abs(1e-4, 1e-4));
            }
        }
    }

    #[cfg(feature = "training")]
    #[test]
    fn pointwise_predictions_accumulate_filter_and_bias_gradients_across_images() {
        use burn::{module::Param, tensor::TensorData};

        let device = Device::flex().autodiff();
        let mut conv = Conv2dConfig::new([2, 2], [1, 1]).init(&device);
        conv.weight = Param::from_data(
            TensorData::new(vec![2_f32, -1., 0.5, 3.], [2, 2, 1, 1]),
            &device,
        );
        conv.bias = Some(Param::from_data([1_f32, -2.], &device));
        let x = Tensor::from_data(
            TensorData::new(vec![1_f32, 2., 3., 4., 5., 6., 7., 8.], [2, 2, 1, 2]),
            &device,
        )
        .require_grad();
        let dy = Tensor::from_data(
            TensorData::new(vec![1_f32, 2., -1., 1., 2., 1., 0., -2.], [2, 2, 2]),
            &device,
        );
        let prediction = pointwise_predictions(&conv, x.clone());
        assert_eq!(prediction.dims(), [2, 2, 2]);
        let grads = (prediction.clone() * dy).sum().backward();
        for (tensor, expected) in [
            (
                prediction.inner().into_data(),
                &[0., 1., 7.5, 11., 4., 5., 21.5, 25.][..],
            ),
            (
                x.grad(&grads).unwrap().into_data(),
                &[1.5, 4.5, -4., 1., 4., 1., -2., -7.],
            ),
            (
                conv.weight.val().grad(&grads).unwrap().into_data(),
                &[21., 33., -11., -15.],
            ),
            (
                conv.bias.unwrap().val().grad(&grads).unwrap().into_data(),
                &[6., -2.],
            ),
        ] {
            assert_eq!(tensor.as_slice::<f32>().unwrap(), expected);
        }
    }

    #[test]
    fn native_burnpack_preserves_unfolded_output_for_extreme_batch_norm() {
        use burn::module::{Param, RunningState};
        use burn_store::{BurnpackStore, HalfPrecisionAdapter, ModuleSnapshot};

        let device = Device::flex();
        let config = ConvConfig::new(1, 1, 1, 1).without_act();
        let black = Tensor::zeros([1, 1, 1, 1], &device);
        for (gamma, beta, mean, variance, should_fold) in [
            (1.0_f32, 0.0_f32, 0.0_f32, 1.0_f32, true),
            (0.0, 0.0, 0.0, 1.0, true),
            (1e35, 0.0, 0.0, 1.0, false),
            (1e-35, 0.0, 0.0, 1.0, false),
            (1e-35, 0.0, 0.0, f32::MAX, false),
            (1.0, 0.0, 0.0, f32::MAX, false),
            (1.0, f32::MAX, 0.0, 1.0, false),
            (1.0, 0.0, f32::MAX, 1.0, false),
            (1.0, 0.0, 0.0, -0.0005, false),
        ] {
            let mut layer = config.init(&device);
            layer.conv.weight = Param::from_tensor(Tensor::full([1, 1, 1, 1], 65_504.0, &device));
            layer.bn.gamma = Param::from_data([gamma], &device);
            layer.bn.beta = Param::from_data([beta], &device);
            layer.bn.running_mean = RunningState::new(Tensor::from_floats([mean], &device));
            layer.bn.running_var = RunningState::new(Tensor::from_floats([variance], &device));
            let expected = layer.forward(black.clone()).into_data();
            let mut packed =
                BurnpackStore::from_bytes(None).with_to_adapter(HalfPrecisionAdapter::new());
            layer.save_into(&mut packed).unwrap();
            let unpacked = BurnpackStore::from_bytes(Some(packed.get_bytes().unwrap()));
            let loaded =
                crate::inference_burnpack::load(config.init(&device), unpacked, &device, |layer| {
                    layer.prepare_dense_conv(false);
                })
                .unwrap();

            assert_eq!(loaded.folded, should_fold);
            assert_eq!(loaded.forward(black.clone()).into_data(), expected);
        }
    }

    #[test]
    #[cfg(feature = "gpu")]
    #[ignore = "requires a WGPU device"]
    fn wgpu_wide_projection_after_changing_canvas_sizes() {
        use burn::{
            module::Param,
            tensor::{TensorData, Tolerance},
        };
        let device = crate::default_wgpu_device().0;
        // The large P5 convolution in YOLOv3-Tiny. Each output copies one
        // channel, so we can check the entire result without a second GEMM.
        let mut layer = ConvConfig::new(256, 512, 3, 1).init(&device);
        let mut weights = vec![0.0f32; 512 * 256 * 9];
        for out in 0..512 {
            weights[(out * 256 + out % 256) * 9 + 4] = 1.;
        }
        layer.conv.weight = Param::from_tensor(Tensor::from_data(
            TensorData::new(weights, [512, 256, 3, 3]),
            &device,
        ));
        layer.bn.gamma = Param::from_tensor(Tensor::ones([512], &device));
        layer.bn.beta = Param::from_tensor(Tensor::zeros([512], &device));
        let scale = (1.0 + layer.bn.epsilon as f32).sqrt().recip();
        layer.prepare_dense_conv(true);
        for [h, w] in [[15, 20], [14, 20], [20, 16], [15, 20], [20, 16]] {
            let values = (0..256 * h * w)
                .map(|i| (i % 37) as f32 / 16. - 1.)
                .collect::<Vec<_>>();
            let x = Tensor::from_data(TensorData::new(values.clone(), [1, 256, h, w]), &device);
            let expected = values
                .iter()
                .chain(&values)
                .map(|v| {
                    let z = v * scale;
                    z / (1. + (-z).exp())
                })
                .collect();
            layer.forward(x).into_data().assert_approx_eq::<f32>(
                &TensorData::new(expected, [1, 512, h, w]),
                Tolerance::rel_abs(1e-4, 1e-5),
            );
        }
    }

    #[test]
    fn folded_batch_norm_preserves_grouped_convolution_and_activation() {
        use burn::module::{Param, RunningState};
        use burn::tensor::TensorData;

        let device = Device::flex();
        let samples = |n: usize| (0..n).map(|i| (i % 7) as f32 * 0.125 - 0.25).collect();
        let input = Tensor::from_data(TensorData::new(samples(60), [2, 2, 3, 5]), &device);
        for config in [
            ConvConfig::new(2, 2, 3, 1),
            ConvConfig::new(2, 2, 3, 1).depthwise().without_act(),
            ConvConfig::new(2, 2, 3, 1).with_bias(true),
        ] {
            let mut layer = config.init(&device);
            if layer.conv.bias.is_some() {
                layer.conv.bias = Some(Param::from_data([0.75_f32, -0.5], &device));
            }
            let weight_shape = layer.conv.weight.val().dims();
            layer.conv.weight = Param::from_tensor(Tensor::from_data(
                TensorData::new(samples(weight_shape.iter().product()), weight_shape),
                &device,
            ));
            layer.bn.gamma = Param::from_data([1.5_f32, -0.75], &device);
            layer.bn.beta = Param::from_data([-0.25_f32, 0.5], &device);
            layer.bn.running_mean = RunningState::new(Tensor::from_floats([0.75, -0.5], &device));
            layer.bn.running_var = RunningState::new(Tensor::from_floats([2.0, 0.125], &device));
            let expected = layer.forward(input.clone()).into_data();
            layer.prepare_dense_conv(true);
            layer.prepare_dense_conv(true);
            let actual = layer.forward(input.clone()).into_data();
            for (a, e) in actual
                .as_slice::<f32>()
                .unwrap()
                .iter()
                .zip(expected.as_slice::<f32>().unwrap())
            {
                assert!((a - e).abs() < 2e-6, "folded={a} reference={e}");
            }
        }
    }
}
