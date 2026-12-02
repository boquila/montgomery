use burn::{
    module::Module,
    nn::{
        BatchNorm, BatchNormConfig, PaddingConfig2d,
        conv::{Conv2d, Conv2dConfig},
        pool::{MaxPool2d, MaxPool2dConfig},
    },
    tensor::{
        Device, Tensor,
        activation::{silu, softmax},
        module::interpolate,
        ops::{InterpolateMode, InterpolateOptions},
    },
};

/// Ultralytics `Conv` module: convolution, batch normalization, and optional SiLU activation.
///
/// Field names deliberately match the official checkpoint (`conv`, `bn`) so imported keys map
/// onto the native graph without renaming.
#[derive(Module, Debug)]
pub struct Conv {
    conv: Conv2d,
    bn: BatchNorm,
    act: bool,
    #[cfg(feature = "gpu")]
    #[module(skip)]
    depth_patch_matmul: bool,
}

#[cfg(feature = "gpu")]
const DEPTH_PATCH_ELEMENTS: usize = 8 * 1024 * 1024;

impl Conv {
    pub fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        let x = self.conv.forward(input);
        // Checkpoint convolutions are bias-free. A bias is installed only when the
        // predictor folds this layer's inference batch normalization into its weights.
        let x = if self.conv.bias.is_some() {
            x
        } else {
            self.bn.forward(x)
        };
        if self.act { silu(x) } else { x }
    }

    /// Stride-one 3x3 layers in the fixed-width depth decoder. CubeCL can fall back
    /// to scalar direct convolution here even when its matrix multiply is fast.
    pub(super) fn forward_depth_3x3(&self, input: Tensor<4>) -> Tensor<4> {
        #[cfg(feature = "gpu")]
        if let Some(bias) = &self.conv.bias
            && self.depth_patch_matmul
            && depth_patch_fits(input.dims())
        {
            let x = depth_conv3x3(
                input,
                self.conv.weight.val(),
                bias.val(),
                DEPTH_PATCH_ELEMENTS,
            );
            return silu(x);
        }
        self.forward(input)
    }

    #[cfg(feature = "pretrained")]
    pub(super) fn prepare_depth_conv(&mut self) {
        self.fold_batch_norm();
        #[cfg(feature = "gpu")]
        if self.conv.kernel_size == [3, 3] && self.conv.bias.is_some() && !self.depth_patch_matmul {
            let weight = self.conv.weight.val();
            if needs_depth_patch_matmul(&weight) {
                self.conv.weight = burn::module::Param::from_tensor(pack_depth_weight(weight));
                self.depth_patch_matmul = true;
            }
        }
    }

    #[cfg(feature = "pretrained")]
    pub(super) fn fold_batch_norm(&mut self) {
        use burn::{module::Param, tensor::DType};

        if self.conv.bias.is_some() {
            return;
        }
        let weight = self.conv.weight.val();
        let stats = [
            self.bn.gamma.val(),
            self.bn.beta.val(),
            self.bn.running_mean.value(),
            self.bn.running_var.value(),
        ];
        if weight.dtype() != DType::F32 || stats.iter().any(|value| value.dtype() != DType::F32) {
            return;
        }
        let [gamma, beta, mean, var] = stats;
        let scale = gamma / (var + self.bn.epsilon).sqrt();
        let bias = beta - mean * scale.clone();
        let [channels] = scale.dims();
        let weight = weight * scale.reshape([channels, 1, 1, 1]);
        self.conv.weight = Param::from_tensor(weight.detach());
        self.conv.bias = Some(Param::from_tensor(bias.detach()));
    }
}

#[cfg(feature = "gpu")]
fn depth_patch_fits([batch, channels, height, width]: [usize; 4]) -> bool {
    let row_elements = batch
        .checked_mul(channels)
        .and_then(|n| n.checked_mul(width))
        .and_then(|n| n.checked_mul(9));
    height > 0 && matches!(row_elements, Some(1..=DEPTH_PATCH_ELEMENTS))
}

#[cfg(all(feature = "pretrained", feature = "gpu"))]
fn needs_depth_patch_matmul(input: &Tensor<4>) -> bool {
    use burn::{backend::DispatchDevice, tensor::DType};
    use cubecl::ir::{ElemType, FloatKind};

    let device = input.device();
    let DispatchDevice::Cube(device) = device.as_dispatch() else {
        return false;
    };
    let client = device.client();
    // CubeK's fp32 implicit-GEMM convolution candidates require either an f32
    // or a TF32 matrix instruction. Keep native selection wherever one exists.
    let f32_type = ElemType::Float(FloatKind::F32);
    let matrix = &client.properties().features.matmul;
    input.dtype() == DType::F32
        && client.name() == "wgpu<spirv>"
        && !matrix.cmma.iter().chain(&matrix.mma).any(|tile| {
            matches!(
                tile.a_type,
                ElemType::Float(FloatKind::F32 | FloatKind::TF32)
            ) && tile.a_type == tile.b_type
                && tile.cd_type == f32_type
        })
}

#[cfg(any(all(feature = "pretrained", feature = "gpu"), test))]
fn pack_depth_weight(weight: Tensor<4>) -> Tensor<4> {
    let [outputs, channels, h, w] = weight.dims();
    // Materialize the patch matrix once, then retain OIHW logical axes for Conv2d.
    weight
        .permute([0, 2, 3, 1])
        .reshape([outputs, h * w * channels])
        .reshape([outputs, h, w, channels])
        .permute([0, 3, 1, 2])
}

/// Pad once, then form a dense matrix of 3x3 patches for one output band at a
/// time. The workspace limit is measured in elements (32 MiB for fp32 by default).
#[cfg(any(feature = "gpu", test))]
fn depth_conv3x3(
    input: Tensor<4>,
    weight: Tensor<4>,
    bias: Tensor<1>,
    workspace: usize,
) -> Tensor<4> {
    let [batch, channels, height, width] = input.dims();
    let [output_channels, _, _, _] = weight.dims();
    let patch = channels * 9;
    let rows = (workspace / (batch * width * patch)).clamp(1, height);
    let padded = input
        .permute([0, 2, 3, 1])
        .pad([(1, 1), (1, 1), (0, 0)], 0.0);
    let weight = weight
        .permute([0, 2, 3, 1])
        .reshape([1, output_channels, patch])
        .swap_dims(1, 2);
    let convolve = |input: Tensor<4>, h: usize| {
        let patches = input
            .unfold::<5, _>(1, 3, 1)
            .unfold::<6, _>(2, 3, 1)
            .permute([0, 1, 2, 4, 5, 3])
            .reshape([batch, h * width, patch]);
        patches
            .matmul(weight.clone())
            .reshape([batch, h, width, output_channels])
    };
    let output = if rows == height {
        convolve(padded, height)
    } else {
        let bands = (0..height)
            .step_by(rows)
            .map(|start| {
                let end = (start + rows).min(height);
                convolve(padded.clone().slice_dim(1, start..end + 2), end - start)
            })
            .collect();
        Tensor::cat(bands, 1)
    };
    (output + bias.reshape([1, 1, 1, output_channels])).permute([0, 3, 1, 2])
}

/// Batch-normalization flavor of a `Conv` module.
///
/// Ultralytics' `initialize_weights` overrides PyTorch's BatchNorm defaults (eps 1e-3, momentum
/// 0.03) and the detect/seg/pose/obb checkpoints were trained that way, but the official
/// YOLO26-cls checkpoints carry plain PyTorch BatchNorm defaults (eps 1e-5, momentum 0.1) — the
/// epsilon is part of the checkpoint's inference graph, so the flavor is a checkpoint attribute,
/// not a global constant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(super) enum BnFlavor {
    /// Ultralytics convention: eps 1e-3, momentum 0.03.
    #[default]
    Ultralytics,
    /// PyTorch `nn.BatchNorm2d` defaults: eps 1e-5, momentum 0.1.
    Pytorch,
}

impl BnFlavor {
    fn eps(self) -> f64 {
        match self {
            Self::Ultralytics => 1e-3,
            Self::Pytorch => 1e-5,
        }
    }

    fn momentum(self) -> f64 {
        match self {
            Self::Ultralytics => 0.03,
            Self::Pytorch => 0.1,
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct ConvConfig {
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    stride: usize,
    groups: usize,
    act: bool,
    bn: BnFlavor,
}

impl ConvConfig {
    pub(super) fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
    ) -> Self {
        Self {
            in_channels,
            out_channels,
            kernel_size,
            stride,
            groups: 1,
            act: true,
            bn: BnFlavor::default(),
        }
    }

    pub(super) fn depthwise(mut self) -> Self {
        self.groups = self.out_channels;
        self
    }

    pub(super) fn without_act(mut self) -> Self {
        self.act = false;
        self
    }

    pub(super) fn with_bn_flavor(mut self, bn: BnFlavor) -> Self {
        self.bn = bn;
        self
    }

    pub(super) fn init(&self, device: &Device) -> Conv {
        let padding = (self.kernel_size - 1) / 2;
        let conv = Conv2dConfig::new(
            [self.in_channels, self.out_channels],
            [self.kernel_size, self.kernel_size],
        )
        .with_stride([self.stride, self.stride])
        .with_padding(PaddingConfig2d::Explicit(
            padding, padding, padding, padding,
        ))
        .with_groups(self.groups)
        .with_bias(false)
        .init(device);
        let bn = BatchNormConfig::new(self.out_channels)
            .with_epsilon(self.bn.eps())
            .with_momentum(self.bn.momentum())
            .init(device);
        Conv {
            conv,
            bn,
            act: self.act,
            #[cfg(feature = "gpu")]
            depth_patch_matmul: false,
        }
    }
}

/// Ultralytics `Bottleneck` with two 3x3 convolutions and an explicit hidden width.
///
/// YOLO26 builds this block with two different expansions: C3k2 chains keep Ultralytics' default
/// half-width hidden convolution while C3k's inner chain passes `e=1.0`, so the hidden width is
/// declared per instance instead of derived from the channel count.
#[derive(Module, Debug)]
pub struct Bottleneck {
    cv1: Conv,
    cv2: Conv,
    add: bool,
}

#[cfg(feature = "pretrained")]
pub(super) mod inference {
    use super::{Attention, Bottleneck, C2Psa, C3k, C3k2, C3k2Attn, C3k2C3k, Conv, PsaBlock, Sppf};

    pub(crate) trait PrepareForInference {
        fn prepare_for_inference(&mut self);
    }

    impl PrepareForInference for Conv {
        fn prepare_for_inference(&mut self) {
            Conv::fold_batch_norm(self);
        }
    }

    impl<T: PrepareForInference> PrepareForInference for Vec<T> {
        fn prepare_for_inference(&mut self) {
            for block in self {
                block.prepare_for_inference();
            }
        }
    }

    impl<A: PrepareForInference, B: PrepareForInference> PrepareForInference for (A, B) {
        fn prepare_for_inference(&mut self) {
            self.0.prepare_for_inference();
            self.1.prepare_for_inference();
        }
    }

    // Blocks with the same child names can share the list, even when the child types differ by scale.
    macro_rules! fold_children {
        ($($model:ty),+ => $fields:tt) => { $(fold_children!(@impl $model, $fields);)+ };
        (@impl $model:ty, [$($child:ident),+]) => {
            impl PrepareForInference for $model {
                fn prepare_for_inference(&mut self) {
                    $(self.$child.prepare_for_inference();)+
                }
            }
        };
    }
    pub(crate) use fold_children;

    fold_children!(Bottleneck, Sppf => [cv1, cv2]);
    fold_children!(C3k => [cv1, cv2, cv3, m]);
    fold_children!(C3k2, C3k2C3k, C3k2Attn, C2Psa => [cv1, cv2, m]);
    fold_children!(Attention => [qkv, proj, pe]);
    fold_children!(PsaBlock => [attn, ffn]);
}

impl Bottleneck {
    pub fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        let x = self.cv2.forward(self.cv1.forward(input.clone()));
        if self.add { input + x } else { x }
    }
}

pub(super) struct BottleneckConfig {
    channels: usize,
    hidden: usize,
    add: bool,
    bn: BnFlavor,
}

impl BottleneckConfig {
    /// Declare a bottleneck whose input and output channel counts are equal.
    ///
    /// Every YOLO26 use site satisfies `c1 == c2`, which is the only case where the shortcut add
    /// in Ultralytics' `Bottleneck` is active.
    pub(super) fn new(channels: usize, hidden: usize, shortcut: bool) -> Self {
        Self {
            channels,
            hidden,
            add: shortcut,
            bn: BnFlavor::default(),
        }
    }

    pub(super) fn with_bn_flavor(mut self, bn: BnFlavor) -> Self {
        self.bn = bn;
        self
    }

    pub(super) fn init(&self, device: &Device) -> Bottleneck {
        Bottleneck {
            cv1: ConvConfig::new(self.channels, self.hidden, 3, 1)
                .with_bn_flavor(self.bn)
                .init(device),
            cv2: ConvConfig::new(self.hidden, self.channels, 3, 1)
                .with_bn_flavor(self.bn)
                .init(device),
            add: self.add,
        }
    }
}

/// Ultralytics `C3k`: a C3 block whose full-width bottleneck chain runs on half-width branches.
#[derive(Module, Debug)]
pub struct C3k {
    cv1: Conv,
    cv2: Conv,
    cv3: Conv,
    m: Vec<Bottleneck>,
}

impl C3k {
    pub fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        let branch = self
            .m
            .iter()
            .fold(self.cv1.forward(input.clone()), |x, bottleneck| {
                bottleneck.forward(x)
            });
        let skip = self.cv2.forward(input);
        self.cv3.forward(Tensor::cat(vec![branch, skip], 1))
    }
}

pub(super) struct C3kConfig {
    channels: usize,
    repeats: usize,
    shortcut: bool,
    bn: BnFlavor,
}

impl C3kConfig {
    /// Ultralytics instantiates C3k inside C3k2 as `C3k(c, c, 2, shortcut)` with its default
    /// expansion of 0.5 and default kernel of 3, so those values are fixed here.
    pub(super) fn new(channels: usize, repeats: usize, shortcut: bool) -> Self {
        Self {
            channels,
            repeats,
            shortcut,
            bn: BnFlavor::default(),
        }
    }

    pub(super) fn with_bn_flavor(mut self, bn: BnFlavor) -> Self {
        self.bn = bn;
        self
    }

    pub(super) fn init(&self, device: &Device) -> C3k {
        let hidden = self.channels / 2;
        C3k {
            cv1: ConvConfig::new(self.channels, hidden, 1, 1)
                .with_bn_flavor(self.bn)
                .init(device),
            cv2: ConvConfig::new(self.channels, hidden, 1, 1)
                .with_bn_flavor(self.bn)
                .init(device),
            cv3: ConvConfig::new(hidden * 2, self.channels, 1, 1)
                .with_bn_flavor(self.bn)
                .init(device),
            m: (0..self.repeats)
                .map(|_| {
                    BottleneckConfig::new(hidden, hidden, self.shortcut)
                        .with_bn_flavor(self.bn)
                        .init(device)
                })
                .collect(),
        }
    }
}

/// Ultralytics `C3k2` with the plain bottleneck chain used by the early backbone stages.
#[derive(Module, Debug)]
pub struct C3k2 {
    cv1: Conv,
    cv2: Conv,
    m: Vec<Bottleneck>,
}

impl C3k2 {
    pub fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        let y = self.cv1.forward(input);
        let [batch, channels, height, width] = y.dims();
        let half = channels / 2;
        let skip = y.clone().slice([0..batch, 0..half, 0..height, 0..width]);
        let mut hidden = y.slice([0..batch, half..channels, 0..height, 0..width]);
        // The bottleneck chain consumes the second chunk, mirroring torch's `m(y[-1])`.
        let mut outputs = vec![skip, hidden.clone()];
        for bottleneck in &self.m {
            hidden = bottleneck.forward(hidden);
            outputs.push(hidden.clone());
        }
        self.cv2.forward(Tensor::cat(outputs, 1))
    }
}

/// Shared construction logic for the C3k2 variants: a split convolution, an output projection
/// sized for the skip plus every chained block, and the caller's expansion (`e`, default 0.5).
pub(super) struct C3k2Shell {
    in_channels: usize,
    out_channels: usize,
    hidden: usize,
    repeats: usize,
    bn: BnFlavor,
}

impl C3k2Shell {
    /// `expansion` is C3k2's `e` argument; the backbone's small stages pass 0.25 and every other
    /// stage uses the default 0.5.
    pub(super) fn new(
        in_channels: usize,
        out_channels: usize,
        repeats: usize,
        expansion: f32,
    ) -> Self {
        Self {
            in_channels,
            out_channels,
            hidden: (out_channels as f32 * expansion) as usize,
            repeats,
            bn: BnFlavor::default(),
        }
    }

    pub(super) fn with_bn_flavor(mut self, bn: BnFlavor) -> Self {
        self.bn = bn;
        self
    }

    fn init_conv(&self, device: &Device) -> (Conv, Conv) {
        (
            ConvConfig::new(self.in_channels, 2 * self.hidden, 1, 1)
                .with_bn_flavor(self.bn)
                .init(device),
            ConvConfig::new((2 + self.repeats) * self.hidden, self.out_channels, 1, 1)
                .with_bn_flavor(self.bn)
                .init(device),
        )
    }
}

pub(super) struct C3k2Config {
    shell: C3k2Shell,
    shortcut: bool,
}

impl C3k2Config {
    pub(super) fn new(
        in_channels: usize,
        out_channels: usize,
        repeats: usize,
        expansion: f32,
        shortcut: bool,
    ) -> Self {
        Self {
            shell: C3k2Shell::new(in_channels, out_channels, repeats, expansion),
            shortcut,
        }
    }

    pub(super) fn with_bn_flavor(mut self, bn: BnFlavor) -> Self {
        self.shell = self.shell.with_bn_flavor(bn);
        self
    }

    pub(super) fn init(&self, device: &Device) -> C3k2 {
        let (cv1, cv2) = self.shell.init_conv(device);
        // Ultralytics' plain C3k2 bottleneck keeps the default half-width expansion.
        let hidden = self.shell.hidden;
        let m = (0..self.shell.repeats)
            .map(|_| {
                BottleneckConfig::new(hidden, hidden / 2, self.shortcut)
                    .with_bn_flavor(self.shell.bn)
                    .init(device)
            })
            .collect();
        C3k2 { cv1, cv2, m }
    }
}

/// Ultralytics `C3k2` with a C3k chain, used by the P3/P4 stages.
#[derive(Module, Debug)]
pub struct C3k2C3k {
    cv1: Conv,
    cv2: Conv,
    m: Vec<C3k>,
}

impl C3k2C3k {
    pub fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        let y = self.cv1.forward(input);
        let [batch, channels, height, width] = y.dims();
        let half = channels / 2;
        let skip = y.clone().slice([0..batch, 0..half, 0..height, 0..width]);
        let mut hidden = y.slice([0..batch, half..channels, 0..height, 0..width]);
        let mut outputs = vec![skip, hidden.clone()];
        for c3k in &self.m {
            hidden = c3k.forward(hidden);
            outputs.push(hidden.clone());
        }
        self.cv2.forward(Tensor::cat(outputs, 1))
    }
}

pub(super) struct C3k2C3kConfig {
    shell: C3k2Shell,
    shortcut: bool,
}

impl C3k2C3kConfig {
    /// `expansion` is C3k2's `e` argument, which sizes the shell's hidden width. The neck and
    /// P4/P5 backbone stages keep Ultralytics' default 0.5 while the early backbone stages of the
    /// m/l/x scales force `c3k` on with the YAML's 0.25 expansion.
    pub(super) fn new(
        in_channels: usize,
        out_channels: usize,
        repeats: usize,
        shortcut: bool,
        expansion: f32,
    ) -> Self {
        Self {
            shell: C3k2Shell::new(in_channels, out_channels, repeats, expansion),
            shortcut,
        }
    }

    pub(super) fn with_bn_flavor(mut self, bn: BnFlavor) -> Self {
        self.shell = self.shell.with_bn_flavor(bn);
        self
    }

    pub(super) fn init(&self, device: &Device) -> C3k2C3k {
        let (cv1, cv2) = self.shell.init_conv(device);
        // Ultralytics builds `C3k(self.c, self.c, 2, shortcut)` for every C3k chain block.
        let m = (0..self.shell.repeats)
            .map(|_| {
                C3kConfig::new(self.shell.hidden, 2, self.shortcut)
                    .with_bn_flavor(self.shell.bn)
                    .init(device)
            })
            .collect();
        C3k2C3k { cv1, cv2, m }
    }
}

/// Ultralytics `C3k2` with a bottleneck-plus-attention chain, used by the P5 stage.
#[derive(Module, Debug)]
pub struct C3k2Attn {
    cv1: Conv,
    cv2: Conv,
    m: Vec<(Bottleneck, PsaBlock)>,
}

impl C3k2Attn {
    pub fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        let y = self.cv1.forward(input);
        let [batch, channels, height, width] = y.dims();
        let half = channels / 2;
        let skip = y.clone().slice([0..batch, 0..half, 0..height, 0..width]);
        let mut hidden = y.slice([0..batch, half..channels, 0..height, 0..width]);
        let mut outputs = vec![skip, hidden.clone()];
        for (bottleneck, psa_block) in &self.m {
            hidden = psa_block.forward(bottleneck.forward(hidden));
            outputs.push(hidden.clone());
        }
        self.cv2.forward(Tensor::cat(outputs, 1))
    }
}

pub(super) struct C3k2AttnConfig {
    shell: C3k2Shell,
    shortcut: bool,
}

impl C3k2AttnConfig {
    pub(super) fn new(
        in_channels: usize,
        out_channels: usize,
        repeats: usize,
        shortcut: bool,
    ) -> Self {
        Self {
            shell: C3k2Shell::new(in_channels, out_channels, repeats, 0.5),
            shortcut,
        }
    }

    pub(super) fn init(&self, device: &Device) -> C3k2Attn {
        let (cv1, cv2) = self.shell.init_conv(device);
        // Ultralytics builds `Sequential(Bottleneck(c, c, shortcut), PSABlock(c, 0.5, max(c // 64, 1)))`
        // for every attention chain block; the bottleneck keeps the half-width expansion.
        let hidden = self.shell.hidden;
        let m = (0..self.shell.repeats)
            .map(|_| {
                (
                    BottleneckConfig::new(hidden, hidden / 2, self.shortcut)
                        .with_bn_flavor(self.shell.bn)
                        .init(device),
                    PsaBlockConfig::new(hidden)
                        .with_bn_flavor(self.shell.bn)
                        .init(device),
                )
            })
            .collect();
        C3k2Attn { cv1, cv2, m }
    }
}

/// Ultralytics `Attention`: multi-head self-attention with a depth-wise positional encoding.
#[derive(Module, Debug)]
pub struct Attention {
    qkv: Conv,
    proj: Conv,
    pe: Conv,
    num_heads: usize,
    head_dim: usize,
    key_dim: usize,
    scale: f32,
}

impl Attention {
    pub fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        let [batch, channels, height, width] = input.dims();
        let tokens = height * width;
        let kd = self.key_dim;
        let hd = self.head_dim;
        let qkv = self
            .qkv
            .forward(input)
            .reshape([batch, self.num_heads, kd * 2 + hd, tokens]);
        let q = qkv
            .clone()
            .slice([0..batch, 0..self.num_heads, 0..kd, 0..tokens]);
        let k = qkv
            .clone()
            .slice([0..batch, 0..self.num_heads, kd..kd * 2, 0..tokens]);
        let v = qkv.slice([0..batch, 0..self.num_heads, kd * 2..kd * 2 + hd, 0..tokens]);

        let attn = (q * self.scale).swap_dims(2, 3).matmul(k);
        let attn = softmax(attn, 3);
        let attended = v
            .clone()
            .matmul(attn.swap_dims(2, 3))
            .reshape([batch, channels, height, width]);
        let pe = self.pe.forward(v.reshape([batch, channels, height, width]));
        self.proj.forward(attended + pe)
    }
}

pub(super) struct AttentionConfig {
    dim: usize,
    num_heads: usize,
    attn_ratio: f32,
    bn: BnFlavor,
}

impl AttentionConfig {
    pub(super) fn new(dim: usize, num_heads: usize) -> Self {
        Self {
            dim,
            num_heads,
            attn_ratio: 0.5,
            bn: BnFlavor::default(),
        }
    }

    pub(super) fn with_bn_flavor(mut self, bn: BnFlavor) -> Self {
        self.bn = bn;
        self
    }

    pub(super) fn init(&self, device: &Device) -> Attention {
        let head_dim = self.dim / self.num_heads;
        let key_dim = (head_dim as f32 * self.attn_ratio) as usize;
        let qkv_channels = self.dim + key_dim * self.num_heads * 2;
        Attention {
            qkv: ConvConfig::new(self.dim, qkv_channels, 1, 1)
                .with_bn_flavor(self.bn)
                .without_act()
                .init(device),
            proj: ConvConfig::new(self.dim, self.dim, 1, 1)
                .with_bn_flavor(self.bn)
                .without_act()
                .init(device),
            pe: ConvConfig::new(self.dim, self.dim, 3, 1)
                .depthwise()
                .with_bn_flavor(self.bn)
                .without_act()
                .init(device),
            num_heads: self.num_heads,
            head_dim,
            key_dim,
            scale: (key_dim as f32).powf(-0.5),
        }
    }
}

/// Ultralytics `PSABlock`: attention plus a feed-forward refinement, each with a residual add.
///
/// Every YOLO26 use site keeps Ultralytics' default `shortcut=True`, so the residual adds are
/// unconditional.
#[derive(Module, Debug)]
pub struct PsaBlock {
    attn: Attention,
    ffn: (Conv, Conv),
}

impl PsaBlock {
    pub fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        let x = input.clone() + self.attn.forward(input);
        x.clone() + self.ffn.1.forward(self.ffn.0.forward(x))
    }
}

pub(super) struct PsaBlockConfig {
    dim: usize,
    bn: BnFlavor,
}

impl PsaBlockConfig {
    pub(super) fn new(dim: usize) -> Self {
        Self {
            dim,
            bn: BnFlavor::default(),
        }
    }

    pub(super) fn with_bn_flavor(mut self, bn: BnFlavor) -> Self {
        self.bn = bn;
        self
    }

    pub(super) fn init(&self, device: &Device) -> PsaBlock {
        PsaBlock {
            attn: AttentionConfig::new(self.dim, (self.dim / 64).max(1))
                .with_bn_flavor(self.bn)
                .init(device),
            ffn: (
                ConvConfig::new(self.dim, self.dim * 2, 1, 1)
                    .with_bn_flavor(self.bn)
                    .init(device),
                ConvConfig::new(self.dim * 2, self.dim, 1, 1)
                    .with_bn_flavor(self.bn)
                    .without_act()
                    .init(device),
            ),
        }
    }
}

/// Ultralytics `C2PSA`: split the projected input and refine one half with PSABlocks.
#[derive(Module, Debug)]
pub struct C2Psa {
    cv1: Conv,
    cv2: Conv,
    m: Vec<PsaBlock>,
}

impl C2Psa {
    pub fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        let y = self.cv1.forward(input);
        let [batch, channels, height, width] = y.dims();
        let half = channels / 2;
        let a = y.clone().slice([0..batch, 0..half, 0..height, 0..width]);
        let mut b = y.slice([0..batch, half..channels, 0..height, 0..width]);
        for block in &self.m {
            b = block.forward(b);
        }
        self.cv2.forward(Tensor::cat(vec![a, b], 1))
    }
}

pub(super) struct C2PsaConfig {
    channels: usize,
    repeats: usize,
    bn: BnFlavor,
}

impl C2PsaConfig {
    pub(super) fn new(channels: usize, repeats: usize) -> Self {
        Self {
            channels,
            repeats,
            bn: BnFlavor::default(),
        }
    }

    pub(super) fn with_bn_flavor(mut self, bn: BnFlavor) -> Self {
        self.bn = bn;
        self
    }

    pub(super) fn init(&self, device: &Device) -> C2Psa {
        let hidden = self.channels / 2;
        C2Psa {
            cv1: ConvConfig::new(self.channels, hidden * 2, 1, 1)
                .with_bn_flavor(self.bn)
                .init(device),
            cv2: ConvConfig::new(hidden * 2, self.channels, 1, 1)
                .with_bn_flavor(self.bn)
                .init(device),
            m: (0..self.repeats)
                .map(|_| {
                    PsaBlockConfig::new(hidden)
                        .with_bn_flavor(self.bn)
                        .init(device)
                })
                .collect(),
        }
    }
}

/// Ultralytics `SPPF` as built for YOLO26: an activation-free input projection, a configurable
/// pooling chain, and an optional residual add around the whole module.
#[derive(Module, Debug)]
pub struct Sppf {
    cv1: Conv,
    cv2: Conv,
    pool: MaxPool2d,
    pools: usize,
    add: bool,
}

impl Sppf {
    pub fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        let x = self.cv1.forward(input.clone());
        let mut pooled = vec![x.clone()];
        for _ in 0..self.pools {
            let next = self.pool.forward(pooled[pooled.len() - 1].clone());
            pooled.push(next);
        }
        let y = self.cv2.forward(Tensor::cat(pooled, 1));
        if self.add { y + input } else { y }
    }
}

pub(super) struct SppfConfig {
    channels: usize,
    pools: usize,
    add: bool,
}

impl SppfConfig {
    /// `add` mirrors Ultralytics' `shortcut and c1 == c2`; the YOLO26n SPPF has equal input and
    /// output channels, so the shortcut add is active.
    pub(super) fn new(channels: usize, pools: usize, add: bool) -> Self {
        Self {
            channels,
            pools,
            add,
        }
    }

    pub(super) fn init(&self, device: &Device) -> Sppf {
        let hidden = self.channels / 2;
        Sppf {
            cv1: ConvConfig::new(self.channels, hidden, 1, 1)
                .without_act()
                .init(device),
            cv2: ConvConfig::new(hidden * (self.pools + 1), self.channels, 1, 1).init(device),
            pool: MaxPool2dConfig::new([5, 5])
                .with_strides([1, 1])
                .with_padding(PaddingConfig2d::Explicit(2, 2, 2, 2))
                .init(),
            pools: self.pools,
            add: self.add,
        }
    }
}

/// Nearest-neighbor 2x upsample used by the neck.
pub(super) fn upsample_nearest_2x(input: Tensor<4>) -> Tensor<4> {
    let [_, _, height, width] = input.dims();
    interpolate(
        input,
        InterpolateOptions::new(InterpolateMode::Nearest).with_output_size([height * 2, width * 2]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn depth_patch_matmul_matches_padded_convolution_across_bands() {
        use burn::module::Param;
        use burn::tensor::TensorData;

        let device = Device::flex();
        let values = |n: usize| (0..n).map(|i| (i * 3 % 17) as f32 * 0.125 - 1.0).collect();
        let mut conv = Conv2dConfig::new([2, 3], [3, 3])
            .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
            .init(&device);
        conv.weight = Param::from_tensor(Tensor::from_data(
            TensorData::new(values(54), [3, 2, 3, 3]),
            &device,
        ));
        let bias = Tensor::from_floats([0.5, -0.75, 0.25], &device);
        conv.bias = Some(Param::from_tensor(bias.clone()));
        for [batch, h, w] in [[1, 1, 1], [2, 5, 3]] {
            let input = Tensor::from_data(
                TensorData::new(values(batch * 2 * h * w), [batch, 2, h, w]),
                &device,
            );
            let expected = conv.forward(input.clone()).into_data();
            let packed = pack_depth_weight(conv.weight.val());
            for rows in [1, 2, h] {
                let result = depth_conv3x3(
                    input.clone(),
                    packed.clone(),
                    bias.clone(),
                    rows * batch * w * 18,
                );
                assert_eq!(result.dims(), [batch, 3, h, w]);
                assert_eq!(
                    result.into_data().as_slice::<f32>().unwrap(),
                    expected.as_slice::<f32>().unwrap()
                );
            }
        }
    }

    #[cfg(feature = "pretrained")]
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
        ] {
            let mut layer = config.init(&device);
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
            layer.fold_batch_norm();
            layer.fold_batch_norm();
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

    #[test]
    fn produces_declared_shapes_for_yolo26n_blocks() {
        let worker = std::thread::Builder::new()
            .stack_size(32 * 1024 * 1024)
            .spawn(|| {
                let device = Device::flex();
                let c3k2: C3k2 = C3k2Config::new(32, 64, 1, 0.25, true).init(&device);
                let out = c3k2.forward(Tensor::zeros([1, 32, 40, 40], &device));
                assert_eq!(out.dims(), [1, 64, 40, 40]);

                let c3k2_c3k: C3k2C3k = C3k2C3kConfig::new(128, 128, 1, true, 0.5).init(&device);
                let out = c3k2_c3k.forward(Tensor::zeros([1, 128, 20, 20], &device));
                assert_eq!(out.dims(), [1, 128, 20, 20]);

                let c3k2_attn: C3k2Attn = C3k2AttnConfig::new(384, 256, 1, true).init(&device);
                let out = c3k2_attn.forward(Tensor::zeros([1, 384, 10, 10], &device));
                assert_eq!(out.dims(), [1, 256, 10, 10]);

                let sppf: Sppf = SppfConfig::new(256, 3, true).init(&device);
                let out = sppf.forward(Tensor::zeros([1, 256, 10, 10], &device));
                assert_eq!(out.dims(), [1, 256, 10, 10]);

                let c2_psa: C2Psa = C2PsaConfig::new(256, 1).init(&device);
                let out = c2_psa.forward(Tensor::zeros([1, 256, 10, 10], &device));
                assert_eq!(out.dims(), [1, 256, 10, 10]);
            })
            .expect("shape-test worker should start");
        worker.join().expect("shape-test worker should not panic");
    }
}
