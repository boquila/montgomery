//! Native Burn implementation of the Ultralytics YOLO26-cls classification family (n/s/m/l/x).
//!
//! The classification graph is the YOLO26 backbone without the SPPF stage and without the
//! detection neck: layers 0-9 end in a C2PSA stage that feeds Ultralytics' `Classify` head
//! (1x1 Conv to 1280 channels, global average pooling, one linear layer to 1000 ImageNet classes).
//! Inference returns softmax probabilities; the runtime exposes the top-5 classes.
//!
//! The m/l/x scales force `c3k=True` on the early backbone stages (`parse_model`'s m/l/x rule)
//! and cap channels at 512, so those variants declare a structurally different body graph.

use burn::{
    module::Module,
    nn,
    tensor::{Device, Tensor},
};

use super::blocks::{
    BnFlavor, C2Psa, C2PsaConfig, C3k2, C3k2C3k, C3k2C3kConfig, C3k2Config, Conv, ConvConfig,
};

/// Every Conv in the official YOLO26-cls checkpoints carries plain PyTorch BatchNorm defaults
/// (eps 1e-5, momentum 0.1) instead of the Ultralytics-initialized values the detect family uses.
fn conv_cfg(
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    stride: usize,
) -> ConvConfig {
    ConvConfig::new(in_channels, out_channels, kernel_size, stride)
        .with_bn_flavor(BnFlavor::Pytorch)
}
/// Number of ImageNet classes the official YOLO26-cls checkpoints were trained on.
pub const NUM_CLASSES: usize = 1000;

/// Hidden width of the `Classify` head's 1x1 convolution (efficientnet_b0 size).
const HEAD_HIDDEN: usize = 1280;

/// Classification head output: pre-softmax logits and their softmax probabilities.
pub struct ClassificationOutput {
    /// Raw linear logits, `[batch, NUM_CLASSES]`.
    pub logits: Tensor<2>,
    /// Softmax probabilities, `[batch, NUM_CLASSES]` (Ultralytics' `Classify` output).
    pub probs: Tensor<2>,
}

/// Ultralytics `Classify` head: 1x1 convolution, global average pooling, dropout (inert at
/// inference), and one linear layer. Field names match the official `model.10` checkpoint keys
/// after remapping.
#[derive(Module, Debug)]
pub struct ClassifyHead {
    conv: Conv,
    linear: nn::Linear,
}

fold_children!(ClassifyHead => [conv]);
fold_children!(Yolo26ClassifyBodySmall, Yolo26ClassifyBodyLarge => [model_0, model_1, model_2, model_3, model_4, model_5, model_6, model_7, model_8, model_9]);

impl ClassifyHead {
    pub fn forward(&self, input: Tensor<4>) -> ClassificationOutput {
        let [batch, _, _, _] = input.dims();
        let pooled = burn::tensor::module::adaptive_avg_pool2d(self.conv.forward(input), [1, 1])
            .reshape([batch, HEAD_HIDDEN]);
        let logits = self.linear.forward(pooled);
        let probs = burn::tensor::activation::softmax(logits.clone(), 1);
        ClassificationOutput { logits, probs }
    }

    pub fn forward_train(&self, input: Tensor<4>) -> Tensor<2> {
        let [batch, _, _, _] = input.dims();
        let pooled = burn::tensor::module::adaptive_avg_pool2d(self.conv.forward(input), [1, 1])
            .reshape([batch, HEAD_HIDDEN]);
        self.linear.forward(pooled)
    }
}

#[derive(Debug)]
pub struct ClassifyHeadConfig {
    input_channels: usize,
    num_classes: usize,
}

impl ClassifyHeadConfig {
    pub fn new(input_channels: usize) -> Self {
        Self {
            input_channels,
            num_classes: NUM_CLASSES,
        }
    }

    pub fn with_num_classes(mut self, num_classes: usize) -> Self {
        assert!(num_classes > 0, "class count must be positive");
        self.num_classes = num_classes;
        self
    }

    pub fn init(&self, device: &Device) -> ClassifyHead {
        ClassifyHead {
            conv: conv_cfg(self.input_channels, HEAD_HIDDEN, 1, 1).init(device),
            linear: nn::LinearConfig::new(HEAD_HIDDEN, self.num_classes).init(device),
        }
    }
}

/// YOLO26-cls backbone (layers 0-9), n and s scales: plain C3k2 bottleneck chains on the early
/// stages, C3k chains on the later stages, and the C2PSA stage where the detect body has SPPF.
#[derive(Module, Debug)]
pub struct Yolo26ClassifyBodySmall {
    model_0: Conv,
    model_1: Conv,
    model_2: C3k2,
    model_3: Conv,
    model_4: C3k2,
    model_5: Conv,
    model_6: C3k2C3k,
    model_7: Conv,
    model_8: C3k2C3k,
    model_9: C2Psa,
}

impl Yolo26ClassifyBodySmall {
    pub fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        let x = self.model_0.forward(input);
        let x = self.model_1.forward(x);
        let x = self.model_2.forward(x);
        let x = self.model_3.forward(x);
        let x = self.model_4.forward(x);
        let x = self.model_5.forward(x);
        let x = self.model_6.forward(x);
        let x = self.model_7.forward(x);
        let x = self.model_8.forward(x);
        self.model_9.forward(x)
    }
}

/// YOLO26-cls backbone (layers 0-9), m/l/x scales: `parse_model` forces `c3k=True` on every C3k2
/// stage and the YAML caps `max_channels` at 512.
#[derive(Module, Debug)]
pub struct Yolo26ClassifyBodyLarge {
    model_0: Conv,
    model_1: Conv,
    model_2: C3k2C3k,
    model_3: Conv,
    model_4: C3k2C3k,
    model_5: Conv,
    model_6: C3k2C3k,
    model_7: Conv,
    model_8: C3k2C3k,
    model_9: C2Psa,
}

impl Yolo26ClassifyBodyLarge {
    pub fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        let x = self.model_0.forward(input);
        let x = self.model_1.forward(x);
        let x = self.model_2.forward(x);
        let x = self.model_3.forward(x);
        let x = self.model_4.forward(x);
        let x = self.model_5.forward(x);
        let x = self.model_6.forward(x);
        let x = self.model_7.forward(x);
        let x = self.model_8.forward(x);
        self.model_9.forward(x)
    }
}

yolo_models! {
    classify: ClassifyHead(ClassifyHeadConfig) -> ClassificationOutput, crate::models::yolo26::classification::NUM_CLASSES;
    Yolo26ClsN(Yolo26ClsNConfig) => Yolo26ClassifyBodySmall(Yolo26ClassifyBodyNConfig) [256];
    Yolo26ClsS(Yolo26ClsSConfig) => Yolo26ClassifyBodySmall(Yolo26ClassifyBodySConfig) [512];
    Yolo26ClsM(Yolo26ClsMConfig) => Yolo26ClassifyBodyLarge(Yolo26ClassifyBodyMConfig) [512];
    Yolo26ClsL(Yolo26ClsLConfig) => Yolo26ClassifyBodyLarge(Yolo26ClassifyBodyLConfig) [512];
    Yolo26ClsX(Yolo26ClsXConfig) => Yolo26ClassifyBodyLarge(Yolo26ClassifyBodyXConfig) [768];
}

/// Configuration for the fixed YOLO26n-cls backbone (depth 0.50, width 0.25, max channels 1024).
#[derive(Debug, Default)]
pub struct Yolo26ClassifyBodyNConfig;

impl Yolo26ClassifyBodyNConfig {
    pub fn init(&self, device: &Device) -> Yolo26ClassifyBodySmall {
        Yolo26ClassifyBodySmall {
            model_0: conv_cfg(3, 16, 3, 2).init(device),
            model_1: conv_cfg(16, 32, 3, 2).init(device),
            model_2: C3k2Config::new(32, 64, 1, 0.25, true)
                .with_bn_flavor(BnFlavor::Pytorch)
                .init(device),
            model_3: conv_cfg(64, 64, 3, 2).init(device),
            model_4: C3k2Config::new(64, 128, 1, 0.25, true)
                .with_bn_flavor(BnFlavor::Pytorch)
                .init(device),
            model_5: conv_cfg(128, 128, 3, 2).init(device),
            model_6: C3k2C3kConfig::new(128, 128, 1, true, 0.5)
                .with_bn_flavor(BnFlavor::Pytorch)
                .init(device),
            model_7: conv_cfg(128, 256, 3, 2).init(device),
            model_8: C3k2C3kConfig::new(256, 256, 1, true, 0.5)
                .with_bn_flavor(BnFlavor::Pytorch)
                .init(device),
            model_9: C2PsaConfig::new(256, 1)
                .with_bn_flavor(BnFlavor::Pytorch)
                .init(device),
        }
    }
}

/// Configuration for the fixed YOLO26s-cls backbone (depth 0.50, width 0.50, max channels 1024).
#[derive(Debug, Default)]
pub struct Yolo26ClassifyBodySConfig;

impl Yolo26ClassifyBodySConfig {
    pub fn init(&self, device: &Device) -> Yolo26ClassifyBodySmall {
        Yolo26ClassifyBodySmall {
            model_0: conv_cfg(3, 32, 3, 2).init(device),
            model_1: conv_cfg(32, 64, 3, 2).init(device),
            model_2: C3k2Config::new(64, 128, 1, 0.25, true)
                .with_bn_flavor(BnFlavor::Pytorch)
                .init(device),
            model_3: conv_cfg(128, 128, 3, 2).init(device),
            model_4: C3k2Config::new(128, 256, 1, 0.25, true)
                .with_bn_flavor(BnFlavor::Pytorch)
                .init(device),
            model_5: conv_cfg(256, 256, 3, 2).init(device),
            model_6: C3k2C3kConfig::new(256, 256, 1, true, 0.5)
                .with_bn_flavor(BnFlavor::Pytorch)
                .init(device),
            model_7: conv_cfg(256, 512, 3, 2).init(device),
            model_8: C3k2C3kConfig::new(512, 512, 1, true, 0.5)
                .with_bn_flavor(BnFlavor::Pytorch)
                .init(device),
            model_9: C2PsaConfig::new(512, 1)
                .with_bn_flavor(BnFlavor::Pytorch)
                .init(device),
        }
    }
}

/// Configuration for the fixed YOLO26m-cls backbone (depth 0.50, width 1.00, max channels 512).
#[derive(Debug, Default)]
pub struct Yolo26ClassifyBodyMConfig;

impl Yolo26ClassifyBodyMConfig {
    pub fn init(&self, device: &Device) -> Yolo26ClassifyBodyLarge {
        Yolo26ClassifyBodyLarge {
            model_0: conv_cfg(3, 64, 3, 2).init(device),
            model_1: conv_cfg(64, 128, 3, 2).init(device),
            model_2: C3k2C3kConfig::new(128, 256, 1, true, 0.25)
                .with_bn_flavor(BnFlavor::Pytorch)
                .init(device),
            model_3: conv_cfg(256, 256, 3, 2).init(device),
            model_4: C3k2C3kConfig::new(256, 512, 1, true, 0.25)
                .with_bn_flavor(BnFlavor::Pytorch)
                .init(device),
            model_5: conv_cfg(512, 512, 3, 2).init(device),
            model_6: C3k2C3kConfig::new(512, 512, 1, true, 0.5)
                .with_bn_flavor(BnFlavor::Pytorch)
                .init(device),
            model_7: conv_cfg(512, 512, 3, 2).init(device),
            model_8: C3k2C3kConfig::new(512, 512, 1, true, 0.5)
                .with_bn_flavor(BnFlavor::Pytorch)
                .init(device),
            model_9: C2PsaConfig::new(512, 1)
                .with_bn_flavor(BnFlavor::Pytorch)
                .init(device),
        }
    }
}

/// Configuration for the fixed YOLO26l-cls backbone (depth 1.00, width 1.00, max channels 512).
#[derive(Debug, Default)]
pub struct Yolo26ClassifyBodyLConfig;

impl Yolo26ClassifyBodyLConfig {
    pub fn init(&self, device: &Device) -> Yolo26ClassifyBodyLarge {
        Yolo26ClassifyBodyLarge {
            model_0: conv_cfg(3, 64, 3, 2).init(device),
            model_1: conv_cfg(64, 128, 3, 2).init(device),
            model_2: C3k2C3kConfig::new(128, 256, 2, true, 0.25)
                .with_bn_flavor(BnFlavor::Pytorch)
                .init(device),
            model_3: conv_cfg(256, 256, 3, 2).init(device),
            model_4: C3k2C3kConfig::new(256, 512, 2, true, 0.25)
                .with_bn_flavor(BnFlavor::Pytorch)
                .init(device),
            model_5: conv_cfg(512, 512, 3, 2).init(device),
            model_6: C3k2C3kConfig::new(512, 512, 2, true, 0.5)
                .with_bn_flavor(BnFlavor::Pytorch)
                .init(device),
            model_7: conv_cfg(512, 512, 3, 2).init(device),
            model_8: C3k2C3kConfig::new(512, 512, 2, true, 0.5)
                .with_bn_flavor(BnFlavor::Pytorch)
                .init(device),
            model_9: C2PsaConfig::new(512, 2)
                .with_bn_flavor(BnFlavor::Pytorch)
                .init(device),
        }
    }
}

/// Configuration for the fixed YOLO26x-cls backbone (depth 1.00, width 1.50, max channels 512).
#[derive(Debug, Default)]
pub struct Yolo26ClassifyBodyXConfig;

impl Yolo26ClassifyBodyXConfig {
    pub fn init(&self, device: &Device) -> Yolo26ClassifyBodyLarge {
        Yolo26ClassifyBodyLarge {
            model_0: conv_cfg(3, 96, 3, 2).init(device),
            model_1: conv_cfg(96, 192, 3, 2).init(device),
            model_2: C3k2C3kConfig::new(192, 384, 2, true, 0.25)
                .with_bn_flavor(BnFlavor::Pytorch)
                .init(device),
            model_3: conv_cfg(384, 384, 3, 2).init(device),
            model_4: C3k2C3kConfig::new(384, 768, 2, true, 0.25)
                .with_bn_flavor(BnFlavor::Pytorch)
                .init(device),
            model_5: conv_cfg(768, 768, 3, 2).init(device),
            model_6: C3k2C3kConfig::new(768, 768, 2, true, 0.5)
                .with_bn_flavor(BnFlavor::Pytorch)
                .init(device),
            model_7: conv_cfg(768, 768, 3, 2).init(device),
            model_8: C3k2C3kConfig::new(768, 768, 2, true, 0.5)
                .with_bn_flavor(BnFlavor::Pytorch)
                .init(device),
            model_9: C2PsaConfig::new(768, 2)
                .with_bn_flavor(BnFlavor::Pytorch)
                .init(device),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::ultralytics::parity;

    parity::model_tests!(
        "yolo26n-cls",
        Yolo26ClsNConfig,
        parity::classification_tensors,
        yolo26n_cls_imports_official_checkpoint_and_runs_forward,
        yolo26n_cls_matches_ultralytics_golden_tensors,
        yolo26n_cls_measures_single_inference_latency,
        yolo26n_cls_measures_single_inference_latency_gpu,
        yolo26n_cls_matches_ultralytics_end_to_end,
    );
    parity::model_tests!(
        "yolo26s-cls",
        Yolo26ClsSConfig,
        parity::classification_tensors,
        yolo26s_cls_imports_official_checkpoint_and_runs_forward,
        yolo26s_cls_matches_ultralytics_golden_tensors,
        yolo26s_cls_measures_single_inference_latency,
        yolo26s_cls_measures_single_inference_latency_gpu,
        yolo26s_cls_matches_ultralytics_end_to_end,
    );
    parity::model_tests!(
        "yolo26m-cls",
        Yolo26ClsMConfig,
        parity::classification_tensors,
        yolo26m_cls_imports_official_checkpoint_and_runs_forward,
        yolo26m_cls_matches_ultralytics_golden_tensors,
        yolo26m_cls_measures_single_inference_latency,
        yolo26m_cls_measures_single_inference_latency_gpu,
        yolo26m_cls_matches_ultralytics_end_to_end,
    );
    parity::model_tests!(
        "yolo26l-cls",
        Yolo26ClsLConfig,
        parity::classification_tensors,
        yolo26l_cls_imports_official_checkpoint_and_runs_forward,
        yolo26l_cls_matches_ultralytics_golden_tensors,
        yolo26l_cls_measures_single_inference_latency,
        yolo26l_cls_measures_single_inference_latency_gpu,
        yolo26l_cls_matches_ultralytics_end_to_end,
    );
    parity::model_tests!(
        "yolo26x-cls",
        Yolo26ClsXConfig,
        parity::classification_tensors,
        yolo26x_cls_imports_official_checkpoint_and_runs_forward,
        yolo26x_cls_matches_ultralytics_golden_tensors,
        yolo26x_cls_measures_single_inference_latency,
        yolo26x_cls_measures_single_inference_latency_gpu,
        yolo26x_cls_matches_ultralytics_end_to_end,
    );
}
