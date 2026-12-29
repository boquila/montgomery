//! Native Burn implementation of the Ultralytics YOLOv8-cls classification family (n/s/m/l/x).
//!
//! The classification graph differs structurally from YOLO26-cls/YOLO11-cls: the backbone is the
//! YOLOv8 C2f chain (layers 0-8) with **no** C2PSA stage and **no** SPPF, and Ultralytics'
//! `Classify` head sits at `model.9` (1x1 Conv to 1280 channels, global average pooling, one
//! linear layer to 1000 ImageNet classes). The scale rows differ too: every scale keeps
//! `max_channels` at 1024 and the n/s depth gain is 0.33 (not 0.50), so the m/l/x cap rule that
//! shapes the 26/11 classify bodies does not apply here.
//!
//! Like every Ultralytics classify-task checkpoint, the batch norms carry plain PyTorch defaults
//! (eps 1e-5, momentum 0.1) — see the BnFlavor invariant in AGENTS.md. The `Classify` head module
//! itself is shared with the YOLO26-cls family ([`crate::models::yolo26::classification`]).

use burn::{
    module::Module,
    tensor::{Device, Tensor},
};

use super::blocks::{BnFlavor, C2f, C2fConfig, Conv, ConvConfig};
use crate::models::yolo26::classification::{
    ClassificationOutput, ClassifyHead, ClassifyHeadConfig,
};

/// Every Conv in the official YOLOv8-cls checkpoints carries plain PyTorch BatchNorm defaults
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

/// YOLOv8-cls backbone (layers 0-8): a pure C2f chain with PyTorch batch-norm flavor.
#[derive(Module, Debug)]
pub struct Yolov8ClassifyBody {
    model_0: Conv,
    model_1: Conv,
    model_2: C2f,
    model_3: Conv,
    model_4: C2f,
    model_5: Conv,
    model_6: C2f,
    model_7: Conv,
    model_8: C2f,
}

fold_children!(Yolov8ClassifyBody => [model_0, model_1, model_2, model_3, model_4, model_5, model_6, model_7, model_8]);

impl Yolov8ClassifyBody {
    pub fn forward(&self, input: Tensor<4>) -> Tensor<4> {
        let x = self.model_0.forward(input);
        let x = self.model_1.forward(x);
        let x = self.model_2.forward(x);
        let x = self.model_3.forward(x);
        let x = self.model_4.forward(x);
        let x = self.model_5.forward(x);
        let x = self.model_6.forward(x);
        let x = self.model_7.forward(x);
        self.model_8.forward(x)
    }
}

/// Shared backbone construction table: stem/chain widths and the depth-scaled C2f repeats.
#[derive(Debug)]
pub struct Yolov8ClassifyBodyConfig {
    widths: [usize; 9],
    repeats: [usize; 4],
}

impl Yolov8ClassifyBodyConfig {
    fn init(&self, device: &Device) -> Yolov8ClassifyBody {
        let [w0, w1, w2, w3, w4, w5, w6, w7, w8] = self.widths;
        let [r2, r4, r6, r8] = self.repeats;
        Yolov8ClassifyBody {
            model_0: conv_cfg(3, w0, 3, 2).init(device),
            model_1: conv_cfg(w0, w1, 3, 2).init(device),
            model_2: C2fConfig::new(w1, w2, r2, true)
                .with_bn_flavor(BnFlavor::Pytorch)
                .init(device),
            model_3: conv_cfg(w2, w3, 3, 2).init(device),
            model_4: C2fConfig::new(w3, w4, r4, true)
                .with_bn_flavor(BnFlavor::Pytorch)
                .init(device),
            model_5: conv_cfg(w4, w5, 3, 2).init(device),
            model_6: C2fConfig::new(w5, w6, r6, true)
                .with_bn_flavor(BnFlavor::Pytorch)
                .init(device),
            model_7: conv_cfg(w6, w7, 3, 2).init(device),
            model_8: C2fConfig::new(w7, w8, r8, true)
                .with_bn_flavor(BnFlavor::Pytorch)
                .init(device),
        }
    }
}

#[derive(Debug, Default)]
pub struct Yolov8ClassifyBodyNConfig;

impl Yolov8ClassifyBodyNConfig {
    fn init(&self, device: &Device) -> Yolov8ClassifyBody {
        Yolov8ClassifyBodyConfig {
            widths: [16, 32, 32, 64, 64, 128, 128, 256, 256],
            repeats: [1, 2, 2, 1],
        }
        .init(device)
    }
}

#[derive(Debug, Default)]
pub struct Yolov8ClassifyBodySConfig;

impl Yolov8ClassifyBodySConfig {
    fn init(&self, device: &Device) -> Yolov8ClassifyBody {
        Yolov8ClassifyBodyConfig {
            widths: [32, 64, 64, 128, 128, 256, 256, 512, 512],
            repeats: [1, 2, 2, 1],
        }
        .init(device)
    }
}

#[derive(Debug, Default)]
pub struct Yolov8ClassifyBodyMConfig;

impl Yolov8ClassifyBodyMConfig {
    fn init(&self, device: &Device) -> Yolov8ClassifyBody {
        Yolov8ClassifyBodyConfig {
            widths: [48, 96, 96, 192, 192, 384, 384, 768, 768],
            repeats: [2, 4, 4, 2],
        }
        .init(device)
    }
}

#[derive(Debug, Default)]
pub struct Yolov8ClassifyBodyLConfig;

impl Yolov8ClassifyBodyLConfig {
    fn init(&self, device: &Device) -> Yolov8ClassifyBody {
        Yolov8ClassifyBodyConfig {
            widths: [64, 128, 128, 256, 256, 512, 512, 1024, 1024],
            repeats: [3, 6, 6, 3],
        }
        .init(device)
    }
}

#[derive(Debug, Default)]
pub struct Yolov8ClassifyBodyXConfig;

impl Yolov8ClassifyBodyXConfig {
    fn init(&self, device: &Device) -> Yolov8ClassifyBody {
        Yolov8ClassifyBodyConfig {
            widths: [80, 160, 160, 320, 320, 640, 640, 1280, 1280],
            repeats: [3, 6, 6, 3],
        }
        .init(device)
    }
}

yolo_models! {
    classify: ClassifyHead(ClassifyHeadConfig) -> ClassificationOutput, crate::models::yolo26::classification::NUM_CLASSES;
    Yolov8ClsN(Yolov8ClsNConfig) => Yolov8ClassifyBody(Yolov8ClassifyBodyNConfig) [256];
    Yolov8ClsS(Yolov8ClsSConfig) => Yolov8ClassifyBody(Yolov8ClassifyBodySConfig) [512];
    Yolov8ClsM(Yolov8ClsMConfig) => Yolov8ClassifyBody(Yolov8ClassifyBodyMConfig) [768];
    Yolov8ClsL(Yolov8ClsLConfig) => Yolov8ClassifyBody(Yolov8ClassifyBodyLConfig) [1024];
    Yolov8ClsX(Yolov8ClsXConfig) => Yolov8ClassifyBody(Yolov8ClassifyBodyXConfig) [1280];
}

#[cfg(all(test, feature = "pretrained"))]
mod tests {
    use super::*;
    use crate::models::ultralytics::parity;

    parity::model_tests!(
        "yolov8n-cls",
        Yolov8ClsNConfig,
        parity::classification_tensors,
        yolov8n_cls_imports_official_checkpoint_and_runs_forward,
        yolov8n_cls_matches_ultralytics_golden_tensors,
        yolov8n_cls_measures_single_inference_latency,
        yolov8n_cls_measures_single_inference_latency_gpu,
        yolov8n_cls_matches_ultralytics_end_to_end,
    );
    parity::model_tests!(
        "yolov8s-cls",
        Yolov8ClsSConfig,
        parity::classification_tensors,
        yolov8s_cls_imports_official_checkpoint_and_runs_forward,
        yolov8s_cls_matches_ultralytics_golden_tensors,
        yolov8s_cls_measures_single_inference_latency,
        yolov8s_cls_measures_single_inference_latency_gpu,
        yolov8s_cls_matches_ultralytics_end_to_end,
    );
    parity::model_tests!(
        "yolov8m-cls",
        Yolov8ClsMConfig,
        parity::classification_tensors,
        yolov8m_cls_imports_official_checkpoint_and_runs_forward,
        yolov8m_cls_matches_ultralytics_golden_tensors,
        yolov8m_cls_measures_single_inference_latency,
        yolov8m_cls_measures_single_inference_latency_gpu,
        yolov8m_cls_matches_ultralytics_end_to_end,
    );
    parity::model_tests!(
        "yolov8l-cls",
        Yolov8ClsLConfig,
        parity::classification_tensors,
        yolov8l_cls_imports_official_checkpoint_and_runs_forward,
        yolov8l_cls_matches_ultralytics_golden_tensors,
        yolov8l_cls_measures_single_inference_latency,
        yolov8l_cls_measures_single_inference_latency_gpu,
        yolov8l_cls_matches_ultralytics_end_to_end,
    );
    parity::model_tests!(
        "yolov8x-cls",
        Yolov8ClsXConfig,
        parity::classification_tensors,
        yolov8x_cls_imports_official_checkpoint_and_runs_forward,
        yolov8x_cls_matches_ultralytics_golden_tensors,
        yolov8x_cls_measures_single_inference_latency,
        yolov8x_cls_measures_single_inference_latency_gpu,
        yolov8x_cls_matches_ultralytics_end_to_end,
    );
}
