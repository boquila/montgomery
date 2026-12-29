//! Native Burn implementation of the Ultralytics YOLO11-cls classification family (n/s/m/l/x).
//!
//! The YOLO11-cls graph is identical to YOLO26-cls: the shared backbone truncated at the C2PSA
//! stage plus Ultralytics' `Classify` head, trained on ImageNet-1k at 224 px with plain PyTorch
//! batch-norm defaults. The backbone YAMLs, module graphs, checkpoint key layouts, and batch-norm
//! flavors match (verified against both checkpoints), so this module reuses the shared
//! classification graph from [`crate::models::yolo26::classification`] and declares only the five
//! scale models with their own artifact metadata.

use burn::{
    module::Module,
    tensor::{Device, Tensor},
};

use crate::models::yolo26::classification::{
    ClassificationOutput, ClassifyHead, ClassifyHeadConfig, Yolo26ClassifyBodyLConfig,
    Yolo26ClassifyBodyLarge, Yolo26ClassifyBodyMConfig, Yolo26ClassifyBodyNConfig,
    Yolo26ClassifyBodySConfig, Yolo26ClassifyBodySmall, Yolo26ClassifyBodyXConfig,
};

yolo_models! {
    classify: ClassifyHead(ClassifyHeadConfig) -> ClassificationOutput, crate::models::yolo26::classification::NUM_CLASSES;
    Yolo11ClsN(Yolo11ClsNConfig) => Yolo26ClassifyBodySmall(Yolo26ClassifyBodyNConfig) [256];
    Yolo11ClsS(Yolo11ClsSConfig) => Yolo26ClassifyBodySmall(Yolo26ClassifyBodySConfig) [512];
    Yolo11ClsM(Yolo11ClsMConfig) => Yolo26ClassifyBodyLarge(Yolo26ClassifyBodyMConfig) [512];
    Yolo11ClsL(Yolo11ClsLConfig) => Yolo26ClassifyBodyLarge(Yolo26ClassifyBodyLConfig) [512];
    Yolo11ClsX(Yolo11ClsXConfig) => Yolo26ClassifyBodyLarge(Yolo26ClassifyBodyXConfig) [768];
}

#[cfg(all(test, feature = "pretrained"))]
mod parity_tests {
    use super::*;
    use crate::models::ultralytics::parity;

    parity::model_tests!(
        "yolo11n-cls",
        Yolo11ClsNConfig,
        parity::classification_tensors,
        yolo11n_cls_imports_official_checkpoint_and_runs_forward,
        yolo11n_cls_matches_ultralytics_golden_tensors,
        yolo11n_cls_measures_single_inference_latency,
        yolo11n_cls_measures_single_inference_latency_gpu,
        yolo11n_cls_matches_ultralytics_end_to_end,
    );
    parity::model_tests!(
        "yolo11s-cls",
        Yolo11ClsSConfig,
        parity::classification_tensors,
        yolo11s_cls_imports_official_checkpoint_and_runs_forward,
        yolo11s_cls_matches_ultralytics_golden_tensors,
        yolo11s_cls_measures_single_inference_latency,
        yolo11s_cls_measures_single_inference_latency_gpu,
        yolo11s_cls_matches_ultralytics_end_to_end,
    );
    parity::model_tests!(
        "yolo11m-cls",
        Yolo11ClsMConfig,
        parity::classification_tensors,
        yolo11m_cls_imports_official_checkpoint_and_runs_forward,
        yolo11m_cls_matches_ultralytics_golden_tensors,
        yolo11m_cls_measures_single_inference_latency,
        yolo11m_cls_measures_single_inference_latency_gpu,
        yolo11m_cls_matches_ultralytics_end_to_end,
    );
    parity::model_tests!(
        "yolo11l-cls",
        Yolo11ClsLConfig,
        parity::classification_tensors,
        yolo11l_cls_imports_official_checkpoint_and_runs_forward,
        yolo11l_cls_matches_ultralytics_golden_tensors,
        yolo11l_cls_measures_single_inference_latency,
        yolo11l_cls_measures_single_inference_latency_gpu,
        yolo11l_cls_matches_ultralytics_end_to_end,
    );
    parity::model_tests!(
        "yolo11x-cls",
        Yolo11ClsXConfig,
        parity::classification_tensors,
        yolo11x_cls_imports_official_checkpoint_and_runs_forward,
        yolo11x_cls_matches_ultralytics_golden_tensors,
        yolo11x_cls_measures_single_inference_latency,
        yolo11x_cls_measures_single_inference_latency_gpu,
        yolo11x_cls_matches_ultralytics_end_to_end,
    );
}
