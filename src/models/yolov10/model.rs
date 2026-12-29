use burn::{
    module::Module,
    tensor::{Device, Tensor},
};

use super::{
    body::{
        Yolov10BodyB, Yolov10BodyBConfig, Yolov10BodyLConfig, Yolov10BodyM, Yolov10BodyMConfig,
        Yolov10BodyN, Yolov10BodyNConfig, Yolov10BodyS, Yolov10BodySConfig, Yolov10BodyX,
        Yolov10BodyXConfig,
    },
    head::{DecodedPredictions, RawPredictions, Yolov10Head, Yolov10HeadConfig},
};

// S uses a large kernel at layer 8. B also changes layer 13, and X changes layer 6.
yolo_models! {
    dual_detect: Yolov10Head(Yolov10HeadConfig) -> DecodedPredictions, crate::COCO_CLASSES.len();
    Yolov10N(Yolov10NConfig) => Yolov10BodyN(Yolov10BodyNConfig) [64, 128, 256];
    Yolov10S(Yolov10SConfig) => Yolov10BodyS(Yolov10BodySConfig) [128, 256, 512];
    Yolov10M(Yolov10MConfig) => Yolov10BodyM(Yolov10BodyMConfig) [192, 384, 576];
    Yolov10B(Yolov10BConfig) => Yolov10BodyB(Yolov10BodyBConfig) [256, 512, 512];
    Yolov10L(Yolov10LConfig) => Yolov10BodyB(Yolov10BodyLConfig) [256, 512, 512];
    Yolov10X(Yolov10XConfig) => Yolov10BodyX(Yolov10BodyXConfig) [320, 640, 640];
}

#[cfg(all(test, feature = "pretrained"))]
mod tests {
    use super::*;
    use crate::models::golden::GoldenFixture;
    use crate::models::ultralytics::parity;
    use crate::models::yolov10::body::Yolov10Features;

    fn assert_parity_tensors(
        features: Yolov10Features,
        head: &Yolov10Head,
        fixture: &GoldenFixture,
    ) {
        let p3 = features.p3.clone();
        let p4 = features.p4.clone();
        let p5 = features.p5.clone();
        let raw = head.forward_raw(Yolov10Features {
            p3: features.p3.clone(),
            p4: features.p4.clone(),
            p5: features.p5.clone(),
        });
        let decoded = head.forward(features);

        fixture.check("body_p3", p3);
        fixture.check("body_p4", p4);
        fixture.check("body_p5", p5);
        fixture.check("raw_boxes", raw.boxes);
        fixture.check("raw_scores", raw.scores);
        fixture.check("decoded_boxes_xyxy", decoded.boxes);
        fixture.check("decoded_scores", decoded.scores);
    }

    parity::model_tests!(
        "yolov10n",
        Yolov10NConfig,
        assert_parity_tensors,
        yolov10n_imports_official_checkpoint_and_runs_forward,
        yolov10n_matches_ultralytics_golden_tensors,
        yolov10n_measures_single_inference_latency,
        yolov10n_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolov10s",
        Yolov10SConfig,
        assert_parity_tensors,
        yolov10s_imports_official_checkpoint_and_runs_forward,
        yolov10s_matches_ultralytics_golden_tensors,
        yolov10s_measures_single_inference_latency,
        yolov10s_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolov10m",
        Yolov10MConfig,
        assert_parity_tensors,
        yolov10m_imports_official_checkpoint_and_runs_forward,
        yolov10m_matches_ultralytics_golden_tensors,
        yolov10m_measures_single_inference_latency,
        yolov10m_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolov10b",
        Yolov10BConfig,
        assert_parity_tensors,
        yolov10b_imports_official_checkpoint_and_runs_forward,
        yolov10b_matches_ultralytics_golden_tensors,
        yolov10b_measures_single_inference_latency,
        yolov10b_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolov10l",
        Yolov10LConfig,
        assert_parity_tensors,
        yolov10l_imports_official_checkpoint_and_runs_forward,
        yolov10l_matches_ultralytics_golden_tensors,
        yolov10l_measures_single_inference_latency,
        yolov10l_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolov10x",
        Yolov10XConfig,
        assert_parity_tensors,
        yolov10x_imports_official_checkpoint_and_runs_forward,
        yolov10x_matches_ultralytics_golden_tensors,
        yolov10x_measures_single_inference_latency,
        yolov10x_measures_single_inference_latency_gpu,
    );
}
