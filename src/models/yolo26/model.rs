use burn::{
    module::Module,
    tensor::{Device, Tensor},
};

use super::{
    body::{
        Yolo26BodyLConfig, Yolo26BodyLarge, Yolo26BodyMConfig, Yolo26BodyNConfig,
        Yolo26BodySConfig, Yolo26BodySmall, Yolo26BodyXConfig,
    },
    head::{DecodedPredictions, RawPredictions, Yolo26Head, Yolo26HeadConfig},
};

// M/L/X use the early C3k chain in the large body.
yolo_models! {
    dual_detect: Yolo26Head(Yolo26HeadConfig) -> DecodedPredictions, crate::COCO_CLASSES.len();
    Yolo26N(Yolo26NConfig) => Yolo26BodySmall(Yolo26BodyNConfig) [64, 128, 256];
    Yolo26S(Yolo26SConfig) => Yolo26BodySmall(Yolo26BodySConfig) [128, 256, 512];
    Yolo26M(Yolo26MConfig) => Yolo26BodyLarge(Yolo26BodyMConfig) [256, 512, 512];
    Yolo26L(Yolo26LConfig) => Yolo26BodyLarge(Yolo26BodyLConfig) [256, 512, 512];
    Yolo26X(Yolo26XConfig) => Yolo26BodyLarge(Yolo26BodyXConfig) [384, 768, 768];
}

#[cfg(all(test, feature = "pretrained"))]
mod tests {
    use super::*;
    use crate::models::golden::GoldenFixture;
    use crate::models::ultralytics::parity;
    use crate::models::yolo26::body::Yolo26Features;

    fn assert_parity_tensors(features: Yolo26Features, head: &Yolo26Head, fixture: &GoldenFixture) {
        let p3 = features.p3.clone();
        let p4 = features.p4.clone();
        let p5 = features.p5.clone();
        let raw = head.forward_raw(Yolo26Features {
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
        "yolo26n", Yolo26NConfig => Yolo26NPointConfig, assert_parity_tensors,
        yolo26n_imports_official_checkpoint_and_runs_forward,
        yolo26n_matches_ultralytics_golden_tensors,
        yolo26n_measures_single_inference_latency,
        yolo26n_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolo26s", Yolo26SConfig => Yolo26SPointConfig, assert_parity_tensors,
        yolo26s_imports_official_checkpoint_and_runs_forward,
        yolo26s_matches_ultralytics_golden_tensors,
        yolo26s_measures_single_inference_latency,
        yolo26s_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolo26m", Yolo26MConfig => Yolo26MPointConfig, assert_parity_tensors,
        yolo26m_imports_official_checkpoint_and_runs_forward,
        yolo26m_matches_ultralytics_golden_tensors,
        yolo26m_measures_single_inference_latency,
        yolo26m_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolo26l", Yolo26LConfig => Yolo26LPointConfig, assert_parity_tensors,
        yolo26l_imports_official_checkpoint_and_runs_forward,
        yolo26l_matches_ultralytics_golden_tensors,
        yolo26l_measures_single_inference_latency,
        yolo26l_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolo26x", Yolo26XConfig => Yolo26XPointConfig, assert_parity_tensors,
        yolo26x_imports_official_checkpoint_and_runs_forward,
        yolo26x_matches_ultralytics_golden_tensors,
        yolo26x_measures_single_inference_latency,
        yolo26x_measures_single_inference_latency_gpu,
    );
}
