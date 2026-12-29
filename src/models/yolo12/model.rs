use burn::{
    module::Module,
    tensor::{Device, Tensor},
};

use super::body::{
    Yolo12BodyLConfig, Yolo12BodyLarge, Yolo12BodyMConfig, Yolo12BodyNConfig, Yolo12BodySConfig,
    Yolo12BodySmall, Yolo12BodyXConfig,
};
// YOLO12 shares the YOLO11 light DFL head.
use crate::models::yolo11::head::{
    DecodedPredictions, RawPredictions, Yolo11Head, Yolo11HeadConfig,
};

yolo_models! {
    detect: Yolo11Head(Yolo11HeadConfig) -> DecodedPredictions, crate::COCO_CLASSES.len();
    Yolo12N(Yolo12NConfig) => Yolo12BodySmall(Yolo12BodyNConfig) [64, 128, 256];
    Yolo12S(Yolo12SConfig) => Yolo12BodySmall(Yolo12BodySConfig) [128, 256, 512];
    Yolo12M(Yolo12MConfig) => Yolo12BodyLarge(Yolo12BodyMConfig) [256, 512, 512];
    Yolo12L(Yolo12LConfig) => Yolo12BodyLarge(Yolo12BodyLConfig) [256, 512, 512];
    Yolo12X(Yolo12XConfig) => Yolo12BodyLarge(Yolo12BodyXConfig) [384, 768, 768];
}

#[cfg(all(test, feature = "pretrained"))]
mod tests {
    use super::*;
    use crate::models::golden::GoldenFixture;
    use crate::models::ultralytics::parity;

    fn assert_parity_tensors(
        features: crate::models::yolo11::body::Yolo11Features,
        head: &Yolo11Head,
        fixture: &GoldenFixture,
    ) {
        let p3 = features.p3.clone();
        let p4 = features.p4.clone();
        let p5 = features.p5.clone();
        let raw = head.forward_raw(crate::models::yolo11::body::Yolo11Features {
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
        fixture.check("decoded_boxes_cxcywh", decoded.boxes);
        fixture.check("decoded_scores", decoded.scores);
    }

    parity::model_tests!(
        "yolo12n",
        Yolo12NConfig,
        assert_parity_tensors,
        yolo12n_imports_official_checkpoint_and_runs_forward,
        yolo12n_matches_ultralytics_golden_tensors,
        yolo12n_measures_single_inference_latency,
        yolo12n_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolo12s",
        Yolo12SConfig,
        assert_parity_tensors,
        yolo12s_imports_official_checkpoint_and_runs_forward,
        yolo12s_matches_ultralytics_golden_tensors,
        yolo12s_measures_single_inference_latency,
        yolo12s_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolo12m",
        Yolo12MConfig,
        assert_parity_tensors,
        yolo12m_imports_official_checkpoint_and_runs_forward,
        yolo12m_matches_ultralytics_golden_tensors,
        yolo12m_measures_single_inference_latency,
        yolo12m_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolo12l",
        Yolo12LConfig,
        assert_parity_tensors,
        yolo12l_imports_official_checkpoint_and_runs_forward,
        yolo12l_matches_ultralytics_golden_tensors,
        yolo12l_measures_single_inference_latency,
        yolo12l_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolo12x",
        Yolo12XConfig,
        assert_parity_tensors,
        yolo12x_imports_official_checkpoint_and_runs_forward,
        yolo12x_matches_ultralytics_golden_tensors,
        yolo12x_measures_single_inference_latency,
        yolo12x_measures_single_inference_latency_gpu,
    );
}
