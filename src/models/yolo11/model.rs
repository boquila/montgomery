use burn::{
    module::Module,
    tensor::{Device, Tensor},
};

use super::{
    body::{
        Yolo11BodyLConfig, Yolo11BodyLarge, Yolo11BodyMConfig, Yolo11BodyNConfig,
        Yolo11BodySConfig, Yolo11BodySmall, Yolo11BodyXConfig,
    },
    head::{DecodedPredictions, RawPredictions, Yolo11Head, Yolo11HeadConfig},
    segment_head::{SegmentOutput, SegmentTrainOutput, Yolo11SegHead, Yolo11SegHeadConfig},
};

// M/L/X use the early C3k chain in the large body.
yolo_models! {
    detect: Yolo11Head(Yolo11HeadConfig) -> DecodedPredictions, crate::COCO_CLASSES.len();
    Yolo11N(Yolo11NConfig) => Yolo11BodySmall(Yolo11BodyNConfig) [64, 128, 256];
    Yolo11S(Yolo11SConfig) => Yolo11BodySmall(Yolo11BodySConfig) [128, 256, 512];
    Yolo11M(Yolo11MConfig) => Yolo11BodyLarge(Yolo11BodyMConfig) [256, 512, 512];
    Yolo11L(Yolo11LConfig) => Yolo11BodyLarge(Yolo11BodyLConfig) [256, 512, 512];
    Yolo11X(Yolo11XConfig) => Yolo11BodyLarge(Yolo11BodyXConfig) [384, 768, 768];
}

yolo_models! {
    segment: Yolo11SegHead(Yolo11SegHeadConfig) -> SegmentOutput, crate::COCO_CLASSES.len();
    Yolo11SegN(Yolo11SegNConfig) => Yolo11BodySmall(Yolo11BodyNConfig) [64, 128, 256, 64];
    Yolo11SegS(Yolo11SegSConfig) => Yolo11BodySmall(Yolo11BodySConfig) [128, 256, 512, 128];
    Yolo11SegM(Yolo11SegMConfig) => Yolo11BodyLarge(Yolo11BodyMConfig) [256, 512, 512, 256];
    Yolo11SegL(Yolo11SegLConfig) => Yolo11BodyLarge(Yolo11BodyLConfig) [256, 512, 512, 256];
    Yolo11SegX(Yolo11SegXConfig) => Yolo11BodyLarge(Yolo11BodyXConfig) [384, 768, 768, 384];
}

#[cfg(all(test, feature = "pretrained"))]
mod tests {
    use super::*;
    use crate::models::golden::GoldenFixture;
    use crate::models::ultralytics::parity;
    use crate::models::yolo11::body::Yolo11Features;

    fn assert_parity_tensors(features: Yolo11Features, head: &Yolo11Head, fixture: &GoldenFixture) {
        let p3 = features.p3.clone();
        let p4 = features.p4.clone();
        let p5 = features.p5.clone();
        let raw = head.forward_raw(Yolo11Features {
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

    fn assert_seg_parity_tensors(
        features: Yolo11Features,
        head: &Yolo11SegHead,
        fixture: &GoldenFixture,
    ) {
        let p3 = features.p3.clone();
        let p4 = features.p4.clone();
        let p5 = features.p5.clone();
        let raw = head.detect.forward_raw(Yolo11Features {
            p3: features.p3.clone(),
            p4: features.p4.clone(),
            p5: features.p5.clone(),
        });
        let output = head.forward(features);

        fixture.check("body_p3", p3);
        fixture.check("body_p4", p4);
        fixture.check("body_p5", p5);
        fixture.check("raw_boxes", raw.boxes);
        fixture.check("raw_scores", raw.scores);
        fixture.check("decoded_boxes_cxcywh", output.boxes);
        fixture.check("decoded_scores", output.scores);
        fixture.check("protos", output.prototypes);
        fixture.check("mask_coeffs", output.coefficients);
    }

    parity::model_tests!(
        "yolo11n",
        Yolo11NConfig,
        assert_parity_tensors,
        yolo11n_imports_official_checkpoint_and_runs_forward,
        yolo11n_matches_ultralytics_golden_tensors,
        yolo11n_measures_single_inference_latency,
        yolo11n_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolo11s",
        Yolo11SConfig,
        assert_parity_tensors,
        yolo11s_imports_official_checkpoint_and_runs_forward,
        yolo11s_matches_ultralytics_golden_tensors,
        yolo11s_measures_single_inference_latency,
        yolo11s_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolo11m",
        Yolo11MConfig,
        assert_parity_tensors,
        yolo11m_imports_official_checkpoint_and_runs_forward,
        yolo11m_matches_ultralytics_golden_tensors,
        yolo11m_measures_single_inference_latency,
        yolo11m_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolo11l",
        Yolo11LConfig,
        assert_parity_tensors,
        yolo11l_imports_official_checkpoint_and_runs_forward,
        yolo11l_matches_ultralytics_golden_tensors,
        yolo11l_measures_single_inference_latency,
        yolo11l_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolo11x",
        Yolo11XConfig,
        assert_parity_tensors,
        yolo11x_imports_official_checkpoint_and_runs_forward,
        yolo11x_matches_ultralytics_golden_tensors,
        yolo11x_measures_single_inference_latency,
        yolo11x_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolo11n-seg",
        Yolo11SegNConfig,
        assert_seg_parity_tensors,
        yolo11n_seg_imports_official_checkpoint_and_runs_forward,
        yolo11n_seg_matches_ultralytics_golden_tensors,
        yolo11n_seg_measures_single_inference_latency,
        yolo11n_seg_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolo11s-seg",
        Yolo11SegSConfig,
        assert_seg_parity_tensors,
        yolo11s_seg_imports_official_checkpoint_and_runs_forward,
        yolo11s_seg_matches_ultralytics_golden_tensors,
        yolo11s_seg_measures_single_inference_latency,
        yolo11s_seg_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolo11m-seg",
        Yolo11SegMConfig,
        assert_seg_parity_tensors,
        yolo11m_seg_imports_official_checkpoint_and_runs_forward,
        yolo11m_seg_matches_ultralytics_golden_tensors,
        yolo11m_seg_measures_single_inference_latency,
        yolo11m_seg_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolo11l-seg",
        Yolo11SegLConfig,
        assert_seg_parity_tensors,
        yolo11l_seg_imports_official_checkpoint_and_runs_forward,
        yolo11l_seg_matches_ultralytics_golden_tensors,
        yolo11l_seg_measures_single_inference_latency,
        yolo11l_seg_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolo11x-seg",
        Yolo11SegXConfig,
        assert_seg_parity_tensors,
        yolo11x_seg_imports_official_checkpoint_and_runs_forward,
        yolo11x_seg_matches_ultralytics_golden_tensors,
        yolo11x_seg_measures_single_inference_latency,
        yolo11x_seg_measures_single_inference_latency_gpu,
    );
}
