use burn::{
    module::Module,
    tensor::{Device, Tensor},
};

use super::{
    body::{
        Yolov8Body, Yolov8BodyLConfig, Yolov8BodyMConfig, Yolov8BodyNConfig, Yolov8BodySConfig,
        Yolov8BodyXConfig,
    },
    head::{DecodedPredictions, RawPredictions, Yolov8Head, Yolov8HeadConfig},
    segmentation::{SegmentTrainOutput, Yolov8SegHead, Yolov8SegHeadConfig},
};

use crate::models::yolo11::SegmentOutput;

// The YOLOv8 head keeps the legacy full-convolution classification towers.
yolo_models! {
    detect: Yolov8Head(Yolov8HeadConfig) -> DecodedPredictions, crate::COCO_CLASSES.len();
    Yolov8N(Yolov8NConfig) => Yolov8Body(Yolov8BodyNConfig) [64, 128, 256];
    Yolov8S(Yolov8SConfig) => Yolov8Body(Yolov8BodySConfig) [128, 256, 512];
    Yolov8M(Yolov8MConfig) => Yolov8Body(Yolov8BodyMConfig) [192, 384, 576];
    Yolov8L(Yolov8LConfig) => Yolov8Body(Yolov8BodyLConfig) [256, 512, 512];
    Yolov8X(Yolov8XConfig) => Yolov8Body(Yolov8BodyXConfig) [320, 640, 640];
}

yolo_models! {
    segment: Yolov8SegHead(Yolov8SegHeadConfig) -> SegmentOutput, crate::COCO_CLASSES.len();
    Yolov8SegN(Yolov8SegNConfig) => Yolov8Body(Yolov8BodyNConfig) [64, 128, 256, 64];
    Yolov8SegS(Yolov8SegSConfig) => Yolov8Body(Yolov8BodySConfig) [128, 256, 512, 128];
    Yolov8SegM(Yolov8SegMConfig) => Yolov8Body(Yolov8BodyMConfig) [192, 384, 576, 192];
    Yolov8SegL(Yolov8SegLConfig) => Yolov8Body(Yolov8BodyLConfig) [256, 512, 512, 256];
    Yolov8SegX(Yolov8SegXConfig) => Yolov8Body(Yolov8BodyXConfig) [320, 640, 640, 320];
}

#[cfg(all(test, feature = "pretrained"))]
mod tests {
    use super::*;
    use crate::models::golden::GoldenFixture;
    use crate::models::ultralytics::parity;
    use crate::models::yolov8::body::Yolov8Features;

    fn assert_parity_tensors(features: Yolov8Features, head: &Yolov8Head, fixture: &GoldenFixture) {
        let p3 = features.p3.clone();
        let p4 = features.p4.clone();
        let p5 = features.p5.clone();
        let raw = head.forward_raw(Yolov8Features {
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
        features: Yolov8Features,
        head: &Yolov8SegHead,
        fixture: &GoldenFixture,
    ) {
        let p3 = features.p3.clone();
        let p4 = features.p4.clone();
        let p5 = features.p5.clone();
        let raw = head.detect.forward_raw(Yolov8Features {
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
        "yolov8n",
        Yolov8NConfig,
        assert_parity_tensors,
        yolov8n_imports_official_checkpoint_and_runs_forward,
        yolov8n_matches_ultralytics_golden_tensors,
        yolov8n_measures_single_inference_latency,
        yolov8n_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolov8s",
        Yolov8SConfig,
        assert_parity_tensors,
        yolov8s_imports_official_checkpoint_and_runs_forward,
        yolov8s_matches_ultralytics_golden_tensors,
        yolov8s_measures_single_inference_latency,
        yolov8s_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolov8m",
        Yolov8MConfig,
        assert_parity_tensors,
        yolov8m_imports_official_checkpoint_and_runs_forward,
        yolov8m_matches_ultralytics_golden_tensors,
        yolov8m_measures_single_inference_latency,
        yolov8m_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolov8l",
        Yolov8LConfig,
        assert_parity_tensors,
        yolov8l_imports_official_checkpoint_and_runs_forward,
        yolov8l_matches_ultralytics_golden_tensors,
        yolov8l_measures_single_inference_latency,
        yolov8l_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolov8x",
        Yolov8XConfig,
        assert_parity_tensors,
        yolov8x_imports_official_checkpoint_and_runs_forward,
        yolov8x_matches_ultralytics_golden_tensors,
        yolov8x_measures_single_inference_latency,
        yolov8x_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolov8n-seg",
        Yolov8SegNConfig,
        assert_seg_parity_tensors,
        yolov8n_seg_imports_official_checkpoint_and_runs_forward,
        yolov8n_seg_matches_ultralytics_golden_tensors,
        yolov8n_seg_measures_single_inference_latency,
        yolov8n_seg_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolov8s-seg",
        Yolov8SegSConfig,
        assert_seg_parity_tensors,
        yolov8s_seg_imports_official_checkpoint_and_runs_forward,
        yolov8s_seg_matches_ultralytics_golden_tensors,
        yolov8s_seg_measures_single_inference_latency,
        yolov8s_seg_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolov8m-seg",
        Yolov8SegMConfig,
        assert_seg_parity_tensors,
        yolov8m_seg_imports_official_checkpoint_and_runs_forward,
        yolov8m_seg_matches_ultralytics_golden_tensors,
        yolov8m_seg_measures_single_inference_latency,
        yolov8m_seg_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolov8l-seg",
        Yolov8SegLConfig,
        assert_seg_parity_tensors,
        yolov8l_seg_imports_official_checkpoint_and_runs_forward,
        yolov8l_seg_matches_ultralytics_golden_tensors,
        yolov8l_seg_measures_single_inference_latency,
        yolov8l_seg_measures_single_inference_latency_gpu,
    );
    parity::model_tests!(
        "yolov8x-seg",
        Yolov8SegXConfig,
        assert_seg_parity_tensors,
        yolov8x_seg_imports_official_checkpoint_and_runs_forward,
        yolov8x_seg_matches_ultralytics_golden_tensors,
        yolov8x_seg_measures_single_inference_latency,
        yolov8x_seg_measures_single_inference_latency_gpu,
    );
}
