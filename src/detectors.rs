//! Detector construction shared by inference, weight packing and training.

// Each scale selects a runtime variant, a class projection for fine-tuning and a
// constructor. Keep the concrete graph type available to each caller's macro.
macro_rules! detectors {
    ($($id:ident => $variant:ident, $projection:ident, $build:expr;)+) => {
        macro_rules! detector_ids {
            () => { $($crate::ModelId::$id)|+ };
        }
        macro_rules! dispatch_detector {
            ($architecture:expr, $run:ident) => {
                match $architecture {
                    $($crate::ModelId::$id => $run!($variant, $projection, $build),)+
                    _ => return Err("model is not a supported detector".into()),
                }
            };
        }
        pub(super) use {detector_ids, dispatch_detector};
    };
}

detectors! {
    YoloxNano => Yolox, Yolox, crate::Yolox::yolox_nano;
    YoloxTiny => Yolox, Yolox, crate::Yolox::yolox_tiny;
    YoloxS => Yolox, Yolox, crate::Yolox::yolox_s;
    YoloxM => Yolox, Yolox, crate::Yolox::yolox_m;
    YoloxL => Yolox, Yolox, crate::Yolox::yolox_l;
    YoloxX => Yolox, Yolox, crate::Yolox::yolox_x;
    Yolov3TinyU => Yolov3Tiny, Yolov3, |nc, device| crate::Yolov3TinyConfig.init_with_classes(nc, device);
    Yolov10N => Yolov10N, Detector, |nc, device| crate::Yolov10NConfig.init_with_classes(nc, device);
    Yolov10S => Yolov10S, Detector, |nc, device| crate::Yolov10SConfig.init_with_classes(nc, device);
    Yolov10M => Yolov10M, Detector, |nc, device| crate::Yolov10MConfig.init_with_classes(nc, device);
    Yolov10B => Yolov10B, Detector, |nc, device| crate::Yolov10BConfig.init_with_classes(nc, device);
    Yolov10L => Yolov10L, Detector, |nc, device| crate::Yolov10LConfig.init_with_classes(nc, device);
    Yolov10X => Yolov10X, Detector, |nc, device| crate::Yolov10XConfig.init_with_classes(nc, device);
    Yolo11N => Yolo11N, Detector, |nc, device| crate::Yolo11NConfig.init_with_classes(nc, device);
    Yolo11S => Yolo11S, Detector, |nc, device| crate::Yolo11SConfig.init_with_classes(nc, device);
    Yolo11M => Yolo11M, Detector, |nc, device| crate::Yolo11MConfig.init_with_classes(nc, device);
    Yolo11L => Yolo11L, Detector, |nc, device| crate::Yolo11LConfig.init_with_classes(nc, device);
    Yolo11X => Yolo11X, Detector, |nc, device| crate::Yolo11XConfig.init_with_classes(nc, device);
    Yolov8N => Yolov8N, Detector, |nc, device| crate::Yolov8NConfig.init_with_classes(nc, device);
    Yolov8S => Yolov8S, Detector, |nc, device| crate::Yolov8SConfig.init_with_classes(nc, device);
    Yolov8M => Yolov8M, Detector, |nc, device| crate::Yolov8MConfig.init_with_classes(nc, device);
    Yolov8L => Yolov8L, Detector, |nc, device| crate::Yolov8LConfig.init_with_classes(nc, device);
    Yolov8X => Yolov8X, Detector, |nc, device| crate::Yolov8XConfig.init_with_classes(nc, device);
    Yolo12N => Yolo12N, Detector, |nc, device| crate::Yolo12NConfig.init_with_classes(nc, device);
    Yolo12S => Yolo12S, Detector, |nc, device| crate::Yolo12SConfig.init_with_classes(nc, device);
    Yolo12M => Yolo12M, Detector, |nc, device| crate::Yolo12MConfig.init_with_classes(nc, device);
    Yolo12L => Yolo12L, Detector, |nc, device| crate::Yolo12LConfig.init_with_classes(nc, device);
    Yolo12X => Yolo12X, Detector, |nc, device| crate::Yolo12XConfig.init_with_classes(nc, device);
    Yolo26N => Yolo26N, Detector, |nc, device| crate::Yolo26NConfig.init_with_classes(nc, device);
    Yolo26S => Yolo26S, Detector, |nc, device| crate::Yolo26SConfig.init_with_classes(nc, device);
    Yolo26M => Yolo26M, Detector, |nc, device| crate::Yolo26MConfig.init_with_classes(nc, device);
    Yolo26L => Yolo26L, Detector, |nc, device| crate::Yolo26LConfig.init_with_classes(nc, device);
    Yolo26X => Yolo26X, Detector, |nc, device| crate::Yolo26XConfig.init_with_classes(nc, device);
}

#[test]
fn detector_dispatch_covers_exactly_the_detection_catalog() {
    for id in crate::ModelId::ALL {
        assert_eq!(
            matches!(id, detector_ids!()),
            id.task() == crate::ModelTask::Detection,
            "{id}"
        );
    }
}
