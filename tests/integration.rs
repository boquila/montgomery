//! Behavior-level contracts for Montgomery's public library and command-line interfaces.
//!
//! These tests intentionally avoid model internals. Expanding the public model catalog or
//! changing an implementation should generally require edits here only when observable behavior
//! changes.

use std::collections::HashSet;
use std::process::{Command, Output};

use burn::tensor::{Device, Tensor};
use burn_flex::FlexDevice;
use image::{DynamicImage, Rgb};
use montgomery::models::{
    yolo11::{Yolo11ClsNConfig, Yolo11NConfig, Yolo11SegNConfig},
    yolo12::Yolo12NConfig,
    yolo26::{
        Yolo26ClsNConfig, Yolo26DepthNConfig, Yolo26NConfig, Yolo26SegNConfig, Yolo26SemNConfig,
    },
    yolov3_tiny::Yolov3TinyConfig,
    yolov8::{Yolov8ClsNConfig, Yolov8NConfig, Yolov8SegNConfig},
    yolov10::Yolov10NConfig,
    yolox::Yolox,
};
use montgomery::{
    CITYSCAPES_CLASSES, CLASSIFICATION_TOP_K, CLASSIFY_INPUT_SIZE, COCO_CLASSES, DEPTH_INPUT_SIZE,
    DepthMap, Detection, INPUT_SIZE, InstanceMask, Model, ModelId, ModelTask, PredictOptions,
    Prediction, Predictor, SEMANTIC_INPUT_SIZE, SegmentationDetection, SemanticMask, annotate,
    annotate_depth, annotate_segmentation, annotate_semantic, pack_weights_to,
};

fn montgomery(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_montgomery"))
        .args(args)
        .output()
        .expect("Montgomery CLI should start")
}

fn stderr(output: &Output) -> String {
    String::from_utf8_lossy(&output.stderr).into_owned()
}

fn with_model_stack(body: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .name("integration-model-smoke".into())
        .stack_size(64 * 1024 * 1024)
        .spawn(body)
        .expect("model smoke-test worker should start")
        .join()
        .expect("model smoke-test worker should not panic");
}

#[test]
fn point_head_outputs_one_logit_and_two_offsets_at_stride_eight() {
    with_model_stack(|| {
        let device = Device::flex();
        let model = montgomery::models::yolo26::Yolo26NPointConfig.init(&device);
        let output = model.forward(Tensor::zeros([1, 3, 32, 64], &device));
        assert_eq!(output.heatmap.dims(), [1, 1, 4, 8]);
        assert_eq!(output.offsets.dims(), [1, 2, 4, 8]);
    });
}

#[test]
fn detection_families_run_complete_public_graphs() {
    with_model_stack(|| {
        let device = Device::new(FlexDevice);
        let input = Tensor::<4>::zeros([1, 3, 64, 64], &device);

        let yolox = Yolox::yolox_nano(COCO_CLASSES.len(), &device).forward(input.clone());
        assert_eq!(yolox.dims(), [1, 84, 85]);

        let yolov3 = Yolov3TinyConfig.init(&device).forward(input.clone());
        assert_eq!(yolov3.boxes.dims(), [1, 20, 4]);
        assert_eq!(yolov3.scores.dims(), [1, 20, 80]);

        let yolov8 = Yolov8NConfig.init(&device).forward(input.clone());
        assert_eq!(yolov8.boxes.dims(), [1, 84, 4]);
        assert_eq!(yolov8.scores.dims(), [1, 84, 80]);

        let yolov10 = Yolov10NConfig.init(&device).forward(input.clone());
        assert_eq!(yolov10.boxes.dims(), [1, 84, 4]);
        assert_eq!(yolov10.scores.dims(), [1, 84, 80]);

        let yolo11 = Yolo11NConfig.init(&device).forward(input.clone());
        assert_eq!(yolo11.boxes.dims(), [1, 84, 4]);
        assert_eq!(yolo11.scores.dims(), [1, 84, 80]);

        let yolo12 = Yolo12NConfig.init(&device).forward(input.clone());
        assert_eq!(yolo12.boxes.dims(), [1, 84, 4]);
        assert_eq!(yolo12.scores.dims(), [1, 84, 80]);

        let yolo26 = Yolo26NConfig.init(&device).forward(input);
        assert_eq!(yolo26.boxes.dims(), [1, 84, 4]);
        assert_eq!(yolo26.scores.dims(), [1, 84, 80]);
    });
}

#[test]
fn segmentation_families_run_complete_public_graphs() {
    with_model_stack(|| {
        let device = Device::new(FlexDevice);
        let input = Tensor::<4>::zeros([1, 3, 64, 64], &device);

        let yolov8 = Yolov8SegNConfig.init(&device).forward(input.clone());
        assert_eq!(yolov8.boxes.dims(), [1, 84, 4]);
        assert_eq!(yolov8.scores.dims(), [1, 84, 80]);
        assert_eq!(yolov8.coefficients.dims(), [1, 32, 84]);
        assert_eq!(yolov8.prototypes.dims(), [1, 32, 16, 16]);

        let yolo11 = Yolo11SegNConfig.init(&device).forward(input.clone());
        assert_eq!(yolo11.boxes.dims(), [1, 84, 4]);
        assert_eq!(yolo11.scores.dims(), [1, 84, 80]);
        assert_eq!(yolo11.coefficients.dims(), [1, 32, 84]);
        assert_eq!(yolo11.prototypes.dims(), [1, 32, 16, 16]);

        let yolo26 = Yolo26SegNConfig.init(&device).forward(input);
        assert_eq!(yolo26.decoded.boxes.dims(), [1, 84, 4]);
        assert_eq!(yolo26.decoded.scores.dims(), [1, 84, 80]);
        assert_eq!(yolo26.coefficients.dims(), [1, 32, 84]);
        assert_eq!(yolo26.prototypes.dims(), [1, 32, 16, 16]);
    });
}

#[test]
fn semantic_families_run_complete_public_graphs() {
    with_model_stack(|| {
        let device = Device::new(FlexDevice);
        let input = Tensor::<4>::zeros([1, 3, 64, 64], &device);

        // A 64 px input yields stride-8 logits with the 19 Cityscapes classes by default.
        let yolo26 = Yolo26SemNConfig.init(&device).forward(input);
        assert_eq!(yolo26.logits.dims(), [1, CITYSCAPES_CLASSES.len(), 8, 8]);
    });
}

#[test]
fn depth_families_run_complete_public_graphs() {
    with_model_stack(|| {
        let device = Device::new(FlexDevice);
        let input = Tensor::<4>::zeros([1, 3, 64, 64], &device);

        // A 64 px input yields a single-channel stride-4 map; depth is positive by
        // construction (exp of the clamped tower output, scaled by calibration).
        let yolo26 = Yolo26DepthNConfig.init(&device).forward(input);
        assert_eq!(yolo26.depth.dims(), [1, 1, 16, 16]);
    });
}

#[test]
fn classification_families_run_complete_public_graphs() {
    with_model_stack(|| {
        let device = Device::new(FlexDevice);
        let input = Tensor::<4>::zeros([1, 3, 64, 64], &device);

        let yolov8 = Yolov8ClsNConfig.init(&device).forward(input.clone());
        assert_eq!(yolov8.logits.dims(), [1, 1000]);
        assert_eq!(yolov8.probs.dims(), [1, 1000]);

        let yolo11 = Yolo11ClsNConfig.init(&device).forward(input.clone());
        assert_eq!(yolo11.logits.dims(), [1, 1000]);
        assert_eq!(yolo11.probs.dims(), [1, 1000]);

        let yolo26 = Yolo26ClsNConfig.init(&device).forward(input);
        assert_eq!(yolo26.logits.dims(), [1, 1000]);
        assert_eq!(yolo26.probs.dims(), [1, 1000]);
    });
}

#[test]
fn model_ids_preserve_serde_variant_indices_and_names() {
    use montgomery::models::{dinov3::DinoScale, efficientnetv2::EfficientConfig};
    use serde::Deserialize;
    use serde::de::value::{Error, U32Deserializer};

    // Binary variant order predates the public catalog's iteration order.
    for (index, model, name) in [
        (0, ModelId::YoloxNano, "yolox-nano"),
        (6, ModelId::Yolov3TinyU, "yolov3-tiny-u"),
        (73, ModelId::Yolo26NPoint, "yolo26n-point"),
        (77, ModelId::Yolo26XPoint, "yolo26x-point"),
        (
            78,
            ModelId::DinoEmbeddings(DinoScale::Small),
            "dinov3-vits16",
        ),
        (
            97,
            ModelId::DinoPoints(DinoScale::ConvNextLarge),
            "dinov3-convnext-large-point",
        ),
        (
            98,
            ModelId::EfficientNet(EfficientConfig::Small),
            "efficientnetv2-s",
        ),
        (
            102,
            ModelId::EfficientNet(EfficientConfig::SpeciesFull),
            "speciesnet-full",
        ),
    ] {
        assert_eq!(
            ModelId::deserialize(U32Deserializer::<Error>::new(index)).unwrap(),
            model
        );
        assert_eq!(serde_json::to_value(model).unwrap(), name);
    }
    assert_eq!(
        serde_json::from_str::<ModelId>(r#""yolo26-n-point""#).unwrap(),
        ModelId::Yolo26NPoint
    );
}

#[test]
fn model_catalog_is_a_consistent_public_registry() {
    assert_eq!(ModelId::ALL.len(), 103);
    assert_eq!(ModelId::default(), ModelId::YoloxNano);

    let mut canonical_names = HashSet::new();
    for model in ModelId::ALL {
        let name = model.as_str();
        assert!(canonical_names.insert(name), "duplicate model name {name}");
        assert_eq!(name.parse::<ModelId>(), Ok(model), "parse {name}");
        assert_eq!(model.to_string(), name);
        assert_eq!(model.artifact_filename(), format!("{name}.bpk"));

        let encoded = serde_json::to_string(&model).unwrap();
        assert_eq!(serde_json::from_str::<ModelId>(&encoded).unwrap(), model);
        if matches!(model, ModelId::DinoEmbeddings(_) | ModelId::DinoPoints(_)) {
            assert_eq!(serde_json::to_value(model).unwrap(), name);
        }

        let expected_size = if matches!(model, ModelId::DinoEmbeddings(_)) {
            224
        } else if matches!(model, ModelId::DinoPoints(_)) {
            512
        } else if name == "efficientnetv2-s" {
            384
        } else if matches!(model, ModelId::EfficientNet(_)) {
            480
        } else if name.ends_with("-cls") {
            CLASSIFY_INPUT_SIZE
        } else if name.ends_with("-sem") {
            SEMANTIC_INPUT_SIZE
        } else if name.ends_with("-depth") {
            DEPTH_INPUT_SIZE
        } else if matches!(model, ModelId::YoloxNano | ModelId::YoloxTiny) {
            416
        } else {
            INPUT_SIZE
        };
        assert_eq!(
            model.default_input_size(),
            expected_size,
            "input size {name}"
        );
        let expected_task = if matches!(model, ModelId::DinoEmbeddings(_)) {
            ModelTask::Embeddings
        } else if name.ends_with("-point") {
            ModelTask::PointDetection
        } else if name.ends_with("-cls") || matches!(model, ModelId::EfficientNet(_)) {
            ModelTask::Classification
        } else if name.ends_with("-sem") {
            ModelTask::Semantic
        } else if name.ends_with("-depth") {
            ModelTask::Depth
        } else if name.ends_with("-seg") {
            ModelTask::Segmentation
        } else {
            ModelTask::Detection
        };
        assert_eq!(model.task(), expected_task, "task {name}");
    }

    for (alias, model) in [
        ("nano", ModelId::YoloxNano),
        ("yolox_nano", ModelId::YoloxNano),
        ("yolov10-balanced", ModelId::Yolov10B),
        ("yolo11n_seg", ModelId::Yolo11NSeg),
        ("yolov8x_cls", ModelId::Yolov8XCls),
        ("yolo26-xlarge", ModelId::Yolo26X),
        ("yolo26n_sem", ModelId::Yolo26NSem),
        ("yolo26n_depth", ModelId::Yolo26NDepth),
    ] {
        assert_eq!(alias.parse(), Ok(model), "alias {alias}");
    }
    assert!("yolo26".parse::<ModelId>().is_err());

    assert_eq!(COCO_CLASSES.len(), 80);
    assert_eq!(COCO_CLASSES[0], "person");
    assert_eq!(COCO_CLASSES[79], "toothbrush");
    assert_eq!(CITYSCAPES_CLASSES.len(), 19);
    assert_eq!(CITYSCAPES_CLASSES[0], "road");
    assert_eq!(CITYSCAPES_CLASSES[18], "bicycle");
    assert_eq!(CLASSIFICATION_TOP_K, 5);
}

#[test]
fn simple_model_api_has_a_concrete_cpu_default_and_task_aware_results() {
    let error = Model::new("does-not-exist.pth")
        .err()
        .expect("upstream checkpoint suffix should be rejected")
        .to_string();
    assert!(error.contains("native .bpk artifact"), "{error}");

    let detections = Prediction::Detections(Vec::new());
    assert_eq!(detections.detections(), Some([].as_slice()));
    assert!(detections.segmentations().is_none());
    assert!(detections.semantics().is_none());
    assert!(detections.depth().is_none());
    assert!(detections.classifications().is_none());
    assert!(detections.is_empty());

    let points = Prediction::Points(vec![[160.25, 360.5]]);
    assert_eq!(points.points(), Some([[160.25, 360.5]].as_slice()));
    assert_eq!(points.len(), 1);
    assert_eq!(
        serde_json::to_value(&points).unwrap(),
        serde_json::json!({"points":[[160.25,360.5]]})
    );

    let mask = Prediction::Semantics(SemanticMask {
        width: 2,
        height: 1,
        data: vec![0, 3],
    });
    assert_eq!(mask.semantics().unwrap().data, vec![0, 3]);
    assert_eq!(mask.semantics().unwrap().pixels_for_class(0), 1);
    assert_eq!(
        mask.semantics().unwrap().class_histogram(4),
        vec![1, 0, 0, 1]
    );
    assert!(mask.detections().is_none());
    assert!(!mask.is_empty());
}

#[test]
fn classifies_a_hot_dog() {
    let model = Model::new("tests/assets/hot-dog-classifier.bpk").unwrap();
    let prediction = model.inference("tests/assets/hot-dog.jpg").unwrap();
    assert_eq!(
        prediction.classifications().unwrap()[0].class_name,
        "hot_dog"
    );

    // Task entry points reject foreign architectures with a task-specific error before any
    // preprocessing, so a tiny blank image avoids decoding the 12 MP JPEG twice.
    let image = image::DynamicImage::new_rgb8(32, 32);
    let error = model
        .predict_semantic(&image)
        .expect_err("classification model must reject semantic prediction")
        .to_string();
    assert!(
        error.contains("not a semantic-segmentation model"),
        "{error}"
    );
    let error = model
        .predict_depth(&image)
        .expect_err("classification model must reject depth prediction")
        .to_string();
    assert!(error.contains("not a depth-estimation model"), "{error}");
}

#[test]
fn benchmarks_without_a_source() {
    let output = montgomery(&[
        "bench",
        "--model",
        "tests/assets/hot-dog-classifier.bpk",
        "--warmup",
        "0",
        "--runs",
        "1",
        "--json",
    ]);
    assert!(output.status.success(), "{}", stderr(&output));
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["model"], "yolo26n-cls");
    assert!(report["inferences_per_second"].as_f64().unwrap() > 0.0);
}

#[test]
fn benchmark_replays_saved_cases_and_checks_regressions() {
    let path =
        std::env::temp_dir().join(format!("montgomery-{}-benchmark.json", std::process::id()));
    let file = path.to_str().unwrap();
    let first = montgomery(&[
        "bench",
        "--model",
        "tests/assets/hot-dog-classifier.bpk",
        "--warmup",
        "0",
        "--runs",
        "1",
        "--save",
        file,
        "--json",
    ]);
    assert!(first.status.success(), "{}", stderr(&first));
    let mut baseline: serde_json::Value = serde_json::from_slice(&first.stdout).unwrap();
    assert_eq!(
        baseline,
        serde_json::from_slice::<serde_json::Value>(&std::fs::read(&path).unwrap()).unwrap()
    );
    assert_eq!(baseline["rows"][0]["case"]["batch"], 1);
    let conflict = montgomery(&["bench", "--compare", file, "--runs", "3"]);
    assert!(!conflict.status.success());
    // Use an unreachable baseline so this tests exit status independently of host load.
    baseline["rows"][0]["images_per_second"] = serde_json::json!(1e20);
    // A missing artifact must be reported without losing the next result.
    let mut missing = baseline["rows"][0].clone();
    missing["case"]["weights"] = serde_json::json!("tests/assets/missing-benchmark.bpk");
    baseline["rows"].as_array_mut().unwrap().insert(0, missing);
    std::fs::write(&path, serde_json::to_vec(&baseline).unwrap()).unwrap();
    let second = montgomery(&[
        "bench",
        "--compare",
        file,
        "--fail-on-regression",
        "5",
        "--json",
    ]);
    std::fs::remove_file(path).unwrap();
    assert_eq!(second.status.code(), Some(1), "{}", stderr(&second));
    let report: serde_json::Value = serde_json::from_slice(&second.stdout).unwrap();
    let row = &report["rows"][0];
    assert_eq!(report["failures"][0]["case"], baseline["rows"][0]["case"]);
    assert_eq!(row["case"], baseline["rows"][1]["case"]);
    assert!(row["change_percent"].as_f64().unwrap() < -5.0);
    assert!(stderr(&second).contains("throughput fell"));
}

#[test]
fn folder_prediction_writes_one_json_record_per_image() {
    let output = montgomery(&[
        "predict",
        "--model",
        "tests/assets/hot-dog-classifier.bpk",
        "--source",
        "tests/assets",
        "--batch",
        "3",
        "--json",
    ]);
    assert!(output.status.success(), "{}", stderr(&output));
    let stdout = std::str::from_utf8(&output.stdout).unwrap();
    let records: Vec<serde_json::Value> = stdout
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(records.len(), 1);
    let source = std::path::Path::new(records[0]["source"].as_str().unwrap());
    assert_eq!(source.file_name().unwrap(), "hot-dog.jpg");
    assert_eq!(
        records[0]["prediction"]["classes"][0]["class_name"],
        "hot_dog"
    );
}

#[test]
fn prediction_options_enforce_the_public_threshold_contract() {
    for value in [0.0, 0.25, 1.0] {
        assert!(
            PredictOptions {
                confidence: value,
                iou: value,
            }
            .validate()
            .is_ok()
        );
    }

    for value in [f32::NEG_INFINITY, -0.1, 1.1, f32::INFINITY, f32::NAN] {
        assert!(
            PredictOptions {
                confidence: value,
                iou: 0.5,
            }
            .validate()
            .is_err(),
            "confidence {value}"
        );
        assert!(
            PredictOptions {
                confidence: 0.5,
                iou: value,
            }
            .validate()
            .is_err(),
            "IoU {value}"
        );
    }
}

#[test]
fn native_artifact_boundaries_reject_upstream_formats_before_io() {
    for model in ModelId::ALL {
        let error = pack_weights_to(model, "does-not-exist.pt", "target/not-a-burnpack.bin")
            .unwrap_err()
            .to_string();
        assert!(error.contains(".bpk extension"), "{model}: {error}");
    }

    let error = Predictor::from_checkpoint(
        ModelId::YoloxNano,
        "does-not-exist.pth",
        PredictOptions::default(),
    )
    .err()
    .expect("upstream checkpoints must be rejected")
    .to_string();
    assert!(error.contains("native .bpk artifact"), "{error}");

    let error = pack_weights_to(
        ModelId::YoloxNano,
        "upstream.pth",
        "target/rejected-direct-yolox.bpk",
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("tensor-only .pt state"), "{error}");
}

#[test]
fn renderers_preserve_source_geometry_and_public_result_schema() {
    let black = Rgb([0, 0, 0]);
    let source = DynamicImage::new_rgb8(10, 10);
    let box_detection = Detection {
        class_id: 0,
        class_name: "person".into(),
        confidence: 0.9,
        xmin: 2.0,
        ymin: 3.0,
        xmax: 7.0,
        ymax: 8.0,
    };
    let boxed = annotate(&source, std::slice::from_ref(&box_detection)).to_rgb8();
    let class_color = *boxed.get_pixel(2, 3);
    assert_ne!(class_color, black);
    assert_eq!(*boxed.get_pixel(7, 8), class_color);
    assert_eq!(*boxed.get_pixel(4, 5), black);
    assert_eq!(
        *source.to_rgb8().get_pixel(2, 3),
        black,
        "input was mutated"
    );

    let mut coverage = vec![false; 100];
    for y in 1..=3 {
        for x in 1..=3 {
            coverage[y * 10 + x] = true;
        }
    }
    let segmentation = SegmentationDetection {
        class_id: 0,
        class_name: "person".into(),
        confidence: 0.8,
        xmin: 6.0,
        ymin: 6.0,
        xmax: 9.0,
        ymax: 9.0,
        mask: InstanceMask {
            width: 10,
            height: 10,
            data: coverage,
        },
    };
    let segmented = annotate_segmentation(&source, std::slice::from_ref(&segmentation)).to_rgb8();
    assert_eq!(*segmented.get_pixel(1, 1), class_color, "mask boundary");
    assert_eq!(*segmented.get_pixel(2, 2), black, "mask interior");
    assert_eq!(*segmented.get_pixel(6, 6), class_color, "box overlays mask");

    let semantic = SemanticMask {
        width: 10,
        height: 10,
        data: vec![2; 100],
    };
    let overlaid = annotate_semantic(&source, &semantic).to_rgb8();
    assert_eq!(overlaid.dimensions(), (10, 10));
    assert_ne!(*overlaid.get_pixel(5, 5), black, "overlay tints the map");
    assert_eq!(
        *source.to_rgb8().get_pixel(5, 5),
        black,
        "input was mutated"
    );

    let depth = DepthMap {
        width: 10,
        height: 10,
        data: vec![2.5; 100],
    };
    assert_eq!(depth.stats().min, 2.5);
    assert_eq!(depth.stats().max, 2.5);
    assert_eq!(depth.stats().mean, 2.5);
    let rendered = annotate_depth(&depth).to_rgb8();
    assert_eq!(rendered.dimensions(), (10, 10));
    // A flat map renders uniform viridis yellow (min maps to t = 1).
    assert_eq!(*rendered.get_pixel(5, 5), Rgb([253, 231, 37]));
    assert_eq!(
        *source.to_rgb8().get_pixel(5, 5),
        black,
        "input was mutated"
    );

    let json = serde_json::to_value((&box_detection, &segmentation, &semantic, &depth)).unwrap();
    assert_eq!(json[0]["xmin"], 2.0);
    assert_eq!(json[0]["xmax"], 7.0);
    assert_eq!(json[1]["mask"]["width"], 10);
    assert_eq!(json[1]["mask"]["data"].as_array().unwrap().len(), 100);
    assert_eq!(json[2]["width"], 10);
    assert_eq!(json[2]["data"].as_array().unwrap().len(), 100);
    assert_eq!(json[3]["width"], 10);
    assert_eq!(json[3]["data"].as_array().unwrap().len(), 100);
}

#[test]
fn cli_help_exposes_the_supported_workflows_and_coordinate_contract() {
    let output = montgomery(&["--help"]);
    assert!(output.status.success(), "{}", stderr(&output));
    let help = String::from_utf8_lossy(&output.stdout);
    for command in ["predict", "bench", "pack-weights", "export", "train"] {
        assert!(help.contains(command), "missing {command} in:\n{help}");
    }

    let output = montgomery(&["export", "--help"]);
    assert!(output.status.success(), "{}", stderr(&output));
    let help = String::from_utf8_lossy(&output.stdout);
    assert!(help.contains("--model <MODEL.bpk>"), "{help}");
    assert!(help.contains("--format <FORMAT>"), "{help}");
    assert!(help.contains("onnx"), "{help}");

    let output = montgomery(&["predict", "--help"]);
    assert!(output.status.success(), "{}", stderr(&output));
    let help = String::from_utf8_lossy(&output.stdout);
    for contract in ["continuous XYXY pixel edges", "[0, width] x [0, height]"] {
        assert!(help.contains(contract), "missing {contract} in:\n{help}");
    }
    assert!(help.contains("--model <MODEL.bpk>"), "{help}");

    let output = montgomery(&["pack-weights", "--help"]);
    assert!(output.status.success(), "{}", stderr(&output));
    let help = String::from_utf8_lossy(&output.stdout);
    assert!(help.contains("--architecture <ARCHITECTURE>"), "{help}");
    assert!(help.contains("--state <STATE.pt>"), "{help}");
}

#[test]
fn check_gpu_exits_with_failure_when_unavailable() {
    let output = Command::new(env!("CARGO_BIN_EXE_montgomery"))
        .arg("check-gpu")
        .env("CUBECL_WGPU_MAX_TASKS", "invalid")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(stderr(&output).contains("GPU unavailable"));
}

#[test]
fn cli_export_requires_a_supported_format_before_loading_the_model() {
    let output = montgomery(&["export", "--model", "missing.bpk"]);
    assert!(!output.status.success());
    assert!(stderr(&output).contains("--format <FORMAT>"));

    let output = montgomery(&[
        "export",
        "--model",
        "missing.bpk",
        "--format",
        "unsupported",
    ]);
    assert!(!output.status.success());
    let error = stderr(&output);
    assert!(error.contains("invalid value 'unsupported'"), "{error}");
    assert!(error.contains("onnx"), "{error}");
}

#[cfg(feature = "training")]
#[test]
fn training_cli_requires_one_explicit_initialization_mode() {
    let output = montgomery(&["train", "--help"]);
    assert!(output.status.success(), "{}", stderr(&output));
    let help = String::from_utf8_lossy(&output.stdout);
    for selector in [
        "--architecture <ARCHITECTURE>",
        "--model <MODEL.bpk>",
        "--resume <CHECKPOINT>",
    ] {
        assert!(help.contains(selector), "missing {selector} in:\n{help}");
    }

    let output = montgomery(&[
        "train",
        "--architecture",
        "yolo26n",
        "--model",
        "yolo26n.bpk",
        "--data",
        "missing.yaml",
    ]);
    assert!(!output.status.success());
    assert!(stderr(&output).contains("cannot be used with"));

    let output = montgomery(&["train", "--model", "upstream.pt", "--data", "missing.yaml"]);
    assert!(!output.status.success());
    assert!(stderr(&output).contains("native .bpk artifact"));

    let output = montgomery(&["export-checkpoint", "--help"]);
    assert!(output.status.success(), "{}", stderr(&output));
    let help = String::from_utf8_lossy(&output.stdout);
    assert!(help.contains("--checkpoint <CHECKPOINT>"), "{help}");
    assert!(help.contains("--output <OUTPUT>"), "{help}");
}

#[cfg(feature = "training")]
#[test]
fn validation_cli_accepts_burnpack_and_dataset_or_checkpoint() {
    let output = montgomery(&["val", "--help"]);
    assert!(output.status.success(), "{}", stderr(&output));
    let help = String::from_utf8_lossy(&output.stdout);
    for selector in [
        "--checkpoint <CHECKPOINT>",
        "--model <MODEL.bpk>",
        "--data <DATASET.yaml>",
    ] {
        assert!(help.contains(selector), "missing {selector} in:\n{help}");
    }

    let output = montgomery(&["val", "--model", "missing.bpk"]);
    assert!(!output.status.success());
    assert!(stderr(&output).contains("--data <DATASET.yaml>"));

    let output = montgomery(&[
        "val",
        "--checkpoint",
        "missing-checkpoint",
        "--model",
        "missing.bpk",
        "--data",
        "missing.yaml",
    ]);
    assert!(!output.status.success());
    assert!(stderr(&output).contains("cannot be used with"));

    let output = montgomery(&["val", "--model", "upstream.pt", "--data", "missing.yaml"]);
    assert!(!output.status.success());
    assert!(stderr(&output).contains("native .bpk artifact"));

    let output = montgomery(&[
        "val",
        "--model",
        "tests/assets/hot-dog-classifier.bpk",
        "--data",
        "missing.yaml",
    ]);
    assert!(!output.status.success());
    assert!(stderr(&output).contains("cannot open dataset manifest"));
}

#[test]
fn cli_rejects_bad_requests_before_loading_models() {
    let cases: &[(&[&str], &str)] = &[
        (
            &[
                "predict",
                "--source",
                "missing.png",
                "--model",
                "upstream.pth",
            ],
            "native .bpk artifact",
        ),
        (
            &[
                "predict",
                "--source",
                "missing.png",
                "--model",
                "missing.bpk",
                "--confidence",
                "1.1",
            ],
            "confidence threshold must be between 0 and 1",
        ),
        (
            &[
                "pack-weights",
                "--architecture",
                "not-a-model",
                "--state",
                "missing.pt",
            ],
            "unknown model 'not-a-model'",
        ),
    ];

    for (args, expected) in cases {
        let output = montgomery(args);
        assert!(!output.status.success(), "{args:?} unexpectedly succeeded");
        let error = stderr(&output);
        assert!(
            error.contains(expected),
            "{args:?}: expected {expected:?} in {error:?}"
        );
    }
}

#[cfg(not(feature = "gpu"))]
#[test]
fn cli_reports_the_gpu_feature_boundary() {
    let output = montgomery(&[
        "predict",
        "--source",
        "missing.png",
        "--model",
        "missing.bpk",
        "--device",
        "gpu",
    ]);
    assert!(!output.status.success());
    assert!(stderr(&output).contains("requires building Montgomery with the gpu feature"));
}

#[cfg(feature = "training")]
mod augmentation {
    use montgomery::training::{
        TaskKind,
        data::augmentation::{
            AugmentationConfig, AugmentationTrace, TRACE_SCHEMA_VERSION, ULTRALYTICS_SOURCE_COMMIT,
        },
    };

    #[test]
    fn compatibility_metadata_and_trace_schema_are_pinned() {
        let trace = AugmentationTrace::new("synthetic");
        assert_eq!(trace.schema_version, TRACE_SCHEMA_VERSION);
        assert_eq!(trace.source_commit, ULTRALYTICS_SOURCE_COMMIT);
        let encoded = trace.to_json().unwrap();
        assert_eq!(AugmentationTrace::from_json(&encoded).unwrap(), trace);
    }

    #[test]
    fn validation_resolution_has_no_random_training_augmentation() {
        let resolved = AugmentationConfig::default()
            .resolve(TaskKind::Segment, false)
            .unwrap();
        assert_eq!(resolved.config.mosaic, 0.0);
        assert_eq!(resolved.config.copy_paste, 0.0);
        assert_eq!(resolved.config.mixup, 0.0);
        assert_eq!(resolved.config.cutmix, 0.0);
        assert_eq!(resolved.config.fliplr, 0.0);
        assert_eq!(resolved.config.erasing, 0.0);
    }
}
