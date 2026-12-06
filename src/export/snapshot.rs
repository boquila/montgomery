use std::path::Path;

use burn::{
    module::{Module, Param},
    tensor::{Tensor, TensorData},
};
use burn_store::{BurnToPyTorchAdapter, ModuleSnapshot, ModuleStore, PathFilter, SafetensorsStore};
use serde::Serialize;
use sha2::{Digest, Sha256};

use crate::{Predictor, Result, RuntimeModel};

use super::{keymap::reverse_rules, spec::ExportSpec};

#[derive(Module, Debug)]
struct DetectReference {
    boxes: Param<Tensor<3>>,
    scores: Param<Tensor<3>>,
}

#[derive(Module, Debug)]
struct SegmentReference {
    boxes: Param<Tensor<3>>,
    scores: Param<Tensor<3>>,
    coefficients: Param<Tensor<3>>,
    prototypes: Param<Tensor<4>>,
}

#[derive(Module, Debug)]
struct ClassifyReference {
    logits: Param<Tensor<2>>,
    probabilities: Param<Tensor<2>>,
}

#[derive(Module, Debug)]
struct SemanticReference {
    logits: Param<Tensor<4>>,
}

#[derive(Module, Debug)]
struct EmbeddingReference {
    image_embedding: Param<Tensor<2>>,
    patch_embeddings: Param<Tensor<4>>,
}

#[derive(Module, Debug)]
struct PointReference {
    heatmap: Param<Tensor<4>>,
    offsets: Param<Tensor<4>>,
}

#[derive(Module, Debug)]
struct DepthReference {
    depth: Param<Tensor<4>>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TensorAudit {
    pub tensor_count: usize,
    pub scalar_count: usize,
    /// Stable digest over sorted tensor names, dtypes, shapes, and raw values. Unlike the
    /// SafeTensors container hash, this is unaffected by metadata-map serialization order.
    pub content_sha256: String,
    pub tensors: Vec<TensorAuditEntry>,
}

#[derive(Debug, Clone, Serialize)]
pub struct TensorAuditEntry {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: String,
}

pub(crate) fn write_snapshot(
    predictor: &Predictor,
    path: &Path,
    spec: ExportSpec,
) -> Result<TensorAudit> {
    let mut store = SafetensorsStore::from_file(path)
        .with_to_adapter(BurnToPyTorchAdapter)
        .skip_enum_variants(true)
        .filter(PathFilter::new().with_predicate(crate::keep_inference_tensor))
        .metadata("montgomery.schema", "onnx-parameter-snapshot-v1")
        .metadata("montgomery.model_id", spec.model_id.as_str())
        .metadata("montgomery.key_map_version", spec.key_map_version);
    for (from, to) in reverse_rules(spec) {
        store = store.with_key_remapping(from, to);
    }

    macro_rules! save {
        ($model:expr) => {
            $model
                .save_into(&mut store)
                .map_err(|error| format!("snapshot materialization failed: {error}"))?
        };
    }
    match &predictor.model {
        RuntimeModel::EfficientNet(model) => save!(model.as_ref()),
        RuntimeModel::Embeddings(model) => save!(model.as_ref()),
        RuntimeModel::PointDetection(model) => model.save_snapshot(&mut store)?,
        RuntimeModel::Yolox(model) => save!(model.as_ref()),
        RuntimeModel::Yolov3Tiny(model) => save!(model.as_ref()),
        RuntimeModel::Yolov10N(model) => save!(model.as_ref()),
        RuntimeModel::Yolov10S(model) => save!(model.as_ref()),
        RuntimeModel::Yolov10M(model) => save!(model.as_ref()),
        RuntimeModel::Yolov10B(model) => save!(model.as_ref()),
        RuntimeModel::Yolov10L(model) => save!(model.as_ref()),
        RuntimeModel::Yolov10X(model) => save!(model.as_ref()),
        RuntimeModel::Yolo11N(model) => save!(model.as_ref()),
        RuntimeModel::Yolo11S(model) => save!(model.as_ref()),
        RuntimeModel::Yolo11M(model) => save!(model.as_ref()),
        RuntimeModel::Yolo11L(model) => save!(model.as_ref()),
        RuntimeModel::Yolo11X(model) => save!(model.as_ref()),
        RuntimeModel::Yolo11SegN(model) => save!(model.as_ref()),
        RuntimeModel::Yolo11SegS(model) => save!(model.as_ref()),
        RuntimeModel::Yolo11SegM(model) => save!(model.as_ref()),
        RuntimeModel::Yolo11SegL(model) => save!(model.as_ref()),
        RuntimeModel::Yolo11SegX(model) => save!(model.as_ref()),
        RuntimeModel::Yolo11ClsN(model) => save!(model.as_ref()),
        RuntimeModel::Yolo11ClsS(model) => save!(model.as_ref()),
        RuntimeModel::Yolo11ClsM(model) => save!(model.as_ref()),
        RuntimeModel::Yolo11ClsL(model) => save!(model.as_ref()),
        RuntimeModel::Yolo11ClsX(model) => save!(model.as_ref()),
        RuntimeModel::Yolov8N(model) => save!(model.as_ref()),
        RuntimeModel::Yolov8S(model) => save!(model.as_ref()),
        RuntimeModel::Yolov8M(model) => save!(model.as_ref()),
        RuntimeModel::Yolov8L(model) => save!(model.as_ref()),
        RuntimeModel::Yolov8X(model) => save!(model.as_ref()),
        RuntimeModel::Yolov8SegN(model) => save!(model.as_ref()),
        RuntimeModel::Yolov8SegS(model) => save!(model.as_ref()),
        RuntimeModel::Yolov8SegM(model) => save!(model.as_ref()),
        RuntimeModel::Yolov8SegL(model) => save!(model.as_ref()),
        RuntimeModel::Yolov8SegX(model) => save!(model.as_ref()),
        RuntimeModel::Yolov8ClsN(model) => save!(model.as_ref()),
        RuntimeModel::Yolov8ClsS(model) => save!(model.as_ref()),
        RuntimeModel::Yolov8ClsM(model) => save!(model.as_ref()),
        RuntimeModel::Yolov8ClsL(model) => save!(model.as_ref()),
        RuntimeModel::Yolov8ClsX(model) => save!(model.as_ref()),
        RuntimeModel::Yolo12N(model) => save!(model.as_ref()),
        RuntimeModel::Yolo12S(model) => save!(model.as_ref()),
        RuntimeModel::Yolo12M(model) => save!(model.as_ref()),
        RuntimeModel::Yolo12L(model) => save!(model.as_ref()),
        RuntimeModel::Yolo12X(model) => save!(model.as_ref()),
        RuntimeModel::Yolo26N(model) => save!(model.as_ref()),
        RuntimeModel::Yolo26S(model) => save!(model.as_ref()),
        RuntimeModel::Yolo26M(model) => save!(model.as_ref()),
        RuntimeModel::Yolo26L(model) => save!(model.as_ref()),
        RuntimeModel::Yolo26X(model) => save!(model.as_ref()),
        RuntimeModel::Yolo26SegN(model) => save!(model.as_ref()),
        RuntimeModel::Yolo26SegS(model) => save!(model.as_ref()),
        RuntimeModel::Yolo26SegM(model) => save!(model.as_ref()),
        RuntimeModel::Yolo26SegL(model) => save!(model.as_ref()),
        RuntimeModel::Yolo26SegX(model) => save!(model.as_ref()),
        RuntimeModel::Yolo26SemN(model) => save!(model.as_ref()),
        RuntimeModel::Yolo26SemS(model) => save!(model.as_ref()),
        RuntimeModel::Yolo26SemM(model) => save!(model.as_ref()),
        RuntimeModel::Yolo26SemL(model) => save!(model.as_ref()),
        RuntimeModel::Yolo26SemX(model) => save!(model.as_ref()),
        RuntimeModel::Yolo26DepthN(model) => save!(model.as_ref()),
        RuntimeModel::Yolo26DepthS(model) => save!(model.as_ref()),
        RuntimeModel::Yolo26DepthM(model) => save!(model.as_ref()),
        RuntimeModel::Yolo26DepthL(model) => save!(model.as_ref()),
        RuntimeModel::Yolo26DepthX(model) => save!(model.as_ref()),
        RuntimeModel::Yolo26ClsN(model) => save!(model.as_ref()),
        RuntimeModel::Yolo26ClsS(model) => save!(model.as_ref()),
        RuntimeModel::Yolo26ClsM(model) => save!(model.as_ref()),
        RuntimeModel::Yolo26ClsL(model) => save!(model.as_ref()),
        RuntimeModel::Yolo26ClsX(model) => save!(model.as_ref()),
    }

    let mut read_store = SafetensorsStore::from_file(path);
    let tensors = read_store
        .get_all_tensors()
        .map_err(|error| format!("snapshot audit failed: {error}"))?;
    let mut content_digest = Sha256::new();
    for (name, tensor) in tensors.iter() {
        let dtype = format!("{:?}", tensor.dtype()).to_lowercase();
        content_digest.update((name.len() as u64).to_le_bytes());
        content_digest.update(name.as_bytes());
        content_digest.update((dtype.len() as u64).to_le_bytes());
        content_digest.update(dtype.as_bytes());
        content_digest.update((tensor.shape().len() as u64).to_le_bytes());
        for dimension in tensor.shape() {
            content_digest.update((*dimension as u64).to_le_bytes());
        }
        let data = tensor
            .to_data()
            .map_err(|error| format!("snapshot content audit failed for {name}: {error}"))?;
        content_digest.update((data.as_bytes().len() as u64).to_le_bytes());
        content_digest.update(data.as_bytes());
    }
    let entries = tensors
        .iter()
        .map(|(name, tensor)| TensorAuditEntry {
            name: name.clone(),
            shape: tensor.shape().to_vec(),
            dtype: format!("{:?}", tensor.dtype()).to_lowercase(),
        })
        .collect::<Vec<_>>();
    let scalar_count = entries
        .iter()
        .map(|entry| entry.shape.iter().product::<usize>())
        .sum();
    Ok(TensorAudit {
        tensor_count: entries.len(),
        scalar_count,
        content_sha256: format!("{:x}", content_digest.finalize()),
        tensors: entries,
    })
}

#[cfg(test)]
#[test]
fn yolo26_seg_burnpack_exports_unfused_mapped_parameters() {
    std::thread::Builder::new()
        .stack_size(64 * 1024 * 1024)
        .spawn(|| {
            let device = burn::tensor::Device::flex();
            let model_id = crate::ModelId::Yolo26NSeg;
            let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/onnx-tests");
            std::fs::create_dir_all(&directory).unwrap();
            let path = directory.join(format!("yolo26-seg-{}.safetensors", std::process::id()));
            let checkpoint = path.with_extension("bpk");
            crate::models::yolo26::Yolo26SegNConfig
                .init(&device)
                .save_burnpack_weights(&checkpoint)
                .unwrap();
            let predictor = super::load_export_model(model_id, checkpoint.clone()).unwrap();
            let audit = write_snapshot(&predictor, &path, ExportSpec::for_model(model_id)).unwrap();
            drop(predictor);
            std::fs::remove_file(checkpoint).unwrap();
            std::fs::remove_file(path).unwrap();
            // The unfused reference graph owns a bias-free stem conv followed by BatchNorm.
            let has = |name| audit.tensors.iter().any(|tensor| tensor.name == name);
            assert!(has("model.0.conv.weight") && has("model.0.bn.weight"));
            assert!(!has("model.0.conv.bias"));
            assert!(
                audit
                    .tensors
                    .iter()
                    .all(|tensor| tensor.name.starts_with("model."))
            );
            assert!(
                audit
                    .tensors
                    .iter()
                    .any(|tensor| tensor.name == "model.23.one2one_cv4.0.2.weight")
            );
            assert!(
                audit
                    .tensors
                    .iter()
                    .any(|tensor| tensor.name.starts_with("model.23.proto."))
            );
        })
        .unwrap()
        .join()
        .unwrap();
}

/// Run the loaded Burn model on the same deterministic inputs later used by PyTorch and ORT.
/// Outputs use the portable contract and are stored as SafeTensors so parity compares full tensors,
/// not summaries or a second checkpoint loader.
pub(crate) fn write_references(
    predictor: &Predictor,
    directory: &Path,
    input_shape: [usize; 4],
) -> Result<Vec<(String, String)>> {
    let mut written = Vec::new();
    for case in ["zeros", "random-index-hash", "gradient-checkerboard"] {
        let input = reference_input(case, input_shape, &predictor.device);
        let filename = format!("burn-reference-{case}.safetensors");
        let path = directory.join(&filename);
        macro_rules! save_detect {
            ($output:expr) => {{
                let output = $output;
                let module = DetectReference {
                    boxes: Param::from_tensor(output.boxes),
                    scores: Param::from_tensor(output.scores),
                };
                save_reference(&module, &path)?;
            }};
        }
        macro_rules! save_classify {
            ($output:expr) => {{
                let output = $output;
                let module = ClassifyReference {
                    logits: Param::from_tensor(output.logits),
                    probabilities: Param::from_tensor(output.probs),
                };
                save_reference(&module, &path)?;
            }};
        }
        macro_rules! save_semantic {
            ($output:expr) => {{
                let output = $output;
                let module = SemanticReference {
                    logits: Param::from_tensor(output.logits),
                };
                save_reference(&module, &path)?;
            }};
        }
        macro_rules! save_depth {
            ($output:expr) => {{
                let output = $output;
                let module = DepthReference {
                    depth: Param::from_tensor(output.depth),
                };
                save_reference(&module, &path)?;
            }};
        }
        match &predictor.model {
            RuntimeModel::EfficientNet(model) => save_classify!(model.forward(input)),
            RuntimeModel::Embeddings(model) => {
                let (image, patches) = model.forward(input);
                save_reference(
                    &EmbeddingReference {
                        image_embedding: Param::from_tensor(image),
                        patch_embeddings: Param::from_tensor(patches),
                    },
                    &path,
                )?;
            }
            RuntimeModel::PointDetection(model) => {
                let output = model.forward_points(input);
                save_reference(
                    &PointReference {
                        heatmap: Param::from_tensor(output.heatmap),
                        offsets: Param::from_tensor(output.offsets),
                    },
                    &path,
                )?;
            }
            RuntimeModel::Yolox(model) => {
                let output = model.forward(input);
                let [batch, anchors, channels] = output.dims();
                let boxes = output.clone().slice([0..batch, 0..anchors, 0..4]);
                let center = boxes.clone().slice([0..batch, 0..anchors, 0..2]);
                let half = boxes.slice([0..batch, 0..anchors, 2..4]) / 2.0;
                let objectness = output.clone().slice([0..batch, 0..anchors, 4..5]);
                let scores = output.slice([0..batch, 0..anchors, 5..channels]) * objectness;
                let module = DetectReference {
                    boxes: Param::from_tensor(Tensor::cat(
                        vec![center.clone() - half.clone(), center + half],
                        2,
                    )),
                    scores: Param::from_tensor(scores),
                };
                save_reference(&module, &path)?;
            }
            RuntimeModel::Yolov3Tiny(model) => save_detect!(model.forward(input)),
            RuntimeModel::Yolov10N(model) => save_detect!(model.forward(input)),
            RuntimeModel::Yolov10S(model) => save_detect!(model.forward(input)),
            RuntimeModel::Yolov10M(model) => save_detect!(model.forward(input)),
            RuntimeModel::Yolov10B(model) => save_detect!(model.forward(input)),
            RuntimeModel::Yolov10L(model) => save_detect!(model.forward(input)),
            RuntimeModel::Yolov10X(model) => save_detect!(model.forward(input)),
            RuntimeModel::Yolo11N(model) => save_detect!(model.forward(input)),
            RuntimeModel::Yolo11S(model) => save_detect!(model.forward(input)),
            RuntimeModel::Yolo11M(model) => save_detect!(model.forward(input)),
            RuntimeModel::Yolo11L(model) => save_detect!(model.forward(input)),
            RuntimeModel::Yolo11X(model) => save_detect!(model.forward(input)),
            RuntimeModel::Yolov8N(model) => save_detect!(model.forward(input)),
            RuntimeModel::Yolov8S(model) => save_detect!(model.forward(input)),
            RuntimeModel::Yolov8M(model) => save_detect!(model.forward(input)),
            RuntimeModel::Yolov8L(model) => save_detect!(model.forward(input)),
            RuntimeModel::Yolov8X(model) => save_detect!(model.forward(input)),
            RuntimeModel::Yolo12N(model) => save_detect!(model.forward(input)),
            RuntimeModel::Yolo12S(model) => save_detect!(model.forward(input)),
            RuntimeModel::Yolo12M(model) => save_detect!(model.forward(input)),
            RuntimeModel::Yolo12L(model) => save_detect!(model.forward(input)),
            RuntimeModel::Yolo12X(model) => save_detect!(model.forward(input)),
            RuntimeModel::Yolo26N(model) => save_detect!(model.forward(input)),
            RuntimeModel::Yolo26S(model) => save_detect!(model.forward(input)),
            RuntimeModel::Yolo26M(model) => save_detect!(model.forward(input)),
            RuntimeModel::Yolo26L(model) => save_detect!(model.forward(input)),
            RuntimeModel::Yolo26X(model) => save_detect!(model.forward(input)),
            RuntimeModel::Yolo11SegN(model) => {
                let output = model.forward(input);
                save_segment(
                    output.boxes,
                    output.scores,
                    output.coefficients,
                    output.prototypes,
                    &path,
                )?;
            }
            RuntimeModel::Yolo11SegS(model) => {
                let output = model.forward(input);
                save_segment(
                    output.boxes,
                    output.scores,
                    output.coefficients,
                    output.prototypes,
                    &path,
                )?;
            }
            RuntimeModel::Yolo11SegM(model) => {
                let output = model.forward(input);
                save_segment(
                    output.boxes,
                    output.scores,
                    output.coefficients,
                    output.prototypes,
                    &path,
                )?;
            }
            RuntimeModel::Yolo11SegL(model) => {
                let output = model.forward(input);
                save_segment(
                    output.boxes,
                    output.scores,
                    output.coefficients,
                    output.prototypes,
                    &path,
                )?;
            }
            RuntimeModel::Yolo11SegX(model) => {
                let output = model.forward(input);
                save_segment(
                    output.boxes,
                    output.scores,
                    output.coefficients,
                    output.prototypes,
                    &path,
                )?;
            }
            RuntimeModel::Yolov8SegN(model) => {
                let output = model.forward(input);
                save_segment(
                    output.boxes,
                    output.scores,
                    output.coefficients,
                    output.prototypes,
                    &path,
                )?;
            }
            RuntimeModel::Yolov8SegS(model) => {
                let output = model.forward(input);
                save_segment(
                    output.boxes,
                    output.scores,
                    output.coefficients,
                    output.prototypes,
                    &path,
                )?;
            }
            RuntimeModel::Yolov8SegM(model) => {
                let output = model.forward(input);
                save_segment(
                    output.boxes,
                    output.scores,
                    output.coefficients,
                    output.prototypes,
                    &path,
                )?;
            }
            RuntimeModel::Yolov8SegL(model) => {
                let output = model.forward(input);
                save_segment(
                    output.boxes,
                    output.scores,
                    output.coefficients,
                    output.prototypes,
                    &path,
                )?;
            }
            RuntimeModel::Yolov8SegX(model) => {
                let output = model.forward(input);
                save_segment(
                    output.boxes,
                    output.scores,
                    output.coefficients,
                    output.prototypes,
                    &path,
                )?;
            }
            RuntimeModel::Yolo26SegN(model) => {
                let output = model.forward(input);
                save_segment(
                    output.decoded.boxes,
                    output.decoded.scores,
                    output.coefficients,
                    output.prototypes,
                    &path,
                )?;
            }
            RuntimeModel::Yolo26SegS(model) => {
                let output = model.forward(input);
                save_segment(
                    output.decoded.boxes,
                    output.decoded.scores,
                    output.coefficients,
                    output.prototypes,
                    &path,
                )?;
            }
            RuntimeModel::Yolo26SegM(model) => {
                let output = model.forward(input);
                save_segment(
                    output.decoded.boxes,
                    output.decoded.scores,
                    output.coefficients,
                    output.prototypes,
                    &path,
                )?;
            }
            RuntimeModel::Yolo26SegL(model) => {
                let output = model.forward(input);
                save_segment(
                    output.decoded.boxes,
                    output.decoded.scores,
                    output.coefficients,
                    output.prototypes,
                    &path,
                )?;
            }
            RuntimeModel::Yolo26SegX(model) => {
                let output = model.forward(input);
                save_segment(
                    output.decoded.boxes,
                    output.decoded.scores,
                    output.coefficients,
                    output.prototypes,
                    &path,
                )?;
            }
            RuntimeModel::Yolo26SemN(model) => save_semantic!(model.forward(input)),
            RuntimeModel::Yolo26SemS(model) => save_semantic!(model.forward(input)),
            RuntimeModel::Yolo26SemM(model) => save_semantic!(model.forward(input)),
            RuntimeModel::Yolo26SemL(model) => save_semantic!(model.forward(input)),
            RuntimeModel::Yolo26SemX(model) => save_semantic!(model.forward(input)),
            RuntimeModel::Yolo26DepthN(model) => save_depth!(model.forward(input)),
            RuntimeModel::Yolo26DepthS(model) => save_depth!(model.forward(input)),
            RuntimeModel::Yolo26DepthM(model) => save_depth!(model.forward(input)),
            RuntimeModel::Yolo26DepthL(model) => save_depth!(model.forward(input)),
            RuntimeModel::Yolo26DepthX(model) => save_depth!(model.forward(input)),
            RuntimeModel::Yolo11ClsN(model) => save_classify!(model.forward(input)),
            RuntimeModel::Yolo11ClsS(model) => save_classify!(model.forward(input)),
            RuntimeModel::Yolo11ClsM(model) => save_classify!(model.forward(input)),
            RuntimeModel::Yolo11ClsL(model) => save_classify!(model.forward(input)),
            RuntimeModel::Yolo11ClsX(model) => save_classify!(model.forward(input)),
            RuntimeModel::Yolov8ClsN(model) => save_classify!(model.forward(input)),
            RuntimeModel::Yolov8ClsS(model) => save_classify!(model.forward(input)),
            RuntimeModel::Yolov8ClsM(model) => save_classify!(model.forward(input)),
            RuntimeModel::Yolov8ClsL(model) => save_classify!(model.forward(input)),
            RuntimeModel::Yolov8ClsX(model) => save_classify!(model.forward(input)),
            RuntimeModel::Yolo26ClsN(model) => save_classify!(model.forward(input)),
            RuntimeModel::Yolo26ClsS(model) => save_classify!(model.forward(input)),
            RuntimeModel::Yolo26ClsM(model) => save_classify!(model.forward(input)),
            RuntimeModel::Yolo26ClsL(model) => save_classify!(model.forward(input)),
            RuntimeModel::Yolo26ClsX(model) => save_classify!(model.forward(input)),
        }
        written.push((case.into(), filename));
    }
    Ok(written)
}

fn save_segment(
    boxes: Tensor<3>,
    scores: Tensor<3>,
    coefficients: Tensor<3>,
    prototypes: Tensor<4>,
    path: &Path,
) -> Result<()> {
    let module = SegmentReference {
        boxes: Param::from_tensor(boxes),
        scores: Param::from_tensor(scores),
        coefficients: Param::from_tensor(coefficients),
        prototypes: Param::from_tensor(prototypes),
    };
    save_reference(&module, path)
}

fn save_reference<M: Module + ModuleSnapshot>(module: &M, path: &Path) -> Result<()> {
    let mut store =
        SafetensorsStore::from_file(path).metadata("montgomery.schema", "onnx-burn-reference-v1");
    module
        .save_into(&mut store)
        .map_err(|error| format!("Burn reference serialization failed: {error}").into())
}

fn reference_input(case: &str, shape: [usize; 4], device: &burn::tensor::Device) -> Tensor<4> {
    let [batch, channels, height, width] = shape;
    let count = batch * channels * height * width;
    let mut values = Vec::with_capacity(count);
    for index in 0..count {
        let value = match case {
            "zeros" => 0.0,
            "random-index-hash" => {
                let hashed = (index as u64)
                    .wrapping_mul(1_103_515_245)
                    .wrapping_add(12_345)
                    & 0x00ff_ffff;
                hashed as f32 / 16_777_215.0
            }
            "gradient-checkerboard" => {
                let pixel = index % (height * width);
                let channel = (index / (height * width)) % channels;
                let y = pixel / width;
                let x = pixel % width;
                match channel {
                    0 => x as f32 / width.saturating_sub(1).max(1) as f32,
                    1 => y as f32 / height.saturating_sub(1).max(1) as f32,
                    _ => ((x / 16 + y / 16) % 2) as f32,
                }
            }
            _ => unreachable!(),
        };
        values.push(value);
    }
    Tensor::from_data(TensorData::new(values, shape), device)
}
