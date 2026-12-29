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
        .filter(PathFilter::new().with_predicate(crate::artifact::keep_inference_tensor))
        .metadata("montgomery.schema", "onnx-parameter-snapshot-v1")
        .metadata("montgomery.model_id", spec.model_id.as_str())
        .metadata("montgomery.key_map_version", spec.key_map_version);
    for (from, to) in reverse_rules(spec) {
        store = store.with_key_remapping(from, to);
    }

    predictor.model.snapshot().save_snapshot(&mut store)?;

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
        match &predictor.model {
            RuntimeModel::Detection(model) => {
                let (boxes, scores) = model.reference(input);
                save_reference(
                    &DetectReference {
                        boxes: Param::from_tensor(boxes),
                        scores: Param::from_tensor(scores),
                    },
                    &path,
                )?;
            }
            RuntimeModel::Segmentation(model) => {
                let output = model.segment(input);
                save_reference(
                    &SegmentReference {
                        boxes: Param::from_tensor(output.boxes),
                        scores: Param::from_tensor(output.scores),
                        coefficients: Param::from_tensor(output.coefficients),
                        prototypes: Param::from_tensor(output.prototypes),
                    },
                    &path,
                )?;
            }
            RuntimeModel::Classification(model) => {
                let output = model.classify(input);
                save_reference(
                    &ClassifyReference {
                        logits: Param::from_tensor(output.logits),
                        probabilities: Param::from_tensor(output.probs),
                    },
                    &path,
                )?;
            }
            RuntimeModel::Semantic(model) => save_reference(
                &SemanticReference {
                    logits: Param::from_tensor(model.predict_map(input)),
                },
                &path,
            )?,
            RuntimeModel::Depth(model) => save_reference(
                &DepthReference {
                    depth: Param::from_tensor(model.predict_map(input)),
                },
                &path,
            )?,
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
        }
        written.push((case.into(), filename));
    }
    Ok(written)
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
