//! Burnpack metadata, graph loading and conversion from PyTorch states.

use std::{
    io::Read,
    path::{Path, PathBuf},
};

use burn::tensor::Device;
use burn_pack::{HEADER_SIZE, Header, MAX_METADATA_SIZE};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::{
    CITYSCAPES_CLASSES, COCO_CLASSES, ModelId, ModelTask, PointStride, Result,
    catalog::dispatch_model, data::IMAGENET_CLASSES, inference_burnpack, models,
    runtime::RuntimeModel,
};

impl ModelId {
    /// Read the architecture stored in a Montgomery Burnpack.
    pub fn from_burnpack(path: impl AsRef<Path>) -> Result<Self> {
        Ok(ArtifactMetadata::read(path.as_ref())?.model_id)
    }
}

/// A resolved model ID and any overrides recorded by the trainer.
pub(crate) struct ArtifactMetadata {
    pub model_id: ModelId,
    pub point_stride: Option<PointStride>,
    pub class_names: Option<Vec<String>>,
    pub input_size: Option<usize>,
}

impl ArtifactMetadata {
    pub(crate) fn read(path: &Path) -> Result<Self> {
        Self::read_for(path, None)
    }

    pub(crate) fn read_for(path: &Path, requested: Option<ModelId>) -> Result<Self> {
        require_burnpack_path(path)?;
        let mut file = std::fs::File::open(path)?;
        let mut header = [0; HEADER_SIZE];
        file.read_exact(&mut header)?;
        let mut bytes = vec![0; metadata_size(&header)?];
        file.read_exact(&mut bytes)?;
        Self::parse(&bytes, requested)
    }

    pub(crate) fn from_bytes(artifact: &[u8]) -> Result<Self> {
        let size = metadata_size(artifact)?;
        let bytes = artifact
            .get(HEADER_SIZE..HEADER_SIZE + size)
            .ok_or("trained artifact is truncated before its metadata block")?;
        Self::parse(bytes, None)
    }

    pub(crate) fn input_size(&self) -> usize {
        self.input_size
            .unwrap_or_else(|| self.model_id.default_input_size())
    }

    pub(crate) fn into_class_names(self) -> Vec<String> {
        self.class_names.unwrap_or_else(|| {
            let names: &[&str] = match self.model_id.task() {
                ModelTask::Detection | ModelTask::Segmentation => &COCO_CLASSES,
                ModelTask::Classification => &IMAGENET_CLASSES,
                ModelTask::Semantic => &CITYSCAPES_CLASSES,
                ModelTask::Depth => &["depth"],
                ModelTask::PointDetection => &["point"],
                ModelTask::Embeddings => &[],
            };
            names.iter().map(|name| (*name).to_owned()).collect()
        })
    }

    fn parse(metadata_bytes: &[u8], requested: Option<ModelId>) -> Result<Self> {
        #[derive(Deserialize)]
        struct MetadataEnvelope {
            metadata: std::collections::BTreeMap<String, String>,
        }

        let envelope: MetadataEnvelope = ciborium::de::from_reader(metadata_bytes)?;
        let metadata = &envelope.metadata;
        let model_id = metadata
            .get("montgomery.model")
            .map(|encoded| {
                encoded.parse::<ModelId>().map_err(|error| {
                    format!("invalid montgomery.model metadata {encoded:?}: {error}")
                })
            })
            .transpose()?;

        let class_names = metadata
            .get("montgomery.class-names-json")
            .map(|encoded| -> Result<Vec<String>> {
                let names: Vec<String> = serde_json::from_str(encoded)?;
                if names.is_empty()
                    || names.iter().any(|name| name.trim().is_empty())
                    || names
                        .iter()
                        .collect::<std::collections::BTreeSet<_>>()
                        .len()
                        != names.len()
                {
                    return Err("artifact class names must be non-empty and unique".into());
                }
                Ok(names)
            })
            .transpose()?;
        let input_size = metadata
            .get("montgomery.input-size-json")
            .map(|encoded| -> Result<usize> {
                let size: [usize; 2] = serde_json::from_str(encoded)?;
                if size[0] == 0 || size[0] != size[1] {
                    return Err("artifact currently requires a positive square input size".into());
                }
                Ok(size[0])
            })
            .transpose()?;

        if let Some(ModelId::EfficientNet(config)) = model_id {
            if class_names.is_none() {
                return Err("EfficientNetV2 artifact must include its ordered class names".into());
            }
            if config.species() && input_size.is_some_and(|size| size < 32) {
                return Err(
                    "SpeciesNet needs at least 32 pixels for its five stride-two convolutions"
                        .into(),
                );
            }
        }

        let point_stride = metadata
            .get("montgomery.point-stride")
            .map(|s| s.parse::<PointStride>())
            .transpose()?;
        let model_id = match (model_id, requested) {
            (Some(embedded), Some(id)) if embedded != id => {
                return Err(
                    format!("Burnpack architecture is {embedded}, but {id} was requested").into(),
                );
            }
            (Some(id), _) | (None, Some(id)) => id,
            (None, None) => {
                return Err(
                    "Burnpack artifact is missing montgomery.model metadata; repack it or use \
                 Predictor::from_checkpoint with an explicit ModelId"
                        .into(),
                );
            }
        };
        Ok(Self {
            model_id,
            point_stride,
            class_names,
            input_size,
        })
    }
}

fn metadata_size(bytes: &[u8]) -> Result<usize> {
    let header =
        Header::from_bytes(bytes).map_err(|_| "trained artifact is not a Burnpack file")?;
    if header.metadata_size > MAX_METADATA_SIZE {
        return Err("trained artifact metadata exceeds the Burnpack safety limit".into());
    }
    Ok(header.metadata_size as usize)
}

pub(crate) fn require_burnpack_path(path: &Path) -> Result<()> {
    if path.extension().and_then(|value| value.to_str()) != Some("bpk") {
        return Err(
            "Model requires a native .bpk artifact; convert upstream checkpoints with \
             the pack-weights CLI"
                .into(),
        );
    }
    Ok(())
}

/// A model construction-and-load closure handed to the large-stack loader worker.
type ModelLoader = Box<dyn FnOnce(&Device) -> Result<RuntimeModel> + Send>;

/// A deferred Burnpack store construction, so one loader body serves both file-backed
/// (memmapped) and in-memory (WebAssembly) artifacts.
pub(crate) type StoreFactory = Box<dyn FnOnce() -> burn_store::BurnpackStore + Send>;

pub(crate) fn file_store(path: PathBuf) -> StoreFactory {
    Box::new(move || burn_store::BurnpackStore::from_file(path))
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum LoadMode {
    Inference,
    #[cfg(feature = "onnx")]
    Export,
}

/// Native inference artifacts omit the one-to-many heads and the auxiliary mask-training tower.
pub(crate) fn keep_inference_tensor(path: &str, _container: &str) -> bool {
    !path.contains(".o2m_") && !path.starts_with("head.proto.sem_")
}

pub(crate) fn load_burnpack<M: burn::module::Module>(
    mut model: M,
    store: burn_store::BurnpackStore,
) -> Result<M> {
    load_burnpack_into(&mut model, store)?;
    Ok(model)
}

pub(crate) fn load_burnpack_into<M: burn::module::Module>(
    model: &mut M,
    store: burn_store::BurnpackStore,
) -> Result<burn_store::ApplyResult> {
    apply_burnpack(
        model,
        store.with_from_adapter(burn_store::HalfPrecisionAdapter::new()),
    )
}

pub(crate) fn apply_burnpack<M: burn::module::Module>(
    model: &mut M,
    store: burn_store::BurnpackStore,
) -> Result<burn_store::ApplyResult> {
    use burn_store::ModuleSnapshot as _;

    let mut store = store.allow_partial(cfg!(feature = "training"));
    let result = model.load_from(&mut store)?;
    if result
        .missing
        .iter()
        .any(|(path, container)| keep_inference_tensor(path, container))
    {
        return Err(format!("inference artifact is missing model tensors:\n{result}").into());
    }
    Ok(result)
}

/// Build the graph for `model_id` on `device` and load its weights through a deferred Burnpack
/// store.
///
/// On native targets the work runs on a large-stack worker thread; on WebAssembly, where
/// threads are unavailable, it runs directly on the calling stack.
pub(crate) fn run_model_loader(
    model_id: ModelId,
    point_stride: PointStride,
    num_classes: usize,
    factory: StoreFactory,
    device: Device,
    mode: LoadMode,
) -> Result<RuntimeModel> {
    use crate::models::PrepareForInference;

    macro_rules! prepared {
        ($task:ident, |$device:ident| $init:expr) => {
            Box::new(move |$device: &Device| -> Result<RuntimeModel> {
                let model = $init;
                let model = if mode == LoadMode::Inference {
                    inference_burnpack::load(model, factory(), $device, |model| {
                        model.prepare_for_inference(model_id.into())
                    })?
                } else {
                    // ONNX needs the original, unfused graph.
                    load_burnpack(model, factory())?
                };
                Ok(RuntimeModel::$task(Box::new(model)))
            })
        };
    }

    macro_rules! load {
        (Dinov3, Embeddings, $scale:expr) => {
            Box::new(move |device| {
                let model = models::dinov3::DinoEmbeddings::new($scale, device);
                Ok(RuntimeModel::Embeddings(Box::new(load_burnpack(
                    model,
                    factory(),
                )?)))
            })
        };
        (Dinov3, PointDetection, $config:expr) => {
            Box::new(move |device| {
                let model = $config.init_with_stride(point_stride, device);
                Ok(RuntimeModel::PointDetection(Box::new(load_burnpack(
                    model,
                    factory(),
                )?)))
            })
        };
        (Yolox, Detection, $build:expr) => {
            prepared!(Detection, |device| $build(num_classes, device))
        };
        (Yolo26, PointDetection, $config:expr) => {
            prepared!(PointDetection, |device| $config
                .init_with_stride(point_stride, device))
        };
        ($family:ident, $task:ident, $config:expr) => {
            prepared!($task, |device| $config
                .init_with_classes(num_classes, device))
        };
    }

    let loader: ModelLoader = dispatch_model!(model_id, load);
    // Native targets build and load on a dedicated large-stack worker; wasm32 is single-threaded
    // and runs on the calling stack.
    #[cfg(not(target_arch = "wasm32"))]
    let model = {
        let load = move || loader(&device);
        #[cfg(feature = "gpu")]
        let load = {
            let stream = burn_fusion::custom::StreamId::current();
            move || stream.executes(load)
        };
        let worker = std::thread::Builder::new()
            .name("montgomery-model-loader".into())
            .stack_size(64 * 1024 * 1024)
            .spawn(load)?;
        // `join` wraps the loader's own Result, hence the doubled `?`.
        worker
            .join()
            .map_err(|_| format!("{model_id} model loader thread panicked"))??
    };
    #[cfg(target_arch = "wasm32")]
    let model = loader(&device)?;
    Ok(model)
}

pub(crate) fn sha256_file(path: &Path) -> Result<String> {
    let mut digest = Sha256::new();
    std::io::copy(&mut std::fs::File::open(path)?, &mut digest)?;
    Ok(format!("{:x}", digest.finalize()))
}

/// Location, size, and SHA-256 digest of an artifact written by [`pack_weights`].
#[derive(Debug)]
pub struct PackedWeights {
    pub path: PathBuf,
    pub bytes: u64,
    pub sha256: String,
}

/// Convert an imported tensor-only checkpoint state into Montgomery's versioned native Burnpack
/// format. All families use states generated by `tools/export_checkpoint_state.py`. The output is
/// `<model>.bpk` in the current directory and stores half-precision tensors. Existing files are
/// never overwritten.
pub fn pack_weights(model_id: ModelId, input: impl Into<PathBuf>) -> Result<PackedWeights> {
    let output = model_id.artifact_filename();
    pack_weights_to(model_id, input, output)
}

/// Pack weights to an explicit path instead of the conventional `<model>.bpk` filename.
pub fn pack_weights_to(
    model_id: ModelId,
    input: impl Into<PathBuf>,
    output: impl Into<PathBuf>,
) -> Result<PackedWeights> {
    pack_weights_to_with_options(model_id, input, output, None)
}

/// Point model geometry supplied alongside a plain PyTorch state dict.
#[derive(Clone, Copy, Debug)]
pub struct PointPackOptions {
    /// Output heatmap stride used in training.
    pub stride: PointStride,
    /// Square input side used for native preprocessing.
    pub input_size: usize,
}

/// Pack a tensor-only state, supplying the trained output stride for a point head.
/// Strides 8 and 16 have identical weight shapes, so a plain state dict cannot distinguish them.
pub fn pack_weights_to_with_options(
    model_id: ModelId,
    input: impl Into<PathBuf>,
    output: impl Into<PathBuf>,
    point: Option<PointPackOptions>,
) -> Result<PackedWeights> {
    let input = input.into();
    let output = output.into();
    if input.extension().and_then(|value| value.to_str()) != Some("pt") {
        return Err(
            "pack-weights input must be a tensor-only .pt state produced by tools/export_checkpoint_state.py"
                .into(),
        );
    }
    if output.extension().and_then(|value| value.to_str()) != Some("bpk") {
        return Err("native weight artifact output must use the .bpk extension".into());
    }
    if output.exists() {
        return Err(format!(
            "refusing to overwrite existing artifact: {}",
            output.display()
        )
        .into());
    }
    if let Some(parent) = output
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)?;
    }

    match (model_id.task(), point) {
        (ModelTask::PointDetection, None) => {
            return Err(
                "point weight import requires the trained --point-stride (1, 2, 4, 8, or 16)"
                    .into(),
            );
        }
        (ModelTask::PointDetection, Some(options))
            if options.input_size == 0 || !options.input_size.is_multiple_of(32) =>
        {
            return Err("point input size must be a positive multiple of 32".into());
        }
        (ModelTask::PointDetection, Some(_)) | (_, None) => {}
        _ => return Err("--point-stride is only valid for point detection".into()),
    }
    let packed_path = output.clone();
    let worker = std::thread::Builder::new()
        .name("montgomery-weight-packer".into())
        .stack_size(64 * 1024 * 1024)
        .spawn(move || -> Result<()> {
            let device = Device::flex();
            macro_rules! pack {
                (Efficientnetv2, Classification, $config:expr) => {
                    models::efficientnetv2::weights::pack(
                        $config, model_id, &input, &output, &device,
                    )?
                };
                (Dinov3, Embeddings, $scale:expr) => {
                    models::dinov3::weights::pack(
                        &mut models::dinov3::DinoEmbeddings::new($scale, &device),
                        model_id,
                        &input,
                        &output,
                        None,
                    )?
                };
                (Dinov3, PointDetection, $config:expr) => {{
                    let stride = point.expect("validated point options").stride;
                    models::dinov3::weights::pack(
                        &mut $config.init_with_stride(stride, &device),
                        model_id,
                        &input,
                        &output,
                        point,
                    )?;
                }};
                (Yolo26, PointDetection, $config:expr) => {{
                    let options = point.expect("validated point options");
                    models::yolo26::weights::pack_point_state(
                        &mut $config.init_with_stride(options.stride, &device),
                        &input,
                        &output,
                        $config.model_id(),
                        options.input_size,
                    )?;
                }};
                (Yolox, Detection, $build:expr) => {{
                    let mut model = $build(COCO_CLASSES.len(), &device);
                    model.load_pytorch_weights(&input)?;
                    model.save_burnpack_weights(&output, model_id.as_str())?;
                }};
                ($family:ident, $task:ident, $config:expr) => {{
                    let mut model = $config.init(&device);
                    model.load_pytorch_weights(&input)?;
                    model.save_burnpack_weights(&output)?;
                }};
            }
            dispatch_model!(model_id, pack);
            Ok(())
        })?;
    worker
        .join()
        .map_err(|_| "weight packer thread panicked")??;

    let sha256 = sha256_file(&packed_path)?.to_ascii_uppercase();
    Ok(PackedWeights {
        bytes: std::fs::metadata(&packed_path)?.len(),
        path: packed_path,
        sha256,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_and_file_loaders_resolve_the_same_artifact() {
        let file = Path::new("tests/assets/hot-dog-classifier.bpk");
        let bytes = std::fs::read(file).unwrap();
        let disk = ArtifactMetadata::read(file).unwrap();
        let memory = ArtifactMetadata::from_bytes(&bytes).unwrap();
        assert_eq!(disk.model_id, memory.model_id);
        assert_eq!(disk.input_size(), memory.input_size());
        assert_eq!(disk.into_class_names(), memory.into_class_names());
        assert!(ArtifactMetadata::read_for(file, Some(ModelId::YoloxNano)).is_err());
    }

    #[test]
    fn metadata_checks_the_header_and_bounds_before_decoding() {
        let truncated = Header::new(1).into_bytes();
        let oversized = Header::new(MAX_METADATA_SIZE + 1).into_bytes();
        assert!(ArtifactMetadata::from_bytes(&[0; HEADER_SIZE]).is_err());
        assert!(ArtifactMetadata::from_bytes(&truncated[..3]).is_err());
        assert!(ArtifactMetadata::from_bytes(&truncated).is_err());
        assert!(metadata_size(&oversized).is_err());
    }

    #[test]
    fn legacy_burnpacks_require_an_explicit_architecture() {
        let mut bytes = Vec::new();
        ciborium::ser::into_writer(&serde_json::json!({"metadata": {}}), &mut bytes).unwrap();
        assert!(ArtifactMetadata::parse(&bytes, None).is_err());
        let meta = ArtifactMetadata::parse(&bytes, Some(ModelId::Yolo11N)).unwrap();
        assert_eq!(meta.model_id, ModelId::Yolo11N);
        assert_eq!(meta.into_class_names(), COCO_CLASSES);
    }
}
