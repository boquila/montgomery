//! The official Ultralytics conversion path. Trained artifacts carry their own class tables.

use std::path::PathBuf;

use burn::module::Module;
use burn_store::{
    BurnpackStore, HalfPrecisionAdapter, ModuleSnapshot, PytorchStore, PytorchStoreError,
};

use crate::{ModelId, ModelTask};

pub(crate) fn import<M: Module>(
    model: &mut M,
    path: PathBuf,
    id: ModelId,
) -> Result<burn_store::ApplyResult, PytorchStoreError> {
    let mut store = PytorchStore::from_file(path).with_top_level_key("model");
    for (from, to) in super::keys::import_rules(id) {
        store = store.with_key_remapping(from, to);
    }
    model.load_from(&mut store)
}

pub(crate) fn load<M: Module>(model: &mut M, path: PathBuf) -> Result<(), burn_pack::Error> {
    let mut store = BurnpackStore::from_file(path).with_from_adapter(HalfPrecisionAdapter::new());
    model.load_from(&mut store).map(|_| ())
}

pub(crate) fn save<M: Module>(
    model: &M,
    path: PathBuf,
    id: ModelId,
) -> Result<(), burn_pack::Error> {
    let classes = match id.task() {
        ModelTask::Detection | ModelTask::Segmentation => "coco-80",
        ModelTask::Classification => "imagenet-1000",
        ModelTask::Semantic => "cityscapes-19",
        ModelTask::Depth => "depth-1",
        ModelTask::Embeddings | ModelTask::PointDetection => unreachable!("custom artifact format"),
    };
    let mut store = BurnpackStore::from_file(path)
        .metadata(
            "montgomery.artifact-format",
            crate::models::weights::artifact_format(id.as_str()),
        )
        .metadata("montgomery.model", id.as_str())
        .metadata("montgomery.classes", classes)
        .metadata("montgomery.precision", "f16")
        .metadata("montgomery.source", "ultralytics-v8.4")
        .metadata("montgomery.license", "AGPL-3.0")
        .with_to_adapter(HalfPrecisionAdapter::new());
    model.save_into(&mut store)
}
