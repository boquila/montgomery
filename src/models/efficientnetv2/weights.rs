use super::EfficientConfig;
use crate::{ModelId, Result};
use burn::tensor::Device;
use burn_store::{
    BurnpackStore, HalfPrecisionAdapter, ModuleSnapshot, PytorchStore, pytorch::PytorchReader,
};
use std::path::Path;

#[derive(serde::Deserialize)]
struct Source {
    architecture: String,
    source: String,
    sha256: String,
    classes: Vec<String>,
}

pub(crate) fn pack(
    config: EfficientConfig,
    id: ModelId,
    input: &Path,
    output: &Path,
    device: &Device,
) -> Result<()> {
    let source: Source = PytorchReader::load_config(input, Some("classifier"))?;
    if source.architecture != id.as_str() {
        return Err(format!("checkpoint is for {}, requested {id}", source.architecture).into());
    }
    if source.classes.is_empty()
        || source.classes.iter().any(|name| name.trim().is_empty())
        || source
            .classes
            .iter()
            .collect::<std::collections::HashSet<_>>()
            .len()
            != source.classes.len()
    {
        return Err("classifier labels must be nonempty and unique".into());
    }
    let mut model = config.init_with_classes(source.classes.len(), device);
    load_state(&mut model, input)?;
    let mut store = BurnpackStore::from_file(output)
        .metadata("montgomery.model", id.as_str())
        .metadata("montgomery.artifact-format", format!("{id}-v1"))
        .metadata("montgomery.task", "classification")
        .metadata("montgomery.precision", "f16")
        .metadata("montgomery.weight-source", source.source)
        .metadata("montgomery.checkpoint-sha256", source.sha256)
        .metadata(
            "montgomery.class-names-json",
            serde_json::to_string(&source.classes)?,
        )
        .metadata(
            "montgomery.input-size-json",
            serde_json::to_string(&[config.input_size(); 2])?,
        )
        .with_to_adapter(HalfPrecisionAdapter::new());
    model.save_into(&mut store)?;
    Ok(())
}

pub(super) fn load_state(model: &mut super::EfficientNet, input: &Path) -> Result<()> {
    let result = model.load_from(
        &mut PytorchStore::from_file(input)
            .with_top_level_key("model")
            .map_indices_contiguous(false),
    )?;
    if !result.missing.is_empty() || !result.unused.is_empty() || !result.errors.is_empty() {
        return Err(format!("invalid EfficientNetV2 checkpoint: {result}").into());
    }
    Ok(())
}
