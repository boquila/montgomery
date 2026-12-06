use crate::{ModelId, PointPackOptions, Result};
use burn::module::Module;
use burn_store::{BurnpackStore, HalfPrecisionAdapter, ModuleSnapshot, PytorchStore};
use std::path::Path;

pub(crate) fn pack<M: Module>(
    model: &mut M,
    id: ModelId,
    input: &Path,
    output: &Path,
    point: Option<PointPackOptions>,
) -> Result<()> {
    let result =
        model.load_from(&mut PytorchStore::from_file(input).with_top_level_key("model"))?;
    if !result.missing.is_empty() || !result.errors.is_empty() || !result.unused.is_empty() {
        return Err(format!("invalid {id} tensor state: {result}").into());
    }
    let mut store = BurnpackStore::from_file(output)
        .metadata("montgomery.model", id.as_str())
        .metadata("montgomery.artifact-format", format!("{id}-v1"))
        .metadata("montgomery.precision", "f16")
        .metadata("montgomery.encoder-license", "DINOv3 License")
        .with_to_adapter(HalfPrecisionAdapter::new());
    if let Some(point) = point {
        store = store
            .metadata("montgomery.task", "point-detect")
            .metadata("montgomery.point-stride", point.stride.pixels().to_string())
            .metadata("montgomery.class-names-json", r#"["point"]"#)
            .metadata(
                "montgomery.input-size-json",
                serde_json::to_string(&[point.input_size; 2])?,
            );
    } else {
        store = store.metadata("montgomery.task", "embeddings");
    }
    model.save_into(&mut store)?;
    Ok(())
}
