//! Versioned metadata and simple names for native YOLO26 artifacts.

const ARTIFACT_SCHEMA: &str = "v1";

pub fn artifact_format(model: &str) -> String {
    format!("{model}-{ARTIFACT_SCHEMA}")
}

pub fn coco_artifact_filename(model: &str) -> String {
    format!("{model}.bpk")
}

pub fn artifact_filename(model: &str) -> String {
    format!("{model}.bpk")
}

/// Import weights named like the point export graph. The backbone uses the upstream
/// YOLO26 layer indices and the point layers retain their native names.
#[cfg(feature = "pretrained")]
pub(crate) fn pack_point_state<M: burn::module::Module + crate::models::point::PointForward>(
    model: &mut M,
    input: &std::path::Path,
    output: &std::path::Path,
    model_id: crate::ModelId,
    input_size: usize,
) -> crate::Result<()> {
    use burn_store::{BurnpackStore, HalfPrecisionAdapter, ModuleSnapshot, PytorchStore};

    let stride = model.point_stride();
    let mut store = PytorchStore::from_file(input)
        .with_top_level_key("model")
        .with_key_remapping(r"^model\.([0-9]|1[0-6])\.(.+)$", "body.model_$1.$2");
    let result = model.load_from(&mut store)?;
    if !result.errors.is_empty()
        || !result.missing.is_empty()
        || result
            .unused
            .iter()
            .any(|key| !key.ends_with(".num_batches_tracked"))
    {
        return Err(format!(
            "invalid point state for {model_id} at stride {}:\n{result}",
            stride.pixels()
        )
        .into());
    }
    let mut store = BurnpackStore::from_file(output)
        .metadata(
            "montgomery.artifact-format",
            artifact_format(model_id.as_str()),
        )
        .metadata("montgomery.model", model_id.as_str())
        .metadata("montgomery.task", "point-detect")
        .metadata("montgomery.point-stride", stride.pixels().to_string())
        .metadata(
            "montgomery.input-size-json",
            serde_json::to_string(&[input_size; 2])?,
        )
        .metadata("montgomery.class-names-json", "[\"point\"]")
        .metadata("montgomery.precision", "f16")
        .metadata("montgomery.license", "AGPL-3.0")
        .with_to_adapter(HalfPrecisionAdapter::new());
    model.save_into(&mut store)?;
    Ok(())
}
