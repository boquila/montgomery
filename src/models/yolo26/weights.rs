//! Versioned metadata and simple names for native YOLO26 artifacts.

pub use crate::models::weights::{artifact_filename, artifact_format, coco_artifact_filename};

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
    use burn_store::{BurnpackStore, HalfPrecisionAdapter, ModuleSnapshot};

    let stride = model.point_stride();
    let result = crate::models::ultralytics::weights::import(model, input.into(), model_id)?;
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
