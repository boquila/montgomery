//! Version and file naming shared by the YOLO families.

/// Versioned identifier embedded in Burnpack metadata.
pub fn artifact_format(model: &str) -> String {
    format!("{model}-v1")
}

/// Conventional filename for a native model.
pub fn artifact_filename(model: &str) -> String {
    format!("{model}.bpk")
}

pub use artifact_filename as coco_artifact_filename;
