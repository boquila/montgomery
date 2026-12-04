use super::geometry::BoxXyxy;

/// A labeled box in model-input pixels, shared by both training assigners.
#[derive(Debug, Clone)]
pub struct GroundTruth {
    pub class_id: usize,
    pub bbox: BoxXyxy,
}

pub mod simota;
pub mod tal;
