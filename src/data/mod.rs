//! Image transforms shared by inference and training.

#[cfg(feature = "pretrained")]
mod imagenet;
mod letterbox;

#[cfg(feature = "training")]
pub mod augmentation;

#[cfg(feature = "pretrained")]
pub use imagenet::CLASSES as IMAGENET_CLASSES;
pub(crate) use letterbox::{LetterboxedImage, classify_transform, embedding_transform};

/// FP32 conversion of RGB bytes. Dividing by 255 matches the training and Flex reference
/// exactly, including values whose rounding differs from multiplying by the reciprocal.
const fn rgb_values(divisor: f32) -> [f32; 256] {
    let mut table = [0.0; 256];
    let mut i = 0;
    while i < table.len() {
        table[i] = i as f32 / divisor;
        i += 1;
    }
    table
}

pub(crate) static UNIT_RGB: [f32; 256] = rgb_values(255.0);
