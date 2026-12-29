//! Computer vision in Rust with [Burn](https://burn.dev).
//!
//! Load a native Burnpack with `Model::new`. Its [`ModelId`] identifies the architecture
//! and scale, and [`ModelId::task`] describes the prediction it produces.
//! Inference and post-processing run in Rust on the Flex CPU backend by default.
//! The `gpu` feature enables WGPU (Vulkan, DX12 or Metal).

extern crate alloc;

// Burn's RecordState derive resolves these symbols through the consuming crate.
#[cfg(feature = "training")]
#[doc(hidden)]
pub use burn::optim::{RecordState, StateSink, StateSource, join_path};

#[cfg(feature = "pretrained")]
mod artifact;
mod catalog;
mod data;
/// Dataset inspection and offline transformations, independent of model execution.
#[cfg(feature = "pretrained")]
pub mod dataset;
#[cfg(all(feature = "gpu", feature = "pretrained", not(target_family = "wasm")))]
mod dense_graph;
#[cfg(feature = "onnx")]
pub mod export;
#[cfg(feature = "pretrained")]
mod inference_burnpack;
mod instance_mask;
pub mod models;
mod postprocess;
mod runtime;
#[cfg(feature = "gpu")]
mod semantic_gpu;
#[cfg(feature = "training")]
pub mod training;

use std::{
    borrow::Cow,
    error::Error,
    path::{Path, PathBuf},
};

#[cfg(feature = "pretrained")]
use crate::artifact::{ArtifactMetadata, LoadMode, StoreFactory, file_store, run_model_loader};
#[cfg(feature = "pretrained")]
pub use crate::artifact::{
    PackedWeights, PointPackOptions, pack_weights, pack_weights_to, pack_weights_to_with_options,
};
use crate::catalog::ModelFamily;
pub use crate::catalog::{ModelId, ModelTask};
use crate::data::{LetterboxedImage, classify_transform};
use crate::models::point::POINT_MAX_DETECTIONS;
pub use crate::models::point::PointStride;
use crate::postprocess::scores::Selection;
use crate::postprocess::{BoundingBox, nms};
use crate::runtime::{Detector, MaskPredictions, RuntimeModel};
use burn::tensor::{Device, ElementConversion, Tensor, TensorData};
use image::{DynamicImage, GrayImage, ImageBuffer, Rgb, RgbImage, RgbaImage};
use serde::{Deserialize, Serialize};

/// The default square input size for the detection and instance-segmentation models, except
/// YOLOX nano/tiny, which use 416 px.
pub const INPUT_SIZE: usize = 640;

/// The square input size used by the YOLOv8/YOLO11/YOLO26-cls classification models
/// (Ultralytics' classify default; the official checkpoints were trained at 224 px).
pub const CLASSIFY_INPUT_SIZE: usize = 224;

/// The square input size used by the YOLO26-sem semantic-segmentation models (Ultralytics'
/// semantic default; the official Cityscapes checkpoints train at 1024 px).
pub const SEMANTIC_INPUT_SIZE: usize = 1024;

/// The square input size used by the YOLO26-depth monocular depth-estimation models
/// (Ultralytics' depth default; the official checkpoints train at 768 px).
pub const DEPTH_INPUT_SIZE: usize = 768;

/// Number of ranked classes returned by [`Predictor::predict_classification`] (Ultralytics'
/// `probs.top5` convention).
pub const CLASSIFICATION_TOP_K: usize = 5;

/// A detected object in the original source-image coordinate space.
///
/// Bounding boxes use unnormalized floating-point `XYXY` pixel coordinates: `(xmin, ymin)` is the
/// top-left corner and `(xmax, ymax)` is the bottom-right corner. The origin is the source image's
/// top-left image corner. Values are continuous box-edge positions clipped to `[0, width]` and
/// `[0, height]`; consequently `xmax == width` or `ymax == height` is valid.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Detection {
    pub class_id: usize,
    pub class_name: String,
    pub confidence: f32,
    /// Left edge in source-image pixels.
    pub xmin: f32,
    /// Top edge in source-image pixels.
    pub ymin: f32,
    /// Right edge in source-image pixels.
    pub xmax: f32,
    /// Bottom edge in source-image pixels.
    pub ymax: f32,
}

/// An instance mask for one detected object, in the original source-image coordinate space.
///
/// `data` is a boolean coverage bitmask over the full source image, row-major with `width`
/// elements per row: `data[y * width + x]` is `true` when source-image pixel `(x, y)` is covered
/// by the object's instance mask. A `Vec<bool>` stores one byte per element, so one mask costs
/// `width * height` bytes (about 0.75 MB per instance for a 1024x768 image); masks exist only for
/// the models and predictor methods that produce them.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct InstanceMask {
    /// Mask (and source image) width in pixels.
    pub width: u32,
    /// Mask (and source image) height in pixels.
    pub height: u32,
    /// Row-major boolean coverage over the source image.
    pub data: Vec<bool>,
}

/// A detected object with its instance segmentation mask, in the original source-image
/// coordinate space.
///
/// The bounding box follows the same contract as [`Detection`]: unnormalized floating-point
/// `XYXY` pixel edges clipped to the source image. The `mask` is boolean coverage over the full
/// source image (see [`InstanceMask`]); pixels are the model's instance-mask prediction binarized
/// with Ultralytics' semantics and mapped through the letterbox geometry exactly like the box
/// edges.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SegmentationDetection {
    pub class_id: usize,
    pub class_name: String,
    pub confidence: f32,
    /// Left edge in source-image pixels.
    pub xmin: f32,
    /// Top edge in source-image pixels.
    pub ymin: f32,
    /// Right edge in source-image pixels.
    pub xmax: f32,
    /// Bottom edge in source-image pixels.
    pub ymax: f32,
    /// Boolean instance coverage over the source image.
    pub mask: InstanceMask,
}

/// One image-classification result for the classification models.
///
/// `confidence` is the softmax probability of `class_id` in the model's class table (ImageNet-1k
/// for the YOLOv8/YOLO11/YOLO26-cls families). The predictor returns the strongest classes in
/// descending order.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Classification {
    pub class_id: usize,
    pub class_name: String,
    pub confidence: f32,
}

/// Square point-prediction crops and overlap measured on the source image, in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PointTiling {
    pub size: u32,
    pub overlap: u32,
}

/// Internal scored peak for filtering and one-to-one validation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct PointDetection {
    x: f32,
    y: f32,
    confidence: f32,
}

/// A dense semantic-segmentation map for one image, in the original source-image coordinate
/// space.
///
/// Unlike [`InstanceMask`] (one boolean mask per detected object), every source-image pixel
/// carries exactly one class id: `data[y * width + x]` is the predicted class of pixel
/// `(x, y)`, argmaxed over the model's class table (Cityscapes-19 for the YOLO26-sem family).
/// There are no boxes, confidences, or per-object structure.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SemanticMask {
    /// Mask (and source image) width in pixels.
    pub width: u32,
    /// Mask (and source image) height in pixels.
    pub height: u32,
    /// Row-major class ids over the source image.
    pub data: Vec<u32>,
}

impl SemanticMask {
    /// Number of pixels predicted as `class_id`.
    pub fn pixels_for_class(&self, class_id: u32) -> u64 {
        self.data.iter().filter(|pixel| **pixel == class_id).count() as u64
    }

    /// Per-class pixel counts for classes `0..num_classes`, in class order.
    pub fn class_histogram(&self, num_classes: usize) -> Vec<u64> {
        let mut histogram = vec![0_u64; num_classes];
        for pixel in &self.data {
            if (*pixel as usize) < num_classes {
                histogram[*pixel as usize] += 1;
            }
        }
        histogram
    }
}

/// A dense monocular depth map for one image, in the original source-image coordinate space.
///
/// Every source-image pixel carries exactly one distance: `data[y * width + x]` is the
/// predicted depth of pixel `(x, y)` in meters. There are no boxes, classes, or confidences.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct DepthMap {
    /// Map (and source image) width in pixels.
    pub width: u32,
    /// Map (and source image) height in pixels.
    pub height: u32,
    /// Row-major depth in meters over the source image.
    pub data: Vec<f32>,
}

impl DepthMap {
    /// Minimum, maximum, and mean depth in meters over the map.
    pub fn stats(&self) -> DepthStats {
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        let mut sum = 0.0_f64;
        for value in &self.data {
            min = min.min(*value);
            max = max.max(*value);
            sum += f64::from(*value);
        }
        let count = self.data.len().max(1) as f64;
        DepthStats {
            min,
            max,
            mean: (sum / count) as f32,
        }
    }
}

/// Summary statistics for a [`DepthMap`], in meters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct DepthStats {
    pub min: f32,
    pub max: f32,
    pub mean: f32,
}

/// Layer-normalized DINOv3 features for one image.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Embeddings {
    pub image_embedding: Vec<f32>,
    /// Patch features in CHW order, with the dimensions alongside the flattened values.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub patch_embeddings: Option<PatchEmbeddings>,
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct PatchEmbeddings {
    pub shape: [usize; 3],
    pub values: Vec<f32>,
}

/// Results from [`Predictor::inference`], selected automatically from the loaded architecture.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Prediction {
    Detections(Vec<Detection>),
    Segmentations(Vec<SegmentationDetection>),
    Semantics(SemanticMask),
    Depth(DepthMap),
    Classifications(Vec<Classification>),
    Points(Vec<[f32; 2]>),
    Embeddings(Embeddings),
}

impl Prediction {
    pub fn embeddings(&self) -> Option<&Embeddings> {
        match self {
            Self::Embeddings(features) => Some(features),
            _ => None,
        }
    }

    pub fn detections(&self) -> Option<&[Detection]> {
        match self {
            Self::Detections(items) => Some(items),
            _ => None,
        }
    }

    /// Detected points, for point-detection models; `None` for every other task.
    pub fn points(&self) -> Option<&[[f32; 2]]> {
        match self {
            Self::Points(items) => Some(items),
            _ => None,
        }
    }

    pub fn segmentations(&self) -> Option<&[SegmentationDetection]> {
        match self {
            Self::Segmentations(items) => Some(items),
            _ => None,
        }
    }

    pub fn semantics(&self) -> Option<&SemanticMask> {
        match self {
            Self::Semantics(mask) => Some(mask),
            _ => None,
        }
    }

    pub fn depth(&self) -> Option<&DepthMap> {
        match self {
            Self::Depth(map) => Some(map),
            _ => None,
        }
    }

    pub fn classifications(&self) -> Option<&[Classification]> {
        match self {
            Self::Classifications(items) => Some(items),
            _ => None,
        }
    }

    /// Item count for list-like results; for [`Prediction::Semantics`] this is the labeled
    /// pixel count and for [`Prediction::Depth`] the mapped pixel count (dense maps have no
    /// object items, so they are empty only for a 0-area image).
    pub fn len(&self) -> usize {
        match self {
            Self::Detections(items) => items.len(),
            Self::Segmentations(items) => items.len(),
            Self::Semantics(mask) => mask.data.len(),
            Self::Depth(map) => map.data.len(),
            Self::Classifications(items) => items.len(),
            Self::Embeddings(_) => 1,
            Self::Points(items) => items.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// An image accepted by [`Predictor::inference`].
///
/// Paths and encoded bytes are decoded once. Borrowing a [`DynamicImage`] avoids copying the
/// source image; passing an owned image buffer transfers its allocation without copying.
pub enum ImageSource<'a> {
    Path(Cow<'a, Path>),
    Image(Cow<'a, DynamicImage>),
    Encoded(Cow<'a, [u8]>),
}

impl<'a> ImageSource<'a> {
    fn decode(self) -> Result<Cow<'a, DynamicImage>> {
        match self {
            Self::Path(path) => Ok(Cow::Owned(image::open(path.as_ref())?)),
            Self::Image(image) => Ok(image),
            Self::Encoded(bytes) => Ok(Cow::Owned(image::load_from_memory(bytes.as_ref())?)),
        }
    }
}

impl<'a> From<&'a DynamicImage> for ImageSource<'a> {
    fn from(image: &'a DynamicImage) -> Self {
        Self::Image(Cow::Borrowed(image))
    }
}

impl From<DynamicImage> for ImageSource<'static> {
    fn from(image: DynamicImage) -> Self {
        Self::Image(Cow::Owned(image))
    }
}

macro_rules! owned_image_source {
    ($image:ty, $variant:ident) => {
        impl From<$image> for ImageSource<'static> {
            fn from(image: $image) -> Self {
                Self::Image(Cow::Owned(DynamicImage::$variant(image)))
            }
        }

        impl<'a> From<&'a $image> for ImageSource<'static> {
            fn from(image: &'a $image) -> Self {
                Self::Image(Cow::Owned(DynamicImage::$variant(image.clone())))
            }
        }
    };
}

owned_image_source!(RgbImage, ImageRgb8);
owned_image_source!(RgbaImage, ImageRgba8);
owned_image_source!(GrayImage, ImageLuma8);

impl<'a> From<&'a Path> for ImageSource<'a> {
    fn from(path: &'a Path) -> Self {
        Self::Path(Cow::Borrowed(path))
    }
}

impl From<PathBuf> for ImageSource<'static> {
    fn from(path: PathBuf) -> Self {
        Self::Path(Cow::Owned(path))
    }
}

impl<'a> From<&'a PathBuf> for ImageSource<'a> {
    fn from(path: &'a PathBuf) -> Self {
        Self::Path(Cow::Borrowed(path.as_path()))
    }
}

impl<'a> From<&'a str> for ImageSource<'a> {
    fn from(path: &'a str) -> Self {
        Self::Path(Cow::Borrowed(Path::new(path)))
    }
}

impl From<String> for ImageSource<'static> {
    fn from(path: String) -> Self {
        Self::Path(Cow::Owned(PathBuf::from(path)))
    }
}

impl<'a> From<&'a [u8]> for ImageSource<'a> {
    fn from(bytes: &'a [u8]) -> Self {
        Self::Encoded(Cow::Borrowed(bytes))
    }
}

impl From<Vec<u8>> for ImageSource<'static> {
    fn from(bytes: Vec<u8>) -> Self {
        Self::Encoded(Cow::Owned(bytes))
    }
}

impl<'a> From<&'a Vec<u8>> for ImageSource<'a> {
    fn from(bytes: &'a Vec<u8>) -> Self {
        Self::Encoded(Cow::Borrowed(bytes.as_slice()))
    }
}

/// Prediction thresholds: `confidence` filters detection and segmentation candidates for every
/// family, and `iou` applies only to class-aware non-maximum suppression.
#[derive(Debug, Clone, Copy)]
pub struct PredictOptions {
    pub confidence: f32,
    pub iou: f32,
}

impl Default for PredictOptions {
    fn default() -> Self {
        Self {
            confidence: 0.25,
            iou: 0.45,
        }
    }
}

impl PredictOptions {
    pub fn validate(self) -> Result<Self> {
        if !(0.0..=1.0).contains(&self.confidence) {
            return Err("confidence threshold must be between 0 and 1".into());
        }
        if !(0.0..=1.0).contains(&self.iou) {
            return Err("IoU threshold must be between 0 and 1".into());
        }
        Ok(self)
    }
}

/// Controls a synthetic, batch-1 inference benchmark.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BenchmarkOptions {
    /// Untimed steady-state runs after the first inference.
    pub warmup_runs: usize,
    /// Number of steady-state samples to record.
    pub timed_runs: usize,
}

impl Default for BenchmarkOptions {
    fn default() -> Self {
        Self {
            warmup_runs: 3,
            timed_runs: 20,
        }
    }
}

/// Synchronized latency and throughput measurements from [`Predictor::benchmark`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InferenceBenchmark {
    pub warmup_runs: usize,
    pub timed_runs: usize,
    pub first_inference_ms: f64,
    pub mean_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
    pub inferences_per_second: f64,
}

fn benchmark_percentile(sorted: &[f64], percentile: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * percentile).round() as usize]
}

/// A ready-to-run vision model on a Burn device.
///
/// Constructors without a device argument run on the Flex CPU backend in every build. The
/// `_on_device` variants accept an explicit device, such as the one from `default_wgpu_device()`
/// for GPU inference (Vulkan/DX12 on Windows and Linux, Metal on macOS) when built with the `gpu`
/// feature.
pub struct Predictor {
    // Drop the recorded graphs while their model weights and device are still live.
    #[cfg(all(feature = "gpu", feature = "pretrained", not(target_family = "wasm")))]
    graphs: Option<dense_graph::Session>,
    model_id: ModelId,
    model: RuntimeModel,
    device: Device,
    options: PredictOptions,
    class_names: Vec<String>,
    input_size: usize,
}

/// A model loaded on Montgomery's default CPU backend.
///
/// This is the ergonomic entry point for normal inference. It dereferences to [`Predictor`],
/// so the task-specific methods remain available without an extra accessor. Use [`Predictor`]
/// directly when selecting a different backend or device.
#[cfg(feature = "pretrained")]
pub struct Model(Predictor);

#[cfg(feature = "pretrained")]
impl Model {
    /// Load a native Burnpack artifact, inferring the architecture from its metadata.
    pub fn new(checkpoint: impl Into<PathBuf>) -> Result<Self> {
        Predictor::new(checkpoint).map(Self)
    }

    /// Load an artifact with explicit confidence and IoU thresholds.
    pub fn with_options(checkpoint: impl Into<PathBuf>, options: PredictOptions) -> Result<Self> {
        Predictor::with_options(checkpoint, options).map(Self)
    }

    /// Load a native Burnpack artifact held in memory, inferring its architecture from
    /// embedded metadata.
    ///
    /// The bytes-based twin of [`Model::new`], for WebAssembly and embedded environments
    /// without a filesystem.
    pub fn new_from_bytes(artifact: impl AsRef<[u8]>) -> Result<Self> {
        Predictor::new_from_bytes(artifact).map(Self)
    }

    /// Consume the convenience wrapper and return the underlying CPU predictor.
    pub fn into_predictor(self) -> Predictor {
        self.0
    }
}

#[cfg(feature = "pretrained")]
impl std::ops::Deref for Model {
    type Target = Predictor;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

pub type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// Decode and suppress classic (NMS-based) predictions for any scale variant.
///
/// Implementations normalize family-specific head layouts to center-size boxes and per-class
/// detection scores before feeding the generic class-aware NMS helper.
#[cfg(all(test, feature = "pretrained"))]
fn run_classic_detections(
    model: &impl Detector,
    input: Tensor<4>,
    iou_threshold: f32,
    confidence_threshold: f32,
) -> Vec<Vec<Vec<BoundingBox>>> {
    let (boxes, scores) = model.detect(input);
    nms(boxes, scores, iou_threshold, confidence_threshold)
}

/// Host-synced semantic logits for one batch-1 image, in `[class, height, width]` order.
pub(crate) struct SemanticLogitsCpu {
    pub num_classes: usize,
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

fn source_crop(prepared: &LetterboxedImage, [canvas_w, canvas_h]: [usize; 2]) -> [usize; 4] {
    let (source_w, source_h) = prepared.source_dimensions();
    let (scale, pad_x, pad_y) = prepared.letterbox_geometry();
    let left = (pad_x as usize).min(canvas_w - 1);
    let top = (pad_y as usize).min(canvas_h - 1);
    let width = ((source_w as f32 * scale).round() as usize).clamp(1, canvas_w - left);
    let height = ((source_h as f32 * scale).round() as usize).clamp(1, canvas_h - top);
    [left, top, width, height]
}

#[derive(Clone, Copy)]
struct LinearSample {
    lo: usize,
    hi: usize,
    fraction: f32,
}

/// Half-pixel centers, clamped within the crop before adding its integer canvas offset.
fn linear_samples(input: usize, offset: usize, extent: usize, output: usize) -> Vec<LinearSample> {
    let scale = extent as f32 / output.max(1) as f32;
    (0..output)
        .map(|i| {
            let x =
                ((i as f32 + 0.5) * scale - 0.5).clamp(0.0, (extent - 1) as f32) + offset as f32;
            let lo = x as usize;
            LinearSample {
                lo,
                hi: (lo + 1).min(input - 1),
                fraction: x - lo as f32,
            }
        })
        .collect()
}

fn bilinear_row(top: &[f32], bottom: &[f32], xs: &[LinearSample], fy: f32, row: &mut [f32]) {
    for (out, x) in row.iter_mut().zip(xs) {
        let a = top[x.lo] * (1.0 - x.fraction) + top[x.hi] * x.fraction;
        let b = bottom[x.lo] * (1.0 - x.fraction) + bottom[x.hi] * x.fraction;
        *out = a * (1.0 - fy) + b * fy;
    }
}

/// Upsample class planes to the canvas, then crop and resize them to the source image.
/// Two adjacent canvas rows suffice for the second bilinear interpolation.
fn source_map_rows<T: Send>(
    planes: &[f32],
    [width, height]: [usize; 2],
    [canvas_w, canvas_h]: [usize; 2],
    prepared: &LetterboxedImage,
    output: &mut [T],
    visit: impl Fn(&mut [T], usize, &[f32], &mut [f32]) + Sync,
) {
    use rayon::prelude::*;
    if output.is_empty() {
        return;
    }
    let (source_w, source_h) = prepared.source_dimensions();
    let [left, top, crop_w, crop_h] = source_crop(prepared, [canvas_w, canvas_h]);
    let canvas_x = linear_samples(width, 0, width, canvas_w);
    let canvas_y = linear_samples(height, 0, height, canvas_h);
    let source_x = linear_samples(canvas_w, left, crop_w, source_w as usize);
    let source_y = linear_samples(canvas_h, top, crop_h, source_h as usize);
    let plane_len = width * height;
    let classes = planes.len() / plane_len;
    let row_len = source_w as usize;
    // Each strip reuses its two interpolated canvas rows. The final row and class order stay fixed.
    const STRIP_ROWS: usize = 32;
    output
        .par_chunks_mut(STRIP_ROWS * row_len)
        .enumerate()
        .for_each(|(strip, rows)| {
            let mut best = if classes > 1 {
                vec![f32::NEG_INFINITY; row_len]
            } else {
                Vec::new()
            };
            let mut cached_y = [None; 2];
            let mut canvas_rows = [(); 2].map(|_| vec![0.0; classes * canvas_w]);
            let mut result = vec![0.0; source_w as usize];
            for (labels, sy) in rows
                .chunks_exact_mut(row_len)
                .zip(&source_y[strip * STRIP_ROWS..])
            {
                for cy in [sy.lo, sy.hi] {
                    // Adjacent rows use opposite slots. Repeated and clamped rows reuse their slot.
                    let slot = cy % 2;
                    if cached_y[slot] != Some(cy) {
                        let sample = canvas_y[cy];
                        for (plane, row) in planes
                            .chunks_exact(plane_len)
                            .zip(canvas_rows[slot].chunks_exact_mut(canvas_w))
                        {
                            let top = &plane[sample.lo * width..][..width];
                            let bottom = &plane[sample.hi * width..][..width];
                            bilinear_row(top, bottom, &canvas_x, sample.fraction, row);
                        }
                        cached_y[slot] = Some(cy);
                    }
                }
                let top = canvas_rows[sy.lo % 2].chunks_exact(canvas_w);
                let bottom = canvas_rows[sy.hi % 2].chunks_exact(canvas_w);
                for (class, (a, b)) in top.zip(bottom).enumerate() {
                    bilinear_row(a, b, &source_x, sy.fraction, &mut result);
                    visit(labels, class, &result, &mut best);
                }
            }
        });
}

fn source_semantic_mask(
    logits: &SemanticLogitsCpu,
    canvas_width: usize,
    canvas_height: usize,
    prepared: &LetterboxedImage,
) -> SemanticMask {
    let (width, height) = prepared.source_dimensions();
    let mut data = vec![0; width as usize * height as usize];
    source_map_rows(
        &logits.data,
        [logits.width, logits.height],
        [canvas_width, canvas_height],
        prepared,
        &mut data,
        |labels, class, values, best| {
            if logits.num_classes == 1 {
                for (label, &logit) in labels.iter_mut().zip(values) {
                    *label = u32::from(logit > 0.0);
                }
            } else {
                if class == 0 {
                    best.fill(f32::NEG_INFINITY);
                }
                for ((label, max), &logit) in labels.iter_mut().zip(best).zip(values) {
                    if logit > *max {
                        *label = class as u32;
                        *max = logit;
                    }
                }
            }
        },
    );
    SemanticMask {
        width,
        height,
        data,
    }
}

/// Host-synced depth map for one batch-1 image, in `[1, height, width]` order.
pub(crate) struct DepthMapCpu {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

/// Map stride-4 depth to a source-image depth map in meters.
///
/// Mirrors Ultralytics' `DepthPredictor.postprocess`: bilinearly upsample the map to the
/// letterboxed canvas (`align_corners = false`, the `scale_masks` default), crop the padding,
/// and bilinearly resize to the source image. Unlike semantic segmentation there is no class
/// reduction — floats pass through untouched.
fn source_depth_map(
    depth: &DepthMapCpu,
    canvas_width: usize,
    canvas_height: usize,
    prepared: &LetterboxedImage,
) -> DepthMap {
    let (width, height) = prepared.source_dimensions();
    let mut data = vec![0.0; width as usize * height as usize];
    source_map_rows(
        &depth.data,
        [depth.width, depth.height],
        [canvas_width, canvas_height],
        prepared,
        &mut data,
        |pixels, _, row, _| pixels.copy_from_slice(row),
    );
    DepthMap {
        width,
        height,
        data,
    }
}

/// Select boxes before downloading mask planes. Coefficient column i belongs to
/// candidate i, including repeated anchors in end-to-end heads.
pub(crate) fn decode_segmentation(
    output: MaskPredictions,
    selection: Selection,
    iou: f32,
    threshold: f32,
) -> SegmentationOutputCpu {
    use burn::tensor::{Int, Transaction};

    let MaskPredictions {
        boxes,
        scores,
        coefficients,
        prototypes,
    } = output;
    let classes = scores.dims()[2];
    let [batch, channels, anchors] = coefficients.dims();
    let [proto_batch, proto_channels, proto_height, proto_width] = prototypes.dims();
    assert_eq!([proto_batch, proto_channels], [batch, channels]);
    assert_eq!(boxes.dims(), [batch, anchors, 4]);
    assert_eq!(scores.dims()[..2], [batch, anchors]);
    let ([boxes], selected) = postprocess::scores::read(
        Transaction::default().register(boxes),
        scores,
        selection,
        threshold,
    );
    let boxes = postprocess::into_floats(boxes);
    let candidates: Vec<_> = selected
        .into_iter()
        .enumerate()
        .map(|(image, rows)| {
            let boxes = &boxes[image * anchors * 4..(image + 1) * anchors * 4];
            match selection {
                Selection::Classic => classic_mask_groups(boxes, rows, classes, iou)
                    .into_iter()
                    .enumerate()
                    .flat_map(|(class_id, group)| {
                        group
                            .into_iter()
                            .map(move |(bbox, anchor)| SegmentationCandidate {
                                bbox,
                                class_id,
                                anchor,
                            })
                    })
                    .collect::<Vec<_>>(),
                Selection::EndToEnd(_) => rows
                    .into_iter()
                    .map(|(score, anchor, class_id)| SegmentationCandidate {
                        bbox: decoded_box(&boxes[anchor * 4..anchor * 4 + 4], score),
                        class_id,
                        anchor,
                    })
                    .collect(),
            }
        })
        .collect();
    let (coefficients, prototypes) = if candidates.iter().all(Vec::is_empty) {
        (Vec::new(), Vec::new())
    } else {
        let device = coefficients.device();
        let mut transaction = Transaction::default().register(prototypes);
        for (image, rows) in candidates.iter().enumerate() {
            if rows.is_empty() {
                continue;
            }
            let indices = rows.iter().map(|row| row.anchor as i32).collect();
            let indices =
                Tensor::<1, Int>::from_data(TensorData::new(indices, [rows.len()]), &device);
            let mut planes = coefficients.clone();
            if batch > 1 {
                planes = planes.slice_dim(0, image..image + 1);
            }
            transaction = transaction.register(planes.select(2, indices));
        }
        let mut data = transaction
            .execute()
            .into_iter()
            .map(postprocess::into_floats);
        let prototypes = data.next().expect("registered prototypes");
        let coefficients = candidates
            .iter()
            .map(|rows| {
                if rows.is_empty() {
                    Vec::new()
                } else {
                    data.next().expect("registered coefficients")
                }
            })
            .collect();
        (coefficients, prototypes)
    };
    SegmentationOutputCpu {
        candidates,
        prototypes,
        proto_channels,
        proto_width,
        proto_height,
        coefficients,
    }
}

/// One surviving box and its original head anchor, used to gather its mask coefficients.
pub(crate) struct SegmentationCandidate {
    pub(crate) bbox: BoundingBox,
    pub(crate) class_id: usize,
    pub(crate) anchor: usize,
}

/// CPU-side result of the segmentation decode: NMS or top-k survivors plus everything the mask
/// assembly needs (prototypes and per-anchor coefficients), already synced from the backend.
pub(crate) struct SegmentationOutputCpu {
    pub(crate) candidates: Vec<Vec<SegmentationCandidate>>,
    /// Batched prototype masks, row-major `[batch, channels, proto_height, proto_width]`.
    pub(crate) prototypes: Vec<f32>,
    pub(crate) proto_channels: usize,
    pub(crate) proto_width: usize,
    pub(crate) proto_height: usize,
    /// One row-major `[channels, candidates]` coefficient buffer per image with survivors.
    pub(crate) coefficients: Vec<Vec<f32>>,
}

fn classic_mask_groups(
    boxes: &[f32],
    selected: Vec<postprocess::scores::ScoredAnchor>,
    classes: usize,
    iou: f32,
) -> Vec<Vec<(BoundingBox, usize)>> {
    let mut groups: Vec<Vec<(BoundingBox, usize)>> = (0..classes).map(|_| Vec::new()).collect();
    for (score, anchor, class) in selected {
        let edges = &boxes[anchor * 4..anchor * 4 + 4];
        groups[class].push((postprocess::center_box(edges, score), anchor));
    }
    for group in &mut groups {
        postprocess::suppress_class(group, iou, |candidate| &candidate.0);
    }
    groups
}

pub(crate) fn classic_mask_boxes(
    boxes: Tensor<3>,
    scores: Tensor<3>,
    iou: f32,
    confidence: f32,
) -> Vec<Vec<Vec<BoundingBox>>> {
    let [_, anchors, classes] = scores.dims();
    let ([boxes], selected) = postprocess::scores::read(
        burn::tensor::Transaction::default().register(boxes),
        scores,
        postprocess::scores::Selection::Classic,
        confidence,
    );
    let boxes = postprocess::into_floats(boxes);
    selected
        .into_iter()
        .enumerate()
        .map(|(i, selected)| {
            classic_mask_groups(
                &boxes[i * anchors * 4..(i + 1) * anchors * 4],
                selected,
                classes,
                iou,
            )
            .into_iter()
            .map(|group| group.into_iter().map(|(bbox, _)| bbox).collect())
            .collect()
        })
        .collect()
}

struct InferenceRun<'a> {
    #[cfg(all(feature = "gpu", feature = "pretrained", not(target_family = "wasm")))]
    gpu: Option<dense_graph::Run<'a>>,
    options: &'a PredictOptions,
}

impl InferenceRun<'_> {
    fn forward<T: Clone + Send + 'static>(
        &mut self,
        input: Tensor<4>,
        f: impl Fn(Tensor<4>) -> T,
    ) -> T {
        #[cfg(all(feature = "gpu", feature = "pretrained", not(target_family = "wasm")))]
        if let Some(run) = &mut self.gpu {
            return run.forward(input, f);
        }
        f(input)
    }
}

impl Selection {
    #[cfg(feature = "training")]
    fn with_limit(self, limit: usize) -> Self {
        match self {
            Self::Classic => Self::Classic,
            Self::EndToEnd(_) => Self::EndToEnd(limit),
        }
    }

    fn boxes(
        self,
        (boxes, scores): (Tensor<3>, Tensor<3>),
        iou: f32,
        confidence: f32,
    ) -> Vec<Vec<Vec<BoundingBox>>> {
        match self {
            Self::Classic => nms(boxes, scores, iou, confidence),
            Self::EndToEnd(limit) => end2end_topk_detections(boxes, scores, limit, confidence),
        }
    }
}

impl Predictor {
    fn run_inference<T>(&self, f: impl FnOnce(&mut InferenceRun<'_>) -> T) -> T {
        #[cfg(all(feature = "gpu", feature = "pretrained", not(target_family = "wasm")))]
        if let Some(session) = &self.graphs {
            return session.run(|run| {
                f(&mut InferenceRun {
                    gpu: Some(run),
                    options: &self.options,
                })
            });
        }
        f(&mut InferenceRun {
            #[cfg(all(feature = "gpu", feature = "pretrained", not(target_family = "wasm")))]
            gpu: None,
            options: &self.options,
        })
    }

    fn boxes(
        &self,
        model: &dyn Detector,
        run: &mut InferenceRun<'_>,
        input: Tensor<4>,
    ) -> Vec<Vec<Vec<BoundingBox>>> {
        let selection = self.model_id.box_selection();
        let keep = match selection {
            Selection::Classic => 1,
            Selection::EndToEnd(limit) => limit,
        };
        let options = run.options;
        let (boxes, scores) = run.forward(input, |input| {
            model.detect_selected(input, options.confidence, keep)
        });
        match selection {
            Selection::Classic if self.task() == ModelTask::Segmentation => {
                classic_mask_boxes(boxes, scores, options.iou, options.confidence)
            }
            _ => selection.boxes((boxes, scores), options.iou, options.confidence),
        }
    }

    /// Load a native Burnpack artifact and infer its architecture from embedded metadata.
    ///
    /// This is the preferred constructor. Model construction and weight loading happen once;
    /// subsequent [`inference`](Self::inference) calls reuse the loaded graph.
    #[cfg(feature = "pretrained")]
    pub fn new(checkpoint: impl Into<PathBuf>) -> Result<Self> {
        Self::with_options(checkpoint, PredictOptions::default())
    }

    /// Load an artifact with explicit prediction thresholds.
    #[cfg(feature = "pretrained")]
    pub fn with_options(checkpoint: impl Into<PathBuf>, options: PredictOptions) -> Result<Self> {
        Self::with_options_on_device(checkpoint, Device::flex(), options)
    }

    /// Load an artifact on an explicit device using default prediction thresholds.
    #[cfg(feature = "pretrained")]
    pub fn new_on_device(checkpoint: impl Into<PathBuf>, device: Device) -> Result<Self> {
        Self::with_options_on_device(checkpoint, device, PredictOptions::default())
    }

    /// Load on the default GPU. Supported YOLO models can reuse a captured graph for
    /// recurring input sizes on a private Vulkan queue. Calls on that queue serialize.
    /// Use [`Self::new_on_device`] for eager execution on a caller-selected device.
    #[cfg(all(feature = "gpu", feature = "pretrained"))]
    pub fn new_on_gpu(checkpoint: impl Into<PathBuf>) -> Result<Self> {
        Self::with_gpu_options(checkpoint, PredictOptions::default())
    }

    /// Initialize the same adapter and queue as [Self::new_on_gpu] without loading weights.
    /// This lets the CLI measure device setup separately without opening a second device.
    #[cfg(all(feature = "gpu", feature = "pretrained", not(target_family = "wasm")))]
    pub fn prepare_gpu(checkpoint: impl AsRef<Path>) -> Result<String> {
        let metadata = ArtifactMetadata::read(checkpoint.as_ref())?;
        if let Some(model) = Self::graph_model(&metadata)
            && let Some(adapter) = dense_graph::prepare_adapter(model)
        {
            return Ok(adapter);
        }
        Ok(default_wgpu_device().1)
    }

    #[cfg(all(feature = "gpu", feature = "pretrained", not(target_family = "wasm")))]
    fn graph_model(metadata: &ArtifactMetadata) -> Option<ModelId> {
        // Recording uses several forwards. Bound its temporary allocations to the
        // model's native resolution when an artifact requests a larger canvas.
        let model = metadata.model_id;
        metadata
            .input_size
            .is_none_or(|size| size <= model.default_input_size())
            .then_some(model)
    }

    /// Load on the default GPU with explicit prediction thresholds.
    #[cfg(all(feature = "gpu", feature = "pretrained"))]
    pub fn with_gpu_options(
        checkpoint: impl Into<PathBuf>,
        options: PredictOptions,
    ) -> Result<Self> {
        #[cfg(target_family = "wasm")]
        {
            Self::with_options_on_device(checkpoint, default_wgpu_device().0, options)
        }
        #[cfg(not(target_family = "wasm"))]
        {
            let checkpoint = checkpoint.into();
            let options = options.validate()?;
            let metadata = ArtifactMetadata::read(&checkpoint)?;
            let Some(model) = Self::graph_model(&metadata) else {
                return Self::load_from_metadata(
                    checkpoint,
                    default_wgpu_device().0,
                    options,
                    metadata,
                );
            };
            let (mut predictor, graphs) = dense_graph::Session::load(model, |device| {
                Self::load_from_metadata(checkpoint, device, options, metadata)
            })?;
            predictor.graphs = graphs;
            Ok(predictor)
        }
    }

    /// Load an artifact on an explicit device with explicit prediction thresholds.
    #[cfg(feature = "pretrained")]
    pub fn with_options_on_device(
        checkpoint: impl Into<PathBuf>,
        device: Device,
        options: PredictOptions,
    ) -> Result<Self> {
        let options = options.validate()?;
        let checkpoint = checkpoint.into();
        let metadata = ArtifactMetadata::read(&checkpoint)?;
        Self::load_from_metadata(checkpoint, device, options, metadata)
    }

    /// Load a native Burnpack artifact held in memory, inferring its architecture from
    /// embedded metadata.
    ///
    /// The bytes-based twin of [`Predictor::new`]. WebAssembly and embedded environments have
    /// no filesystem: fetch or bundle the `.bpk` artifact and hand its bytes here.
    #[cfg(feature = "pretrained")]
    pub fn new_from_bytes(artifact: impl AsRef<[u8]>) -> Result<Self> {
        Self::with_options_from_bytes_on_device(artifact, Device::flex(), PredictOptions::default())
    }

    /// Load an in-memory artifact with explicit prediction thresholds.
    #[cfg(feature = "pretrained")]
    pub fn with_options_from_bytes(
        artifact: impl AsRef<[u8]>,
        options: PredictOptions,
    ) -> Result<Self> {
        Self::with_options_from_bytes_on_device(artifact, Device::flex(), options)
    }

    /// Load an in-memory artifact on an explicit device with explicit prediction thresholds.
    #[cfg(feature = "pretrained")]
    pub fn with_options_from_bytes_on_device(
        artifact: impl AsRef<[u8]>,
        device: Device,
        options: PredictOptions,
    ) -> Result<Self> {
        let options = options.validate()?;
        let artifact = artifact.as_ref();
        let metadata = ArtifactMetadata::from_bytes(artifact)?;
        let bytes = burn::tensor::Bytes::from_bytes_vec(artifact.to_vec());
        Self::from_store(
            Box::new(move || burn_store::BurnpackStore::from_bytes(Some(bytes))),
            device,
            options,
            metadata,
            LoadMode::Inference,
        )
    }

    #[cfg(feature = "pretrained")]
    fn load_from_metadata(
        checkpoint: PathBuf,
        device: Device,
        options: PredictOptions,
        metadata: ArtifactMetadata,
    ) -> Result<Self> {
        Self::from_store(
            file_store(checkpoint),
            device,
            options,
            metadata,
            LoadMode::Inference,
        )
    }

    #[cfg(feature = "pretrained")]
    fn from_store(
        store: StoreFactory,
        device: Device,
        options: PredictOptions,
        metadata: ArtifactMetadata,
        mode: LoadMode,
    ) -> Result<Self> {
        let model_id = metadata.model_id;
        let input_size = metadata.input_size();
        let stride = metadata.point_stride;
        let class_names = metadata.into_class_names();
        if model_id.task() == ModelTask::PointDetection && class_names.len() != 1 {
            return Err("point-detect Burnpack must declare one class".into());
        }
        if stride.is_some() && model_id.task() != ModelTask::PointDetection {
            return Err("point-stride metadata requires a point-detection model".into());
        }
        let model = run_model_loader(
            model_id,
            stride.unwrap_or_default(),
            class_names.len(),
            store,
            device.clone(),
            mode,
        )?;
        Ok(Self {
            #[cfg(all(feature = "gpu", feature = "pretrained", not(target_family = "wasm")))]
            graphs: None,
            model_id,
            model,
            device,
            options,
            class_names,
            input_size,
        })
    }

    /// Load a model from a native Burnpack artifact on the Flex CPU backend.
    #[cfg(feature = "pretrained")]
    pub fn from_checkpoint(
        model_id: ModelId,
        checkpoint: impl Into<PathBuf>,
        options: PredictOptions,
    ) -> Result<Self> {
        Self::from_checkpoint_on_device(model_id, checkpoint, Device::flex(), options)
    }

    /// Load a native Burnpack artifact on an explicit device.
    #[cfg(feature = "pretrained")]
    pub fn from_checkpoint_on_device(
        model_id: ModelId,
        checkpoint: impl Into<PathBuf>,
        device: Device,
        options: PredictOptions,
    ) -> Result<Self> {
        Self::from_checkpoint_with_mode(
            model_id,
            checkpoint.into(),
            device,
            options,
            LoadMode::Inference,
        )
    }

    #[cfg(feature = "pretrained")]
    fn from_checkpoint_with_mode(
        model_id: ModelId,
        checkpoint: PathBuf,
        device: Device,
        options: PredictOptions,
        mode: LoadMode,
    ) -> Result<Self> {
        let options = options.validate()?;
        let metadata = ArtifactMetadata::read_for(&checkpoint, Some(model_id))?;
        Self::from_store(file_store(checkpoint), device, options, metadata, mode)
    }

    /// Load a native artifact exported from a training checkpoint, using its embedded ordered
    /// class table to construct the graph and label predictions.
    #[cfg(feature = "pretrained")]
    pub fn from_trained_artifact(
        model_id: ModelId,
        checkpoint: impl Into<PathBuf>,
        options: PredictOptions,
    ) -> Result<Self> {
        Self::from_trained_artifact_on_device(model_id, checkpoint, Device::flex(), options)
    }

    /// Explicit-device variant of [`Predictor::from_trained_artifact`].
    #[cfg(feature = "pretrained")]
    pub fn from_trained_artifact_on_device(
        model_id: ModelId,
        checkpoint: impl Into<PathBuf>,
        device: Device,
        options: PredictOptions,
    ) -> Result<Self> {
        let options = options.validate()?;
        let checkpoint = checkpoint.into();
        let metadata = ArtifactMetadata::read_for(&checkpoint, Some(model_id))?;
        if metadata.class_names.is_none() || metadata.input_size.is_none() {
            return Err("trained artifact is missing class-name or input-size metadata".into());
        }
        Self::load_from_metadata(checkpoint, device, options, metadata)
    }

    /// Number of input pixels between heatmap cells for a loaded point detector.
    pub fn point_stride(&self) -> Option<PointStride> {
        match &self.model {
            RuntimeModel::PointDetection(model) => Some(model.point_stride()),
            _ => None,
        }
    }

    /// The stable catalog identifier for the loaded model.
    pub const fn model_id(&self) -> ModelId {
        self.model_id
    }

    /// The task inferred from the artifact's architecture.
    pub const fn task(&self) -> ModelTask {
        self.model_id.task()
    }

    /// Prediction thresholds used by this model.
    pub const fn options(&self) -> PredictOptions {
        self.options
    }

    /// Ordered class table used by this predictor.
    pub fn class_names(&self) -> &[String] {
        &self.class_names
    }

    /// Square input side used by this artifact's preprocessing contract.
    pub const fn input_size(&self) -> usize {
        self.input_size
    }

    /// Benchmark task-aware batch-1 inference on a generated black image.
    ///
    /// Each sample includes preprocessing, model execution, postprocessing, and a synchronized
    /// host result. Call this immediately after constructing the predictor when
    /// `first_inference_ms` should represent a cold inference.
    pub fn benchmark(&self, options: BenchmarkOptions) -> Result<InferenceBenchmark> {
        self.benchmark_batch(options, 1)
    }

    /// Time one prediction batch per sample, including preprocessing and host readback.
    /// Latencies are per batch. Throughput counts individual images.
    pub fn benchmark_batch(
        &self,
        options: BenchmarkOptions,
        batch: usize,
    ) -> Result<InferenceBenchmark> {
        if options.timed_runs == 0 || batch == 0 {
            return Err("timed benchmark runs and batch must be at least 1".into());
        }
        let size = self.input_size as u32;
        let images = vec![DynamicImage::new_rgb8(size, size); batch];
        let predict = || -> Result<()> {
            if batch == 1 {
                self.inference(&images[0])?;
            } else {
                match self.task() {
                    ModelTask::Detection => {
                        self.predict_batch(&images);
                    }
                    ModelTask::Segmentation => {
                        self.predict_segmentation_batch(&images)?;
                    }
                    _ => {
                        return Err(
                            "batch inference requires a detector or instance segmenter".into()
                        );
                    }
                }
            }
            Ok(())
        };

        let first_started = std::time::Instant::now();
        predict()?;
        let first_inference_ms = first_started.elapsed().as_secs_f64() * 1e3;
        for _ in 0..options.warmup_runs {
            predict()?;
        }

        let timed_started = std::time::Instant::now();
        let mut samples = Vec::with_capacity(options.timed_runs);
        for _ in 0..options.timed_runs {
            let started = std::time::Instant::now();
            predict()?;
            samples.push(started.elapsed().as_secs_f64() * 1e3);
        }
        let timed_seconds = timed_started.elapsed().as_secs_f64();
        samples.sort_by(f64::total_cmp);

        Ok(InferenceBenchmark {
            warmup_runs: options.warmup_runs,
            timed_runs: options.timed_runs,
            first_inference_ms,
            mean_ms: samples.iter().sum::<f64>() / samples.len() as f64,
            p50_ms: benchmark_percentile(&samples, 0.50),
            p95_ms: benchmark_percentile(&samples, 0.95),
            min_ms: samples[0],
            max_ms: samples[samples.len() - 1],
            inferences_per_second: options.timed_runs as f64 * batch as f64 / timed_seconds,
        })
    }

    /// Decode or borrow an image and run the task represented by the loaded artifact.
    ///
    /// Accepts paths (`&str`, [`Path`], [`PathBuf`]), [`DynamicImage`], RGB/RGBA/grayscale
    /// [`ImageBuffer`] aliases, and encoded image bytes (`&[u8]` or `Vec<u8>`).
    pub fn inference<'a>(&self, source: impl Into<ImageSource<'a>>) -> Result<Prediction> {
        let image = source.into().decode()?;
        match self.task() {
            ModelTask::Embeddings => Ok(Prediction::Embeddings(
                self.predict_embeddings(image.as_ref(), false)?,
            )),
            ModelTask::Detection => Ok(Prediction::Detections(self.predict(image.as_ref()))),
            ModelTask::Segmentation => Ok(Prediction::Segmentations(
                self.predict_segmentation(image.as_ref())?,
            )),
            ModelTask::Semantic => Ok(Prediction::Semantics(
                self.predict_semantic(image.as_ref())?,
            )),
            ModelTask::PointDetection => {
                Ok(Prediction::Points(self.predict_points(image.as_ref())?))
            }
            ModelTask::Depth => Ok(Prediction::Depth(self.predict_depth(image.as_ref())?)),
            ModelTask::Classification => Ok(Prediction::Classifications(
                self.predict_classification(image.as_ref())?,
            )),
        }
    }

    /// Embed the centered image crop, optionally reading the full patch grid back to the host.
    pub fn predict_embeddings(
        &self,
        image: &DynamicImage,
        include_patches: bool,
    ) -> Result<Embeddings> {
        let RuntimeModel::Embeddings(model) = &self.model else {
            return Err("embeddings require a DINOv3 embedding artifact".into());
        };
        if image.width() == 0 || image.height() == 0 {
            return Err("embeddings require a nonempty image".into());
        }
        let input = image_to_tensor(
            data::embedding_transform(image, self.input_size),
            &self.device,
        )
        .unsqueeze::<4>()
            / 255.;
        let (image, patches) = model.forward(input);
        let [_, c, h, w] = patches.dims();
        let patch_embeddings = include_patches.then(|| PatchEmbeddings {
            shape: [c, h, w],
            values: patches.into_data().iter::<f32>().collect(),
        });
        Ok(Embeddings {
            image_embedding: image.into_data().iter::<f32>().collect(),
            patch_embeddings,
        })
    }

    /// Detect class-agnostic centers in source-image XY pixels, in descending confidence order.
    pub fn predict_points(&self, image: &DynamicImage) -> Result<Vec<[f32; 2]>> {
        Ok(self
            .scored_points(image)?
            .into_iter()
            .map(|p| [p.x, p.y])
            .collect())
    }

    /// Predict on overlapping crops measured in source pixels and return full-image XY
    /// coordinates in descending confidence order. Each crop owns the region up to the
    /// overlap midpoint with its neighbors. The peak limit applies independently per crop.
    pub fn predict_points_tiled(
        &self,
        image: &DynamicImage,
        tile_size: u32,
        overlap: u32,
    ) -> Result<Vec<[f32; 2]>> {
        let peaks = postprocess::points::tiled(
            image,
            PointTiling {
                size: tile_size,
                overlap,
            },
            |crop| self.scored_points(crop),
        )?;
        Ok(peaks.into_iter().map(|p| [p.x, p.y]).collect())
    }

    fn scored_points(&self, image: &DynamicImage) -> Result<Vec<PointDetection>> {
        let RuntimeModel::PointDetection(model) = &self.model else {
            return Err(format!("{} requires a point-detect model", self.model_id).into());
        };
        if image.width() == 0 || image.height() == 0 {
            return Err("point prediction requires a nonempty image".into());
        }
        let (geometry, input) = self.detection_input(image);
        postprocess::points::decode(
            model.forward_points(input),
            &geometry,
            self.options.confidence,
            POINT_MAX_DETECTIONS,
        )
    }

    /// Run object detection on an already-decoded image.
    pub fn predict(&self, image: &DynamicImage) -> Vec<Detection> {
        let Some(model) = self.model.detector() else {
            return Vec::new();
        };
        self.run_inference(|run| {
            let (prepared, input) = self.detection_input(image);
            let boxes = self.boxes(model, run, input);
            self.source_detections(&prepared, &boxes[0])
        })
    }

    /// Detect objects across decoded images. Images that share a letterbox canvas run in
    /// the same forward pass. Results follow input order and use each image's source coordinates.
    pub fn predict_batch(&self, images: &[DynamicImage]) -> Vec<Vec<Detection>> {
        let mut results = vec![Vec::new(); images.len()];
        if let Some(model) = self.model.detector() {
            self.detection_batches(images, |run, input, group| {
                let boxes = self.boxes(model, run, input);
                for ((index, geometry), classes) in group.iter().zip(boxes) {
                    results[*index] = self.source_detections(geometry, &classes);
                }
            });
        }
        results
    }

    fn detection_batches(
        &self,
        images: &[DynamicImage],
        mut process: impl FnMut(&mut InferenceRun<'_>, Tensor<4>, &[(usize, LetterboxedImage)]),
    ) {
        self.run_inference(|run| {
            if let [image] = images {
                let (geometry, input) = self.detection_input(image);
                process(run, input, &[(0, geometry)]);
                return;
            }
            let mut groups = std::collections::BTreeMap::new();
            for (index, image) in images.iter().enumerate() {
                let (geometry, input) = self.detection_input(image);
                let [_, _, h, w] = input.dims();
                let (members, tensors): &mut (Vec<_>, Vec<_>) = groups.entry((h, w)).or_default();
                members.push((index, geometry));
                tensors.push(input);
            }
            for (members, mut tensors) in groups.into_values() {
                let batch = if tensors.len() == 1 {
                    tensors.pop().unwrap()
                } else {
                    Tensor::cat(tensors, 0)
                };
                process(run, batch, &members);
            }
        })
    }

    fn source_detections(
        &self,
        prepared: &LetterboxedImage,
        boxes_by_class: &[Vec<BoundingBox>],
    ) -> Vec<Detection> {
        let mut detections = Vec::new();
        for (class_id, class_boxes) in boxes_by_class.iter().enumerate() {
            for bbox in class_boxes {
                let [xmin, ymin, xmax, ymax] =
                    prepared.to_source_box([bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax]);
                detections.push(Detection {
                    class_id,
                    class_name: self.class_names[class_id].clone(),
                    confidence: bbox.confidence,
                    xmin,
                    ymin,
                    xmax,
                    ymax,
                });
            }
        }

        detections.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
        detections
    }

    /// Decode an image from disk and run object detection.
    pub fn predict_path(&self, path: impl AsRef<Path>) -> Result<(DynamicImage, Vec<Detection>)> {
        let image = image::open(path)?;
        let detections = self.predict(&image);
        Ok((image, detections))
    }

    /// Run instance segmentation on an already-decoded image.
    ///
    /// Returns one [`SegmentationDetection`] per surviving instance: the same box contract as
    /// [`Predictor::predict`] plus a boolean source-image coverage mask. Detections whose cropped
    /// mask is empty are dropped, mirroring Ultralytics' segmentation postprocess. Requires a
    /// segmentation model (`yolo11n/s/m/l/x-seg`, `yolov8n/s/m/l/x-seg`, or
    /// `yolo26n/s/m/l/x-seg`); detect models should use [`Predictor::predict`].
    pub fn predict_segmentation(&self, image: &DynamicImage) -> Result<Vec<SegmentationDetection>> {
        let mut batch = self.predict_segmentation_batch(std::slice::from_ref(image))?;
        Ok(batch.pop().expect("one source image"))
    }

    /// Run instance segmentation on a batch, returning one detection list per input in source order.
    /// Images whose letterboxes have the same dimensions share one model forward.
    pub fn predict_segmentation_batch(
        &self,
        images: &[DynamicImage],
    ) -> Result<Vec<Vec<SegmentationDetection>>> {
        let RuntimeModel::Segmentation(model) = &self.model else {
            return Err(format!(
                "{} is not a segmentation model; instance masks are available for \
                 yolo11n/s/m/l/x-seg, yolov8n/s/m/l/x-seg, and yolo26n/s/m/l/x-seg",
                self.model_id
            )
            .into());
        };
        let mut results: Vec<_> = (0..images.len()).map(|_| Vec::new()).collect();
        self.detection_batches(images, |run, input, sources| {
            let [_, _, canvas_height, canvas_width] = input.dims();
            let output = decode_segmentation(
                run.forward(input, |input| model.segment(input)),
                self.model_id.box_selection(),
                self.options.iou,
                self.options.confidence,
            );
            let raster = instance_mask::Raster::new(&output, canvas_width, canvas_height);
            for (image, (index, prepared)) in sources.iter().enumerate() {
                let candidates = &output.candidates[image];
                if candidates.is_empty() {
                    continue;
                }
                let grid = instance_mask::SourceGrid::new(prepared, canvas_width, canvas_height);
                let rows = candidates.iter().enumerate().collect::<Vec<_>>();
                let mut detections = raster.candidates(&output, image, &rows, |candidate, crop| {
                    let b = &candidate.bbox;
                    let [xmin, ymin, xmax, ymax] =
                        prepared.to_source_box([b.xmin, b.ymin, b.xmax, b.ymax]);
                    Some(SegmentationDetection {
                        class_id: candidate.class_id,
                        class_name: self.class_names[candidate.class_id].clone(),
                        confidence: b.confidence,
                        xmin,
                        ymin,
                        xmax,
                        ymax,
                        mask: grid.project(crop),
                    })
                });
                detections.sort_by(|a, b| b.confidence.total_cmp(&a.confidence));
                results[*index] = detections;
            }
        });
        Ok(results)
    }

    /// Decode an image from disk and run instance segmentation.
    pub fn predict_segmentation_path(
        &self,
        path: impl AsRef<Path>,
    ) -> Result<(DynamicImage, Vec<SegmentationDetection>)> {
        let image = image::open(path)?;
        let detections = self.predict_segmentation(&image)?;
        Ok((image, detections))
    }

    fn detection_input(&self, image: &DynamicImage) -> (LetterboxedImage, Tensor<4>) {
        match self.model_id.family() {
            ModelFamily::Yolox => {
                let mut prepared = LetterboxedImage::yolox(image, self.input_size);
                let input = image_to_tensor(prepared.take_image(), &self.device).unsqueeze::<4>();
                (prepared, input)
            }
            _ => LetterboxedImage::detection_tensor(image, self.input_size, &self.device),
        }
    }

    fn dense_input(&self, image: &DynamicImage) -> Result<(LetterboxedImage, Tensor<4>)> {
        if image.width() == 0 || image.height() == 0 {
            return Err("dense prediction requires a nonempty image".into());
        }
        Ok(LetterboxedImage::ultralytics_tensor(
            image,
            self.input_size,
            32,
            &self.device,
        ))
    }

    fn dense_prediction<T>(
        &self,
        image: &DynamicImage,
        forward: impl Fn(Tensor<4>) -> Tensor<4>,
        project: impl FnOnce(LetterboxedImage, [usize; 2], Tensor<4>) -> Result<T>,
    ) -> Result<T> {
        #[cfg(all(feature = "gpu", feature = "pretrained", not(target_family = "wasm")))]
        if let Some(session) = &self.graphs {
            return session.predict(|| self.dense_input(image), forward, project);
        }
        let (prepared, input) = self.dense_input(image)?;
        let [_, _, h, w] = input.dims();
        project(prepared, [w, h], forward(input))
    }

    /// Run semantic segmentation on an already-decoded image.
    ///
    /// Returns the dense source-image class map (one class id per pixel, argmaxed over the
    /// model's class table). Requires a YOLO26 `-sem` model; instance-segmentation models
    /// should use [`Predictor::predict_segmentation`], detect models [`Predictor::predict`],
    /// and classification models [`Predictor::predict_classification`]. The input mirrors
    /// Ultralytics' semantic inference transform: stride-32 rectangular letterbox with RGB
    /// values scaled to `[0, 1]`.
    pub fn predict_semantic(&self, image: &DynamicImage) -> Result<SemanticMask> {
        let RuntimeModel::Semantic(model) = &self.model else {
            return Err(format!("{} is not a semantic-segmentation model", self.model_id).into());
        };
        self.dense_prediction(
            image,
            |input| model.predict_map(input),
            |prepared, canvas, logits| self.semantic_output(prepared, canvas, logits),
        )
    }

    fn semantic_output(
        &self,
        prepared: LetterboxedImage,
        [canvas_width, canvas_height]: [usize; 2],
        logits: Tensor<4>,
    ) -> Result<SemanticMask> {
        let [batch, num_classes, height, width] = logits.dims();
        debug_assert_eq!(batch, 1);
        if num_classes != self.class_names.len() {
            return Err(format!(
                "semantic logits have {num_classes} classes but the artifact class table has {}",
                self.class_names.len()
            )
            .into());
        }
        #[cfg(feature = "gpu")]
        {
            let canvas = [canvas_width, canvas_height];
            let (w, h) = prepared.source_dimensions();
            if let Some(mask) =
                semantic_gpu::project(&logits, canvas, source_crop(&prepared, canvas), [w, h])?
            {
                return Ok(mask);
            }
        }
        let logits = SemanticLogitsCpu {
            num_classes,
            height,
            width,
            data: logits.into_data().convert::<f32>().try_into_vec()?,
        };
        Ok(source_semantic_mask(
            &logits,
            canvas_width,
            canvas_height,
            &prepared,
        ))
    }

    /// Decode an image from disk and run semantic segmentation.
    pub fn predict_semantic_path(
        &self,
        path: impl AsRef<Path>,
    ) -> Result<(DynamicImage, SemanticMask)> {
        let image = image::open(path)?;
        let mask = self.predict_semantic(&image)?;
        Ok((image, mask))
    }

    /// Run monocular depth estimation on an already-decoded image.
    ///
    /// Returns the dense source-image depth map in meters. Requires a YOLO26 `-depth` model;
    /// all other models should use their own predictor method. The input mirrors Ultralytics'
    /// depth inference transform: stride-32 rectangular letterbox with RGB values scaled to
    /// `[0, 1]`.
    pub fn predict_depth(&self, image: &DynamicImage) -> Result<DepthMap> {
        let RuntimeModel::Depth(model) = &self.model else {
            return Err(format!("{} is not a depth-estimation model", self.model_id).into());
        };
        self.dense_prediction(image, |input| model.predict_map(input), Self::depth_output)
    }

    fn depth_output(
        prepared: LetterboxedImage,
        [canvas_width, canvas_height]: [usize; 2],
        depth: Tensor<4>,
    ) -> Result<DepthMap> {
        let [batch, channels, height, width] = depth.dims();
        debug_assert_eq!([batch, channels], [1, 1]);
        #[cfg(feature = "gpu")]
        {
            let canvas = [canvas_width, canvas_height];
            let (w, h) = prepared.source_dimensions();
            if let Some(map) =
                semantic_gpu::project_depth(&depth, canvas, source_crop(&prepared, canvas), [w, h])?
            {
                return Ok(map);
            }
        }
        let depth = DepthMapCpu {
            width,
            height,
            data: depth.into_data().convert::<f32>().try_into_vec()?,
        };
        Ok(source_depth_map(
            &depth,
            canvas_width,
            canvas_height,
            &prepared,
        ))
    }

    /// Decode an image from disk and run monocular depth estimation.
    pub fn predict_depth_path(&self, path: impl AsRef<Path>) -> Result<(DynamicImage, DepthMap)> {
        let image = image::open(path)?;
        let map = self.predict_depth(&image)?;
        Ok((image, map))
    }

    /// Run image classification on an already-decoded image.
    ///
    /// Returns up to five classes by descending probability using the artifact's vocabulary and image profile.
    /// A SpeciesNet crop artifact accepts an already cropped region.
    pub fn predict_classification(&self, image: &DynamicImage) -> Result<Vec<Classification>> {
        let RuntimeModel::Classification(model) = &self.model else {
            return Err(format!("{} is not a classification model", self.model_id).into());
        };
        if image.width() == 0 || image.height() == 0 {
            return Err("classification requires a nonempty image".into());
        }
        let probs: Vec<f32> = self.run_inference(|run| {
            let input = image_to_tensor(
                classify_transform(image, self.input_size, self.model_id),
                &self.device,
            )
            .unsqueeze::<4>()
                / 255.0;
            run.forward(input, |input| model.classify(input).probs)
                .into_data()
                .iter::<f32>()
                .map(|value| value.elem::<f32>())
                .collect()
        });
        let mut order: Vec<usize> = (0..probs.len()).collect();
        order.sort_unstable_by(|&a, &b| probs[b].total_cmp(&probs[a]));
        order.truncate(CLASSIFICATION_TOP_K);
        Ok(order
            .into_iter()
            .map(|class_id| Classification {
                class_id,
                class_name: self.class_names[class_id].clone(),
                confidence: probs[class_id],
            })
            .collect())
    }

    /// Decode an image from disk and run image classification.
    pub fn predict_classification_path(
        &self,
        path: impl AsRef<Path>,
    ) -> Result<(DynamicImage, Vec<Classification>)> {
        let image = image::open(path)?;
        let classifications = self.predict_classification(&image)?;
        Ok((image, classifications))
    }
}

fn image_to_tensor(image: DynamicImage, device: &Device) -> Tensor<3> {
    let rgb = image.into_rgb8();
    let width = rgb.width() as usize;
    let height = rgb.height() as usize;
    let visible = width * height * 3;
    #[cfg(feature = "gpu")]
    {
        use burn::{
            backend::DispatchDevice,
            tensor::{DType, FloatDType, Int},
        };
        if matches!(device.as_dispatch(), DispatchDevice::Cube(_))
            && device.settings().float_dtype == FloatDType::F32
            && device.supports_dtype(DType::U8)
        {
            // Transfer RGB bytes in their existing layout and expand them on the GPU.
            let mut bytes = rgb.into_raw();
            bytes.truncate(visible);
            return Tensor::<3, Int>::from_data(
                TensorData::new(bytes, [height, width, 3]),
                (device, DType::U8),
            )
            .float()
            .permute([2, 0, 1]);
        }
    }
    let (pixels, _) = rgb.as_raw()[..visible].as_chunks::<3>();
    let mut chw = Vec::with_capacity(pixels.len() * 3);
    for channel in 0..3 {
        chw.extend(pixels.iter().map(|pixel| f32::from(pixel[channel])));
    }
    Tensor::from_data(TensorData::new(chw, [3, height, width]), device)
}

/// Select the strongest detections from decoded end-to-end one2one predictions.
///
/// This mirrors Ultralytics' end-to-end head postprocess, shared by YOLOv10 and YOLO26: keep the
/// `max_detections` anchors with the highest best-class score, then keep the `max_detections`
/// strongest (anchor, class) pairs among them, and finally apply the confidence threshold. No
/// non-maximum suppression is applied because the one2one head is trained to emit one prediction
/// per object.
pub(crate) fn end2end_topk_detections(
    boxes: Tensor<3>,
    scores: Tensor<3>,
    max_detections: usize,
    confidence_threshold: f32,
) -> Vec<Vec<Vec<BoundingBox>>> {
    let [_, anchors, classes] = scores.dims();
    let ([boxes], selected) = postprocess::scores::read(
        burn::tensor::Transaction::default().register(boxes),
        scores,
        postprocess::scores::Selection::EndToEnd(max_detections),
        confidence_threshold,
    );
    let boxes = postprocess::into_floats(boxes);
    selected
        .into_iter()
        .enumerate()
        .map(|(image, candidates)| {
            let mut per_class = (0..classes).map(|_| Vec::new()).collect::<Vec<_>>();
            for (score, anchor, class) in candidates {
                let offset = (image * anchors + anchor) * 4;
                per_class[class].push(decoded_box(&boxes[offset..offset + 4], score));
            }
            per_class
        })
        .collect()
}

fn decoded_box(edges: &[f32], confidence: f32) -> BoundingBox {
    BoundingBox {
        xmin: edges[0],
        ymin: edges[1],
        xmax: edges[2],
        ymax: edges[3],
        confidence,
    }
}

/// Resolve the default wgpu device and describe the adapter behind it.
///
/// The first call opens the device, which runs wgpu adapter selection and device creation, so
/// callers that time this function measure runtime start-up. The description is the adapter name
/// and kernel compile target reported by the runtime, or the device selector's `Debug` string if
/// the runtime reports no identity. Every call returns the same device and description.
#[cfg(feature = "gpu")]
pub fn default_wgpu_device() -> (burn::tensor::Device, String) {
    use burn::tensor::{Device, DeviceKind};
    use std::sync::OnceLock;

    // Open and name the adapter once per process; later calls reuse the cached pair.
    static DEVICE: OnceLock<(Device, String)> = OnceLock::new();
    DEVICE
        .get_or_init(|| {
            #[cfg(all(
                feature = "pretrained",
                not(target_os = "macos"),
                not(target_family = "wasm")
            ))]
            let device = Device::wgpu_options()
                .init_with_setup()
                .map(|(device, setup)| {
                    let _ = DEFAULT_GPU_SETUP.set(setup);
                    device
                })
                .unwrap_or_else(|_| Device::wgpu(DeviceKind::DefaultDevice));
            #[cfg(not(all(
                feature = "pretrained",
                not(target_os = "macos"),
                not(target_family = "wasm")
            )))]
            let device = Device::wgpu(DeviceKind::DefaultDevice);
            let description = adapter_description(&device);
            (device, description)
        })
        .clone()
}

#[cfg(feature = "gpu")]
fn adapter_description(device: &burn::tensor::Device) -> String {
    match device.as_dispatch() {
        burn::backend::DispatchDevice::Cube(cube) => {
            let client = cube.client();
            let identity = &client.properties().identity;
            format!("{} ({})", identity.name, identity.fingerprint)
        }
        _ => format!("{device:?}"),
    }
}

#[cfg(all(
    feature = "gpu",
    feature = "pretrained",
    not(target_os = "macos"),
    not(target_family = "wasm")
))]
static DEFAULT_GPU_SETUP: std::sync::OnceLock<burn::tensor::wgpu::WgpuSetup> =
    std::sync::OnceLock::new();

#[cfg(all(
    feature = "gpu",
    feature = "pretrained",
    not(target_os = "macos"),
    not(target_family = "wasm")
))]
fn default_gpu_setup() -> Option<&'static burn::tensor::wgpu::WgpuSetup> {
    default_wgpu_device();
    DEFAULT_GPU_SETUP.get()
}

/// Draw labeled detection rectangles on a copy of the image.
pub fn annotate(image: &DynamicImage, detections: &[Detection]) -> DynamicImage {
    let mut output = image.to_rgb8();
    for detection in detections {
        let color = class_color(detection.class_id);
        draw_labeled_rect(
            &mut output,
            [
                detection.xmin as u32,
                detection.ymin as u32,
                detection.xmax as u32,
                detection.ymax as u32,
            ],
            color,
            &detection.class_name,
            detection.confidence,
        );
    }
    DynamicImage::ImageRgb8(output)
}

/// Mark each detected source-image XY position with a cross on a copy of the image.
pub fn annotate_points(image: &DynamicImage, points: &[[f32; 2]]) -> DynamicImage {
    let mut annotated = image.to_rgb8();
    let w = i64::from(annotated.width());
    let h = i64::from(annotated.height());
    for &[x, y] in points {
        if !(0.0..=w as f32).contains(&x) || !(0.0..=h as f32).contains(&y) {
            continue;
        }
        let x = (x.round() as i64).min(w - 1);
        let y = (y.round() as i64).min(h - 1);
        for delta in -3..=3 {
            for (px, py) in [(x + delta, y), (x, y + delta)] {
                if (0..w).contains(&px) && (0..h).contains(&py) {
                    annotated.put_pixel(px as u32, py as u32, image::Rgb([255, 64, 32]));
                }
            }
        }
    }
    DynamicImage::ImageRgb8(annotated)
}

/// Draw instance-mask outlines and labeled detection rectangles on a copy of the image.
///
/// The outline is the mask's boolean boundary: every covered pixel with at least one uncovered
/// 4-neighbor is drawn in the class color, then the boxes are stroked on top. Masks live in
/// source-image pixels, so no coordinate mapping happens here.
pub fn annotate_segmentation(
    image: &DynamicImage,
    detections: &[SegmentationDetection],
) -> DynamicImage {
    let mut output = image.to_rgb8();
    for detection in detections {
        draw_mask_outline(
            &mut output,
            &detection.mask,
            class_color(detection.class_id),
        );
    }
    for detection in detections {
        let color = class_color(detection.class_id);
        draw_labeled_rect(
            &mut output,
            [
                detection.xmin as u32,
                detection.ymin as u32,
                detection.xmax as u32,
                detection.ymax as u32,
            ],
            color,
            &detection.class_name,
            detection.confidence,
        );
    }
    DynamicImage::ImageRgb8(output)
}

/// Draw a translucent per-class overlay of a source-space semantic mask on a copy of the
/// image.
///
/// Every mask pixel is blended 50/50 with its class color over the overlapping source-image
/// region, so the scene stays visible under the dense map. Pixels outside the overlap (only
/// possible when the mask and image dimensions disagree) are left untouched.
pub fn annotate_semantic(image: &DynamicImage, mask: &SemanticMask) -> DynamicImage {
    let mut output = image.to_rgb8();
    let width = mask.width.min(output.width());
    let height = mask.height.min(output.height());
    if width > 0 {
        use rayon::prelude::*;
        let stride = output.width() as usize * 3;
        output
            .as_mut()
            .par_chunks_exact_mut(stride)
            .take(height as usize)
            .with_min_len(32)
            .enumerate()
            .for_each(|(y, row)| {
                let labels = &mask.data[y * mask.width as usize..][..width as usize];
                for (pixel, &class) in row.as_chunks_mut::<3>().0.iter_mut().zip(labels) {
                    let color = class_color(class as usize);
                    for (channel, overlay) in pixel.iter_mut().zip(color.0) {
                        *channel = ((u16::from(*channel) + u16::from(overlay)) / 2) as u8;
                    }
                }
            });
    }
    DynamicImage::ImageRgb8(output)
}

/// Render a source-space depth map with the viridis colormap.
///
/// Nearer pixels map toward yellow and farther pixels toward dark purple: the map's own
/// minimum maps to `t = 1` and its maximum to `t = 0` (a flat map renders uniform yellow;
/// non-finite pixels render black). The source image is not blended in — depth carries no
/// class identity to overlay.
pub fn annotate_depth(map: &DepthMap) -> DynamicImage {
    let stats = map.stats();
    let span = (stats.max - stats.min).max(f32::EPSILON);
    use rayon::prelude::*;
    let mut output = RgbImage::new(map.width, map.height);
    output
        .as_mut()
        .par_chunks_exact_mut(3)
        .with_min_len(16_384)
        .zip(&map.data)
        .for_each(|(pixel, &value)| {
            if value.is_finite() {
                pixel.copy_from_slice(&viridis(1.0 - (value - stats.min) / span).0);
            }
        });
    DynamicImage::ImageRgb8(output)
}

/// Viridis colormap: perceptually uniform purple-to-teal-to-yellow.
///
/// `t` is clamped to `[0, 1]` and linearly interpolated between nine stops.
fn viridis(t: f32) -> Rgb<u8> {
    const STOPS: [[u8; 3]; 9] = [
        [68, 1, 84],
        [72, 40, 120],
        [62, 83, 160],
        [49, 120, 157],
        [38, 153, 158],
        [50, 183, 148],
        [97, 209, 107],
        [173, 226, 44],
        [253, 231, 37],
    ];
    let t = t.clamp(0.0, 1.0);
    let position = t * (STOPS.len() - 1) as f32;
    let low = position.floor() as usize;
    let high = (low + 1).min(STOPS.len() - 1);
    let fraction = position - low as f32;
    Rgb([
        (f32::from(STOPS[low][0])
            + (f32::from(STOPS[high][0]) - f32::from(STOPS[low][0])) * fraction) as u8,
        (f32::from(STOPS[low][1])
            + (f32::from(STOPS[high][1]) - f32::from(STOPS[low][1])) * fraction) as u8,
        (f32::from(STOPS[low][2])
            + (f32::from(STOPS[high][2]) - f32::from(STOPS[low][2])) * fraction) as u8,
    ])
}

/// Stroke the boundary pixels of a source-space boolean mask.
fn draw_mask_outline(
    image: &mut ImageBuffer<Rgb<u8>, Vec<u8>>,
    mask: &InstanceMask,
    color: Rgb<u8>,
) {
    let width = mask.width as usize;
    let height = mask.height as usize;
    if width == 0 || height == 0 {
        return;
    }
    for y in 0..height {
        let start = y * width;
        let row = &mask.data[start..start + width];
        // The coverage data is public and mutable. Inspect the actual mask, including pixels
        // outside the detection box, while skipping long background stretches cheaply.
        for (block, pixels) in row.chunks(64).enumerate() {
            if !pixels.contains(&true) {
                continue;
            }
            for (i, &covered) in pixels.iter().enumerate() {
                if !covered {
                    continue;
                }
                let x = block * 64 + i;
                if x == 0
                    || !row[x - 1]
                    || x + 1 == width
                    || !row[x + 1]
                    || y == 0
                    || !mask.data[start - width + x]
                    || y + 1 == height
                    || !mask.data[start + width + x]
                {
                    image.put_pixel(x as u32, y as u32, color);
                }
            }
        }
    }
}

fn class_color(class_id: usize) -> Rgb<u8> {
    const PALETTE: [[u8; 3]; 6] = [
        [239, 62, 5],
        [34, 197, 94],
        [59, 130, 246],
        [234, 179, 8],
        [168, 85, 247],
        [236, 72, 153],
    ];
    Rgb(PALETTE[class_id % PALETTE.len()])
}

fn draw_labeled_rect(
    image: &mut ImageBuffer<Rgb<u8>, Vec<u8>>,
    bounds: [u32; 4],
    color: Rgb<u8>,
    class_name: &str,
    confidence: f32,
) {
    let [x1, y1, x2, y2] = bounds;
    draw_rect(image, x1, y1, x2, y2, color);
    draw_label(image, x1, y1, color, class_name, confidence);
}

/// Draw a compact class-colored chip above the box, matching the visual convention used by
/// BoquilaHub. The chip falls inside the image at the top edge and shifts left at the right edge.
fn draw_label(
    image: &mut ImageBuffer<Rgb<u8>, Vec<u8>>,
    x: u32,
    y: u32,
    color: Rgb<u8>,
    class_name: &str,
    confidence: f32,
) {
    use font8x8::{BASIC_FONTS, LATIN_FONTS, UnicodeFonts};

    if image.width() < 16 || image.height() < 12 {
        return;
    }

    let scale = match image.width().min(image.height()) {
        0..=399 => 1,
        400..=899 => 2,
        _ => 3,
    };
    let padding = 2 * scale;
    let advance = 9 * scale;
    let max_chars = ((image.width() - 2 * padding) / advance).max(1) as usize;
    let text = label_text(class_name, confidence, max_chars);
    let text_chars = text.chars().count() as u32;
    let chip_width = (text_chars * advance + 2 * padding).min(image.width());
    let chip_height = 8 * scale + 2 * padding;
    if chip_height > image.height() {
        return;
    }

    let chip_x = x.min(image.width() - chip_width);
    let chip_y = if y >= chip_height {
        y - chip_height
    } else {
        y.min(image.height() - chip_height)
    };
    fill_rect(image, chip_x, chip_y, chip_width, chip_height, color);

    let white = Rgb([255, 255, 255]);
    let mut cursor_x = chip_x + padding;
    for character in text.chars() {
        let glyph = BASIC_FONTS
            .get(character)
            .or_else(|| LATIN_FONTS.get(character))
            .or_else(|| BASIC_FONTS.get('?'))
            .expect("the built-in bitmap font contains a question mark");
        for (row, bits) in glyph.iter().copied().enumerate() {
            for column in 0..8 {
                if bits & (1 << column) == 0 {
                    continue;
                }
                let glyph_x = cursor_x + column * scale;
                let glyph_y = chip_y + padding + row as u32 * scale;
                fill_rect(image, glyph_x, glyph_y, scale, scale, white);
            }
        }
        cursor_x += advance;
    }
}

fn label_text(class_name: &str, confidence: f32, max_chars: usize) -> String {
    let confidence = format!("{confidence:.2}");
    if max_chars <= confidence.len() {
        return confidence.chars().take(max_chars).collect();
    }

    let name_limit = max_chars - confidence.len() - 1;
    let mut name: String = class_name
        .chars()
        .map(|character| {
            if character.is_control() {
                '?'
            } else if character.is_whitespace() {
                ' '
            } else {
                character
            }
        })
        .take(name_limit)
        .collect();
    if class_name.chars().count() > name_limit && name_limit > 0 {
        name.pop();
        name.push('~');
    }
    format!("{name} {confidence}")
}

fn fill_rect(
    image: &mut ImageBuffer<Rgb<u8>, Vec<u8>>,
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    color: Rgb<u8>,
) {
    let right = x.saturating_add(width).min(image.width());
    let bottom = y.saturating_add(height).min(image.height());
    for pixel_y in y..bottom {
        for pixel_x in x..right {
            image.put_pixel(pixel_x, pixel_y, color);
        }
    }
}

fn draw_rect(
    image: &mut ImageBuffer<Rgb<u8>, Vec<u8>>,
    x1: u32,
    y1: u32,
    x2: u32,
    y2: u32,
    color: Rgb<u8>,
) {
    if image.width() == 0 || image.height() == 0 {
        return;
    }
    let (x1, x2) = (x1.min(image.width() - 1), x2.min(image.width() - 1));
    let (y1, y2) = (y1.min(image.height() - 1), y2.min(image.height() - 1));
    if x1 > x2 || y1 > y2 {
        return;
    }
    for x in x1..=x2 {
        image.put_pixel(x, y1, color);
        image.put_pixel(x, y2, color);
    }
    for y in y1..=y2 {
        image.put_pixel(x1, y, color);
        image.put_pixel(x2, y, color);
    }
}

/// Class names in the Cityscapes-19 order used by the YOLO26-sem checkpoints.
///
/// Taken from Ultralytics' `cityscapes.yaml` (AGPL-3.0): the training label ids 0-18 map to
/// these names in order, with the source-dataset `ignore_label` pixels excluded from the loss.
pub const CITYSCAPES_CLASSES: [&str; 19] = [
    "road",
    "sidewalk",
    "building",
    "wall",
    "fence",
    "pole",
    "traffic light",
    "traffic sign",
    "vegetation",
    "terrain",
    "sky",
    "person",
    "rider",
    "car",
    "truck",
    "bus",
    "train",
    "motorcycle",
    "bicycle",
];

/// Class names in the standard COCO-80 order used by the pretrained weights.
pub const COCO_CLASSES: [&str; 80] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
];

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "pretrained")]
    use crate::models::{yolo26::Yolo26NPointConfig, yolox::Yolox};
    use crate::runtime::Segmenter;

    #[cfg(feature = "pretrained")]
    #[test]
    fn point_burnpack_restores_the_trained_grid() {
        use burn_store::{BurnpackStore, HalfPrecisionAdapter, ModuleSnapshot};

        std::thread::Builder::new()
            .stack_size(32 * 1024 * 1024)
            .spawn(|| {
                let device = Device::flex();
                for (metadata, pixels) in [(None, 8), (Some("2"), 2)] {
                    let stride = PointStride::new(pixels).unwrap();
                    let model = Yolo26NPointConfig.init_with_stride(stride, &device);
                    let mut store = BurnpackStore::from_bytes(None)
                        .metadata("montgomery.model", "yolo26n-point")
                        .with_to_adapter(HalfPrecisionAdapter::new());
                    if let Some(value) = metadata {
                        store = store.metadata("montgomery.point-stride", value);
                    }
                    model.save_into(&mut store).unwrap();
                    let predictor =
                        Predictor::new_from_bytes(&store.get_bytes().unwrap()[..]).unwrap();
                    assert_eq!(predictor.task(), ModelTask::PointDetection);
                    assert_eq!(predictor.point_stride(), Some(stride));
                    let RuntimeModel::PointDetection(model) = predictor.model else {
                        unreachable!()
                    };
                    let out = model.forward_points(Tensor::zeros([1, 3, 32, 64], &device));
                    assert_eq!(
                        out.heatmap.dims(),
                        [1, 1, 32 / stride.pixels(), 64 / stride.pixels()]
                    );
                }
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn image_tensor_uses_only_visible_rgb_pixels() {
        let rgb = image::RgbImage::from_raw(2, 1, vec![1, 2, 3, 4, 5, 6, 99]).unwrap();
        let tensor = image_to_tensor(DynamicImage::ImageRgb8(rgb), &Device::flex());
        assert_eq!(
            tensor.into_data(),
            TensorData::new(vec![1.0_f32, 4.0, 2.0, 5.0, 3.0, 6.0], [3, 1, 2])
        );
    }

    #[cfg(feature = "gpu")]
    #[test]
    #[ignore = "requires a WGPU device"]
    fn wgpu_rgb_byte_upload_matches_the_host_tensor() {
        let bytes = (0..5 * 19 * 3 + 2).map(|i| (i * 97) as u8).collect();
        let image = DynamicImage::ImageRgb8(image::RgbImage::from_raw(5, 19, bytes).unwrap());
        let expected = image_to_tensor(image.clone(), &Device::flex()).into_data();
        let actual = image_to_tensor(image, &default_wgpu_device().0).into_data();
        assert_eq!(actual, expected);
    }

    #[test]
    fn segmentation_box_branch_matches_the_full_head_for_custom_classes() {
        std::thread::Builder::new()
            .stack_size(32 * 1024 * 1024)
            .spawn(|| {
                let device = Device::flex();
                let classes = 83;
                let pixels: Vec<f32> = (0..3 * 32 * 64).map(|i| (i % 251) as f32 / 255.0).collect();
                let input = Tensor::from_data(
                    burn::tensor::TensorData::new(pixels, [1, 3, 32, 64]),
                    &device,
                );
                let check = |(boxes, scores): (Tensor<3>, Tensor<3>),
                             expected_boxes: Tensor<3>,
                             expected_scores: Tensor<3>| {
                    assert_eq!(scores.dims()[2], classes);
                    assert_eq!(boxes.into_data(), expected_boxes.into_data());
                    assert_eq!(scores.into_data(), expected_scores.into_data());
                };
                {
                    let model =
                        crate::models::yolov8::Yolov8SegNConfig.init_with_classes(classes, &device);
                    let full = model.segment(input.clone());
                    check(model.detect(input.clone()), full.boxes, full.scores);
                }
                {
                    let model =
                        crate::models::yolo11::Yolo11SegNConfig.init_with_classes(classes, &device);
                    let full = model.segment(input.clone());
                    check(model.detect(input.clone()), full.boxes, full.scores);
                }
                let model =
                    crate::models::yolo26::Yolo26SegNConfig.init_with_classes(classes, &device);
                let full = model.segment(input.clone());
                check(model.detect(input), full.boxes, full.scores);
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[cfg(feature = "pretrained")]
    #[test]
    #[ignore = "requires yolo26n-seg.bpk"]
    fn batched_segmentation_matches_single_images_with_mixed_aspect_ratios() {
        let model = Predictor::from_checkpoint(
            ModelId::Yolo26NSeg,
            "yolo26n-seg.bpk",
            PredictOptions::default(),
        )
        .unwrap();
        let image = image::open("docs/dog_bike_man.jpg").unwrap();
        let images = [image.clone(), image.rotate90(), image.fliph()];
        assert!(model.predict_segmentation_batch(&[]).unwrap().is_empty());
        let batch = model.predict_segmentation_batch(&images).unwrap();
        assert_eq!(batch.len(), images.len());
        assert!(!batch[0].is_empty());
        for (images_masks, image) in batch.iter().zip(&images) {
            let single = model.predict_segmentation(image).unwrap();
            assert_eq!(single.len(), images_masks.len());
            for (a, b) in images_masks.iter().zip(&single) {
                assert_eq!(
                    (a.class_id, a.mask.width, a.mask.height),
                    (b.class_id, b.mask.width, b.mask.height)
                );
                assert!((a.confidence - b.confidence).abs() < 1e-4);
                for (left, right) in [
                    (a.xmin, b.xmin),
                    (a.ymin, b.ymin),
                    (a.xmax, b.xmax),
                    (a.ymax, b.ymax),
                ] {
                    assert!((left - right).abs() < 0.05);
                }
                let mut mismatch = 0;
                let mut area = 0;
                for (&left, &right) in a.mask.data.iter().zip(&b.mask.data) {
                    mismatch += usize::from(left != right);
                    area += usize::from(left || right);
                }
                assert!(
                    mismatch <= 1 + area / 1000,
                    "{mismatch} different pixels across {area}"
                );
            }
        }
    }

    #[test]
    fn batched_mask_decode_gathers_each_images_survivors_and_repeated_anchors() {
        let device = Device::flex();
        let data = |shape: [usize; 3], values: Vec<f32>| {
            Tensor::from_data(TensorData::new(values, shape), &device)
        };
        let head = crate::models::yolo26::segmentation::SegmentOutput {
            decoded: crate::models::yolo26::head::DecodedPredictions {
                boxes: data([3, 3, 4], (0..36).map(|v| v as f32).collect()),
                scores: data(
                    [3, 3, 2],
                    vec![
                        0., 0., 0.9, 0.8, 0., 0., 0., 0., 0., 0., 0., 0.7, 0., 0., 0., 0., 0., 0.,
                    ],
                ),
            },
            coefficients: data([3, 2, 3], (0..18).map(|v| v as f32).collect()),
            prototypes: Tensor::from_data(
                TensorData::new((0..6).map(|v| v as f32).collect(), [3, 2, 1, 1]),
                &device,
            ),
        };
        let output = decode_segmentation(head.into(), Selection::EndToEnd(3), 0.45, 0.5);
        assert_eq!(
            output.candidates.iter().map(Vec::len).collect::<Vec<_>>(),
            [2, 1, 0]
        );
        assert_eq!(output.candidates[0][0].anchor, 1);
        assert_eq!(output.candidates[0][1].anchor, 1);
        assert_eq!(output.candidates[1][0].anchor, 2);
        assert_eq!(output.candidates[0][0].bbox.xmin, 4.0);
        assert_eq!(output.candidates[1][0].bbox.xmin, 20.0);
        assert_eq!(
            output.coefficients,
            [vec![1., 1., 4., 4.], vec![8., 11.], vec![]]
        );
        assert_eq!(output.prototypes, [0., 1., 2., 3., 4., 5.]);
    }

    #[test]
    fn classic_mask_selection_preserves_anchor_and_total_order_class_ties() {
        let device = Device::flex();
        // Anchors 0 and 1 choose the last tied class, and overlap. Negative NaN ranks
        // below numbers, positive NaN above them, and +0 above -0.
        let rows = [[
            [0.8, 0.1, 0.8],
            [0.7, 0.1, 0.7],
            [-f32::NAN, -0.0, 0.0],
            [0.5, f32::NAN, 0.5],
            [0.0, 0.9, 0.0],
        ]];
        let head = crate::models::yolo11::SegmentOutput {
            boxes: Tensor::from_data(
                [[
                    [0.0, 0.0, 2.0, 2.0],
                    [0.0, 0.0, 2.0, 2.0],
                    [4.0, 4.0, 2.0, 2.0],
                    [8.0, 8.0, 2.0, 2.0],
                    [12.0, 12.0, 2.0, 2.0],
                ]],
                &device,
            ),
            scores: Tensor::from_data(rows, &device),
            coefficients: Tensor::zeros([1, 1, 5], &device),
            prototypes: Tensor::zeros([1, 1, 2, 2], &device),
        };
        let boxes = classic_mask_boxes(head.boxes.clone(), head.scores.clone(), 0.5, 0.0);
        let out = decode_segmentation(head.into(), Selection::Classic, 0.5, 0.0);
        assert_eq!(
            boxes[0]
                .iter()
                .enumerate()
                .flat_map(|(class, group)| group.iter().map(move |b| (
                    class,
                    b.xmin.to_bits(),
                    b.confidence.to_bits()
                )))
                .collect::<Vec<_>>(),
            out.candidates[0]
                .iter()
                .map(|candidate| (
                    candidate.class_id,
                    candidate.bbox.xmin.to_bits(),
                    candidate.bbox.confidence.to_bits()
                ))
                .collect::<Vec<_>>()
        );
        let selected = out.candidates[0]
            .iter()
            .map(|candidate| {
                (
                    candidate.class_id,
                    candidate.anchor,
                    candidate.bbox.confidence.to_bits(),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            selected,
            [
                (1, 3, f32::NAN.to_bits()),
                (1, 4, 0.9_f32.to_bits()),
                (2, 0, 0.8_f32.to_bits()),
                (2, 2, 0.0_f32.to_bits())
            ]
        );
    }

    #[test]
    fn end_to_end_selection_retains_multiple_classes_and_threshold_equality() {
        let device = Device::flex();
        let scores = Tensor::from_data(
            [[
                [0.9, 0.92, f32::NAN],
                [0.92, 0.1, 0.1],
                [0.8, 0.91, 0.1],
                [0.93, 0.95, 0.0],
            ]],
            &device,
        );
        let boxes = Tensor::from_data(
            [[
                [0.0, 0.0, 1.0, 1.0],
                [1.0, 0.0, 2.0, 1.0],
                [2.0, 0.0, 3.0, 1.0],
                [3.0, 0.0, 4.0, 1.0],
            ]],
            &device,
        );
        let detections = end2end_topk_detections(boxes, scores, 4, 0.92);
        assert_eq!(
            detections[0][0].iter().map(|b| b.xmin).collect::<Vec<_>>(),
            [3.0, 1.0]
        );
        assert_eq!(
            detections[0][1].iter().map(|b| b.xmin).collect::<Vec<_>>(),
            [3.0, 0.0]
        );
        assert!(detections[0][2].is_empty());
    }

    #[test]
    fn selects_nearest_benchmark_percentiles() {
        let samples = [1.0, 2.0, 3.0, 4.0, 5.0];
        assert_eq!(benchmark_percentile(&samples, 0.50), 3.0);
        assert_eq!(benchmark_percentile(&samples, 0.95), 5.0);
    }

    #[test]
    fn semantic_postprocess_argmaxes_upsampled_logits_through_identity_letterbox() {
        // A 64 px square source letterboxes to itself (scale 1, no padding), so the mask is
        // the argmax of the 8x-upsampled logits at source resolution.
        let source = DynamicImage::new_rgb8(64, 64);
        let prepared = LetterboxedImage::ultralytics(&source, 64, 32);
        assert_eq!(prepared.image().width(), 64);
        assert_eq!(prepared.image().height(), 64);

        // Uniform logits: every pixel takes the strongest class.
        let logits = SemanticLogitsCpu {
            num_classes: 3,
            width: 8,
            height: 8,
            data: [0.0_f32; 64]
                .into_iter()
                .chain([1.0; 64])
                .chain([5.0; 64])
                .collect(),
        };
        let mask = source_semantic_mask(&logits, 64, 64, &prepared);
        assert_eq!((mask.width, mask.height), (64, 64));
        assert!(mask.data.iter().all(|pixel| *pixel == 2));
        assert_eq!(mask.pixels_for_class(2), 64 * 64);
        assert_eq!(mask.class_histogram(3), vec![0, 0, 64 * 64]);

        // A single strong spike still wins its own neighborhood after bilinear spreading.
        let mut spike = vec![0.0_f32; 3 * 64];
        spike[2 * 64 + 3 * 8 + 3] = 100.0;
        let logits = SemanticLogitsCpu {
            num_classes: 3,
            width: 8,
            height: 8,
            data: spike,
        };
        let mask = source_semantic_mask(&logits, 64, 64, &prepared);
        // Logits cell (3, 3) covers canvas pixels 24..32 in both axes; the center must win.
        assert_eq!(mask.data[28 * 64 + 28], 2);
        // Far corners stay with class 0 (all-zero tie breaks to the first maximum).
        assert_eq!(mask.data[0], 0);
        assert_eq!(mask.data[63 * 64 + 63], 0);
    }

    #[test]
    fn semantic_postprocess_crops_padding_before_mapping_to_source() {
        // A 100x60 source at 64 px input letterboxes to a 64x64 canvas with 13 px top and
        // bottom padding (scale 0.64, resized 64x38), exercising the crop + downsample path.
        let source = DynamicImage::new_rgb8(100, 60);
        let prepared = LetterboxedImage::ultralytics(&source, 64, 32);
        assert_eq!(prepared.image().width(), 64);
        assert_eq!(prepared.image().height(), 64);
        let (scale, pad_x, pad_y) = prepared.letterbox_geometry();
        assert_eq!((pad_x, pad_y), (0.0, 13.0));
        assert!((scale - 0.64).abs() < 1e-6);

        // Uniform logits: padding must not leak into the map; every source pixel wins.
        let logits = SemanticLogitsCpu {
            num_classes: 2,
            width: 8,
            height: 8,
            data: [0.0_f32; 64].into_iter().chain([5.0; 64]).collect(),
        };
        let mask = source_semantic_mask(&logits, 64, 64, &prepared);
        assert_eq!((mask.width, mask.height), (100, 60));
        assert!(mask.data.iter().all(|pixel| *pixel == 1));
    }

    #[test]
    fn dense_maps_match_two_bilinear_resizes_with_asymmetric_padding() {
        let prepared = LetterboxedImage::ultralytics(&DynamicImage::new_rgb8(5, 3), 8, 8);
        // A 3x2 plane is resized to 8x8, cropped to rows [1,6), then resized to 5x3.
        let plane = vec![1., -2., 3., -3., 2., -1.];
        let depth = DepthMapCpu {
            width: 3,
            height: 2,
            data: plane.clone(),
        };
        let expected = [
            0.783333, -0.233333, -1.145833, 0.966667, 2.745833, -0.5, -0.5, -0.3125, 0.7, 1.4625,
            -2.104167, -0.833333, 0.729167, 0.366667, -0.141667,
        ];
        for (actual, expected) in source_depth_map(&depth, 8, 8, &prepared)
            .data
            .iter()
            .zip(expected)
        {
            assert!((actual - expected).abs() < 2e-6);
        }
        let mut logits = SemanticLogitsCpu {
            width: 3,
            height: 2,
            num_classes: 1,
            data: plane,
        };
        assert_eq!(
            source_semantic_mask(&logits, 8, 8, &prepared).data,
            [1, 0, 0, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 0]
        );
        logits.data.extend([0.5, 1.5, -1., 2., -3., 3.]);
        logits.num_classes = 2;
        assert_eq!(
            source_semantic_mask(&logits, 8, 8, &prepared).data,
            [0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 0, 1, 1]
        );
    }

    #[test]
    fn depth_postprocess_keeps_float_meters_through_identity_letterbox() {
        // A 64 px square source letterboxes to itself (scale 1, no padding). A stride-4
        // constant plane must survive the upsample round trip unchanged.
        let source = DynamicImage::new_rgb8(64, 64);
        let prepared = LetterboxedImage::ultralytics(&source, 64, 32);
        let depth = DepthMapCpu {
            width: 16,
            height: 16,
            data: vec![3.5; 256],
        };
        let map = source_depth_map(&depth, 64, 64, &prepared);
        assert_eq!((map.width, map.height), (64, 64));
        assert!(map.data.iter().all(|value| (*value - 3.5).abs() < 1e-5));
        assert_eq!(map.stats().mean, 3.5);
    }

    #[test]
    fn depth_postprocess_crops_padding_before_mapping_to_source() {
        // Same padded geometry as the semantic crop test: 100x60 at 64 px input lands on a
        // 64x64 canvas with 13 px top and bottom padding.
        let source = DynamicImage::new_rgb8(100, 60);
        let prepared = LetterboxedImage::ultralytics(&source, 64, 32);
        let (scale, pad_x, pad_y) = prepared.letterbox_geometry();
        assert_eq!((pad_x, pad_y), (0.0, 13.0));
        assert!((scale - 0.64).abs() < 1e-6);

        // A ramp across the logits plane must stay finite and ordered after the crop and
        // downsample; padding must not leak into the map.
        let depth = DepthMapCpu {
            width: 16,
            height: 16,
            data: (0..256).map(|index| index as f32).collect(),
        };
        let map = source_depth_map(&depth, 64, 64, &prepared);
        assert_eq!((map.width, map.height), (100, 60));
        assert!(map.data.iter().all(|value| value.is_finite()));
        let stats = map.stats();
        assert!(stats.min >= 0.0 && stats.max <= 255.0 && stats.min < stats.max);
    }

    #[test]
    fn annotation_labels_include_name_and_confidence_and_fit_the_canvas() {
        assert_eq!(label_text("person", 0.876, usize::MAX), "person 0.88");
        assert_eq!(label_text("motorcycle", 0.5, 8), "mo~ 0.50");

        let color = class_color(0);
        let mut image = ImageBuffer::from_pixel(200, 100, Rgb([0, 0, 0]));
        draw_label(&mut image, 190, 20, color, "person", 0.9);

        // The 103 px chip is shifted left so it remains fully visible at the right edge.
        assert_eq!(*image.get_pixel(97, 8), color);
        assert!(
            image
                .enumerate_pixels()
                .any(|(_, _, pixel)| *pixel == Rgb([255, 255, 255])),
            "label text should be drawn in white"
        );
    }

    /// Check that the production YOLOX artifact preserves the direct official-checkpoint result.
    /// Requires the external checkpoint and generated artifact under `.montgomery-local/`.
    #[cfg(feature = "pretrained")]
    #[test]
    #[ignore]
    fn yolox_nano_burnpack_matches_official_checkpoint_end_to_end() {
        let worker = std::thread::Builder::new()
            .stack_size(64 * 1024 * 1024)
            .spawn(|| {
                let device = Device::flex();
                let mut official = Yolox::yolox_nano(COCO_CLASSES.len(), &device);
                official
                    .load_pytorch_weights(models::golden::path("checkpoints/yolox_nano.pth"))
                    .unwrap();
                let mut artifact = Yolox::yolox_nano(COCO_CLASSES.len(), &device);
                artifact
                    .load_burnpack_weights(models::golden::burnpack("yolox-nano"))
                    .unwrap();

                let image = image::open("docs/dog_bike_man.jpg").unwrap();
                let prepared = LetterboxedImage::yolox(&image, 416);
                let input = image_to_tensor(prepared.image().clone(), &device).unsqueeze::<4>();
                let flatten = |batches: Vec<Vec<Vec<BoundingBox>>>| {
                    batches
                        .into_iter()
                        .next()
                        .unwrap()
                        .into_iter()
                        .enumerate()
                        .flat_map(|(class_id, boxes)| {
                            boxes.into_iter().map(move |bbox| (class_id, bbox))
                        })
                        .collect::<Vec<_>>()
                };
                let expected =
                    flatten(run_classic_detections(&official, input.clone(), 0.45, 0.25));
                let actual = flatten(run_classic_detections(&artifact, input, 0.45, 0.25));

                let classes = actual
                    .iter()
                    .map(|(class_id, _)| COCO_CLASSES[*class_id])
                    .collect::<std::collections::HashSet<_>>();
                assert!(
                    actual.len() <= 10,
                    "unexpectedly dense YOLOX output: {}",
                    actual.len()
                );
                for expected in ["person", "bicycle", "dog"] {
                    assert!(
                        classes.contains(expected),
                        "YOLOX missed {expected}: {classes:?}"
                    );
                }

                // The common f16 artifact policy can move candidates across the confidence and
                // NMS cutoffs. Require bidirectional agreement for the stable subset instead.
                for (name, references, candidates) in [
                    ("official", &expected[..], &actual[..]),
                    ("artifact", &actual[..], &expected[..]),
                ] {
                    for (class_id, reference) in references
                        .iter()
                        .filter(|(_, item)| item.confidence >= 0.65)
                    {
                        let matched = candidates.iter().any(|(candidate_class, candidate)| {
                            candidate_class == class_id
                                && (candidate.confidence - reference.confidence).abs() <= 0.03
                                && test_box_iou(
                                    (
                                        reference.xmin,
                                        reference.ymin,
                                        reference.xmax,
                                        reference.ymax,
                                    ),
                                    (
                                        candidate.xmin,
                                        candidate.ymin,
                                        candidate.xmax,
                                        candidate.ymax,
                                    ),
                                ) >= 0.90
                        });
                        assert!(
                            matched,
                            "no {name} match for class {class_id}, confidence {}",
                            reference.confidence
                        );
                    }
                }
            })
            .unwrap();
        worker.join().unwrap();
    }

    fn test_box_iou(a: (f32, f32, f32, f32), b: (f32, f32, f32, f32)) -> f32 {
        let width = (a.2.min(b.2) - a.0.max(b.0)).max(0.0);
        let height = (a.3.min(b.3) - a.1.max(b.1)).max(0.0);
        let intersection = width * height;
        let area_a = (a.2 - a.0) * (a.3 - a.1);
        let area_b = (b.2 - b.0) * (b.3 - b.1);
        intersection / (area_a + area_b - intersection)
    }

    /// Compare the seg runtime end to end against the official Ultralytics prediction on the
    /// reference image, including per-detection mask IoU in source-image space. Run the
    /// generator first:
    /// `uv run --project tools tools/export_yolo11_seg_e2e.py .montgomery-local/<id>.pt docs/dog_bike_man.jpg
    /// .montgomery-local --model <id>`
    #[cfg(feature = "pretrained")]
    macro_rules! seg_e2e_test {
        ($fn_name:ident, $model_id:expr, $id:literal) => {
            #[test]
            #[ignore]
            fn $fn_name() {
                let expected_path = models::golden::path(concat!($id, "-e2e-expected.json"));
                assert!(
                    expected_path.exists(),
                    "generate the official expectation with tools/export_yolo11_seg_e2e.py first"
                );
                #[derive(serde::Deserialize)]
                struct Expected {
                    detections: Vec<ExpectedDetection>,
                }
                #[derive(serde::Deserialize)]
                struct ExpectedDetection {
                    class_id: usize,
                    class_name: String,
                    confidence: f32,
                    box_xyxy_px: [f32; 4],
                    mask_file: String,
                }

                let expected: Expected =
                    serde_json::from_slice(&std::fs::read(&expected_path).unwrap()).unwrap();
                let checkpoint = models::golden::burnpack($id);
                assert!(
                    checkpoint.exists(),
                    "pack the {} artifact with pack-weights first",
                    $id
                );
                let predictor =
                    Predictor::from_checkpoint($model_id, checkpoint, Default::default()).unwrap();
                let (image, detections) = predictor
                    .predict_segmentation_path("docs/dog_bike_man.jpg")
                    .unwrap();
                let _ = image;
                assert_eq!(
                    detections.len(),
                    expected.detections.len(),
                    "detection count differs from Ultralytics"
                );

                let mut used = vec![false; expected.detections.len()];
                for detection in &detections {
                    // Match by class and best box IoU (both sides use the same decode, so the
                    // boxes are near-identical; the matching tolerates ordering).
                    let (index, match_iou) = expected
                        .detections
                        .iter()
                        .enumerate()
                        .filter(|(index, candidate)| {
                            !used[*index] && candidate.class_id == detection.class_id
                        })
                        .map(|(index, candidate)| {
                            (
                                index,
                                test_box_iou(
                                    (
                                        detection.xmin,
                                        detection.ymin,
                                        detection.xmax,
                                        detection.ymax,
                                    ),
                                    (
                                        candidate.box_xyxy_px[0],
                                        candidate.box_xyxy_px[1],
                                        candidate.box_xyxy_px[2],
                                        candidate.box_xyxy_px[3],
                                    ),
                                ),
                            )
                        })
                        .max_by(|a, b| a.1.total_cmp(&b.1))
                        .unwrap_or_else(|| {
                            panic!(
                                "no unmatched Ultralytics detection for {}",
                                detection.class_name
                            )
                        });
                    assert!(match_iou > 0.9, "box match IoU too low: {match_iou}");
                    used[index] = true;
                    let candidate = &expected.detections[index];

                    // Ultralytics' end2end (one2one) heads keep near-duplicate detections that
                    // classic NMS would suppress. The scores of those weak duplicates sit deep in
                    // the top-k near-tie region where f16 rounding reorders membership, so their
                    // confidence can move by far more than rounding on a stable detection (0.09
                    // observed on yolo26l-seg); duplicates are exempt from the confidence gate but
                    // still pass through the IoU and mask gates below.
                    let is_near_duplicate =
                        expected
                            .detections
                            .iter()
                            .enumerate()
                            .any(|(other, strong)| {
                                other != index
                                    && strong.class_id == candidate.class_id
                                    && strong.confidence > candidate.confidence
                                    && test_box_iou(
                                        (
                                            candidate.box_xyxy_px[0],
                                            candidate.box_xyxy_px[1],
                                            candidate.box_xyxy_px[2],
                                            candidate.box_xyxy_px[3],
                                        ),
                                        (
                                            strong.box_xyxy_px[0],
                                            strong.box_xyxy_px[1],
                                            strong.box_xyxy_px[2],
                                            strong.box_xyxy_px[3],
                                        ),
                                    ) >= 0.9
                            });
                    let confidence_delta = (detection.confidence - candidate.confidence).abs();
                    // f16 weight rounding shifts sigmoid scores by up to ~1% relative on the
                    // end-to-end heads (observed worst case 0.009 absolute on yolo26n-seg's dog);
                    // box IoU, the per-edge deltas, and the mask IoU below are the parity gates.
                    if !is_near_duplicate {
                        assert!(
                            confidence_delta <= 1.5e-2,
                            "{} confidence: {} vs {}",
                            detection.class_name,
                            detection.confidence,
                            candidate.confidence
                        );
                    }
                    // f16 weight rounding can flip a sharp (multi-peak) DFL side distribution and
                    // move a single box edge by a couple of pixels (observed worst case ~2.8 px);
                    // box IoU stays high and the mask IoU below is the real parity gate.
                    let box_iou = test_box_iou(
                        (
                            detection.xmin,
                            detection.ymin,
                            detection.xmax,
                            detection.ymax,
                        ),
                        (
                            candidate.box_xyxy_px[0],
                            candidate.box_xyxy_px[1],
                            candidate.box_xyxy_px[2],
                            candidate.box_xyxy_px[3],
                        ),
                    );
                    assert!(
                        box_iou >= 0.98,
                        "{} box IoU {box_iou} below 0.98",
                        detection.class_name
                    );
                    for (actual, expected_edge) in [
                        detection.xmin,
                        detection.ymin,
                        detection.xmax,
                        detection.ymax,
                    ]
                    .iter()
                    .zip(candidate.box_xyxy_px.iter())
                    {
                        assert!(
                            (actual - expected_edge).abs() <= 3.5,
                            "{} box edge {actual} vs {expected_edge}",
                            detection.class_name
                        );
                    }

                    let official = image::open(models::golden::path(&candidate.mask_file))
                        .unwrap()
                        .into_luma8();
                    assert_eq!(official.width(), detection.mask.width);
                    assert_eq!(official.height(), detection.mask.height);
                    let mut intersection = 0_u64;
                    let mut union = 0_u64;
                    for (actual, expected_pixel) in
                        detection.mask.data.iter().zip(official.pixels())
                    {
                        let expected_pixel = expected_pixel[0] > 0;
                        match (*actual, expected_pixel) {
                            (true, true) => intersection += 1,
                            (true, false) | (false, true) => union += 1,
                            (false, false) => {}
                        }
                    }
                    let mask_iou = intersection as f64 / (intersection + union) as f64;
                    println!(
                        "{:<14} conf={:.3} mask_px={} mask_IoU={:.4}",
                        detection.class_name,
                        detection.confidence,
                        detection.mask.data.iter().filter(|pixel| **pixel).count(),
                        mask_iou
                    );
                    // Small masks (hundreds of pixels) are dominated by their boundary: a couple
                    // of f16-rounded logit flips move their IoU far more than on an
                    // object-sized mask (0.92 observed on yolo26x-seg's 313-px "tie"). Tiny masks
                    // get a relaxed 0.85 gate; the 0.95 gate applies to object-sized masks.
                    let mask_iou_gate =
                        if detection.mask.data.iter().filter(|pixel| **pixel).count() < 2000 {
                            0.85
                        } else {
                            0.95
                        };
                    assert!(
                        mask_iou >= mask_iou_gate,
                        "{} mask IoU {mask_iou} below {mask_iou_gate}",
                        detection.class_name
                    );
                }

                // Every non-duplicate official detection at conf >= 0.55 must still be matched by
                // the runtime (see the duplicate exemption inside the loop above).
                let is_unmatched_duplicate = |index: usize| {
                    expected
                        .detections
                        .iter()
                        .enumerate()
                        .any(|(other, strong)| {
                            other != index
                                && strong.class_id == expected.detections[index].class_id
                                && strong.confidence > expected.detections[index].confidence
                                && test_box_iou(
                                    (
                                        expected.detections[index].box_xyxy_px[0],
                                        expected.detections[index].box_xyxy_px[1],
                                        expected.detections[index].box_xyxy_px[2],
                                        expected.detections[index].box_xyxy_px[3],
                                    ),
                                    (
                                        strong.box_xyxy_px[0],
                                        strong.box_xyxy_px[1],
                                        strong.box_xyxy_px[2],
                                        strong.box_xyxy_px[3],
                                    ),
                                ) >= 0.9
                        })
                };
                for (index, candidate) in expected.detections.iter().enumerate() {
                    if !used[index]
                        && candidate.confidence >= 0.55
                        && !is_unmatched_duplicate(index)
                    {
                        panic!(
                            "strong Ultralytics detection {} at conf {:.3} was not matched",
                            candidate.class_name, candidate.confidence
                        );
                    }
                }
            }
        };
    }

    seg_e2e_test!(
        yolo11n_seg_matches_ultralytics_end_to_end,
        ModelId::Yolo11NSeg,
        "yolo11n-seg"
    );
    seg_e2e_test!(
        yolo11s_seg_matches_ultralytics_end_to_end,
        ModelId::Yolo11SSeg,
        "yolo11s-seg"
    );
    seg_e2e_test!(
        yolo11m_seg_matches_ultralytics_end_to_end,
        ModelId::Yolo11MSeg,
        "yolo11m-seg"
    );
    seg_e2e_test!(
        yolo11l_seg_matches_ultralytics_end_to_end,
        ModelId::Yolo11LSeg,
        "yolo11l-seg"
    );
    seg_e2e_test!(
        yolo11x_seg_matches_ultralytics_end_to_end,
        ModelId::Yolo11XSeg,
        "yolo11x-seg"
    );
    seg_e2e_test!(
        yolov8n_seg_matches_ultralytics_end_to_end,
        ModelId::Yolov8NSeg,
        "yolov8n-seg"
    );
    seg_e2e_test!(
        yolov8s_seg_matches_ultralytics_end_to_end,
        ModelId::Yolov8SSeg,
        "yolov8s-seg"
    );
    seg_e2e_test!(
        yolov8m_seg_matches_ultralytics_end_to_end,
        ModelId::Yolov8MSeg,
        "yolov8m-seg"
    );
    seg_e2e_test!(
        yolov8l_seg_matches_ultralytics_end_to_end,
        ModelId::Yolov8LSeg,
        "yolov8l-seg"
    );
    seg_e2e_test!(
        yolov8x_seg_matches_ultralytics_end_to_end,
        ModelId::Yolov8XSeg,
        "yolov8x-seg"
    );
    seg_e2e_test!(
        yolo26n_seg_matches_ultralytics_end_to_end,
        ModelId::Yolo26NSeg,
        "yolo26n-seg"
    );
    seg_e2e_test!(
        yolo26s_seg_matches_ultralytics_end_to_end,
        ModelId::Yolo26SSeg,
        "yolo26s-seg"
    );
    seg_e2e_test!(
        yolo26m_seg_matches_ultralytics_end_to_end,
        ModelId::Yolo26MSeg,
        "yolo26m-seg"
    );
    seg_e2e_test!(
        yolo26l_seg_matches_ultralytics_end_to_end,
        ModelId::Yolo26LSeg,
        "yolo26l-seg"
    );
    seg_e2e_test!(
        yolo26x_seg_matches_ultralytics_end_to_end,
        ModelId::Yolo26XSeg,
        "yolo26x-seg"
    );
}
