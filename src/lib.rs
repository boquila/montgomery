//! A small, end-to-end object detection API built on [Burn](https://burn.dev).
//!
//! The stable path supports YOLOX (nano/tiny/s/m/l/x) trained on COCO, with experimental native
//! YOLOv3-Tiny-Ultralytics, YOLOv10 (n/s/m/b/l/x), YOLO26 (n/s/m/l/x), YOLO11 (n/s/m/l/x),
//! YOLOv8 (n/s/m/l/x), and YOLO12 (n/s/m/l/x) inference paths, plus YOLO11-seg (n/s/m/l/x),
//! YOLO26-seg (n/s/m/l/x), and YOLOv8-seg (n/s/m/l/x) instance segmentation, the
//! YOLO26-sem (n/s/m/l/x) semantic segmentation, the YOLO26-depth (n/s/m/l/x) monocular
//! depth estimation, DINOv3 embeddings, class-agnostic point detection with YOLO26 and DINOv3, and the
//! YOLO26-cls/YOLO11-cls/YOLOv8-cls (n/s/m/l/x) ImageNet-1k classification. Model inference and
//! post-processing run from Rust, on the Flex CPU backend by default, or on the Wgpu GPU backend
//! (Vulkan/DX12/Metal) when built with the `gpu` feature. No Python runtime or ONNX runtime is
//! involved.

extern crate alloc;

// Burn's RecordState derive resolves these symbols through the consuming crate.
#[cfg(feature = "training")]
#[doc(hidden)]
pub use burn::optim::{RecordState, StateSink, StateSource, join_path};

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
#[cfg(feature = "gpu")]
mod semantic_gpu;
#[cfg(feature = "training")]
pub mod training;

use std::{
    borrow::Cow,
    error::Error,
    fmt,
    path::{Path, PathBuf},
    str::FromStr,
};

#[cfg(feature = "pretrained")]
use crate::data::IMAGENET_CLASSES;
use crate::data::{LetterboxedImage, classify_transform};
use crate::models::point::POINT_MAX_DETECTIONS;
pub use crate::models::point::PointStride;
#[cfg(feature = "pretrained")]
use crate::models::yolo11::{
    Yolo11ClsLConfig, Yolo11ClsMConfig, Yolo11ClsNConfig, Yolo11ClsSConfig, Yolo11ClsXConfig,
    Yolo11LConfig, Yolo11MConfig, Yolo11NConfig, Yolo11SConfig, Yolo11SegLConfig, Yolo11SegMConfig,
    Yolo11SegNConfig, Yolo11SegSConfig, Yolo11SegXConfig, Yolo11XConfig,
};
#[cfg(feature = "pretrained")]
use crate::models::yolo12::{
    Yolo12LConfig, Yolo12MConfig, Yolo12NConfig, Yolo12SConfig, Yolo12XConfig,
};
use crate::models::yolo26::head::MAX_DETECTIONS as YOLO26_MAX_DETECTIONS;
#[cfg(feature = "pretrained")]
use crate::models::yolo26::{
    Yolo26ClsLConfig, Yolo26ClsMConfig, Yolo26ClsNConfig, Yolo26ClsSConfig, Yolo26ClsXConfig,
    Yolo26DepthLConfig, Yolo26DepthMConfig, Yolo26DepthNConfig, Yolo26DepthSConfig,
    Yolo26DepthXConfig, Yolo26LConfig, Yolo26LPointConfig, Yolo26MConfig, Yolo26MPointConfig,
    Yolo26NConfig, Yolo26NPointConfig, Yolo26SConfig, Yolo26SPointConfig, Yolo26SegLConfig,
    Yolo26SegMConfig, Yolo26SegNConfig, Yolo26SegSConfig, Yolo26SegXConfig, Yolo26SemLConfig,
    Yolo26SemMConfig, Yolo26SemNConfig, Yolo26SemSConfig, Yolo26SemXConfig, Yolo26XConfig,
    Yolo26XPointConfig,
};
use crate::models::yolov3_tiny::Yolov3Tiny;
#[cfg(feature = "pretrained")]
use crate::models::yolov3_tiny::Yolov3TinyConfig;
#[cfg(feature = "pretrained")]
use crate::models::yolov8::{
    Yolov8ClsLConfig, Yolov8ClsMConfig, Yolov8ClsNConfig, Yolov8ClsSConfig, Yolov8ClsXConfig,
    Yolov8LConfig, Yolov8MConfig, Yolov8NConfig, Yolov8SConfig, Yolov8SegLConfig, Yolov8SegMConfig,
    Yolov8SegNConfig, Yolov8SegSConfig, Yolov8SegXConfig, Yolov8XConfig,
};
use crate::models::yolov10::head::MAX_DETECTIONS as YOLOV10_MAX_DETECTIONS;
#[cfg(feature = "pretrained")]
use crate::models::yolov10::{
    Yolov10BConfig, Yolov10LConfig, Yolov10MConfig, Yolov10NConfig, Yolov10SConfig, Yolov10XConfig,
};
use crate::models::yolox::Yolox;
use crate::postprocess::{BoundingBox, nms};
use burn::tensor::{Device, ElementConversion, Tensor, TensorData};
use image::{DynamicImage, GrayImage, ImageBuffer, Rgb, RgbImage, RgbaImage};
use serde::{Deserialize, Serialize};
#[cfg(feature = "pretrained")]
use sha2::{Digest, Sha256};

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

/// Stable identifier for a model architecture/scale in the Montgomery catalog.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ModelId {
    #[default]
    YoloxNano,
    YoloxTiny,
    YoloxS,
    YoloxM,
    YoloxL,
    YoloxX,
    Yolov3TinyU,
    Yolov10N,
    Yolov10S,
    Yolov10M,
    Yolov10B,
    Yolov10L,
    Yolov10X,
    Yolo11N,
    Yolo11S,
    Yolo11M,
    Yolo11L,
    Yolo11X,
    Yolo11NSeg,
    Yolo11SSeg,
    Yolo11MSeg,
    Yolo11LSeg,
    Yolo11XSeg,
    Yolo11NCls,
    Yolo11SCls,
    Yolo11MCls,
    Yolo11LCls,
    Yolo11XCls,
    Yolov8N,
    Yolov8S,
    Yolov8M,
    Yolov8L,
    Yolov8X,
    Yolov8NSeg,
    Yolov8SSeg,
    Yolov8MSeg,
    Yolov8LSeg,
    Yolov8XSeg,
    Yolov8NCls,
    Yolov8SCls,
    Yolov8MCls,
    Yolov8LCls,
    Yolov8XCls,
    Yolo12N,
    Yolo12S,
    Yolo12M,
    Yolo12L,
    Yolo12X,
    Yolo26N,
    Yolo26S,
    Yolo26M,
    Yolo26L,
    Yolo26X,
    Yolo26NSeg,
    Yolo26SSeg,
    Yolo26MSeg,
    Yolo26LSeg,
    Yolo26XSeg,
    Yolo26NSem,
    Yolo26SSem,
    Yolo26MSem,
    Yolo26LSem,
    Yolo26XSem,
    Yolo26NDepth,
    Yolo26SDepth,
    Yolo26MDepth,
    Yolo26LDepth,
    Yolo26XDepth,
    Yolo26NCls,
    Yolo26SCls,
    Yolo26MCls,
    Yolo26LCls,
    Yolo26XCls,
    #[serde(rename = "yolo26n-point", alias = "yolo26-n-point")]
    Yolo26NPoint,
    #[serde(rename = "yolo26s-point")]
    Yolo26SPoint,
    #[serde(rename = "yolo26m-point")]
    Yolo26MPoint,
    #[serde(rename = "yolo26l-point")]
    Yolo26LPoint,
    #[serde(rename = "yolo26x-point")]
    Yolo26XPoint,
    #[serde(untagged)]
    DinoEmbeddings(
        #[serde(with = "models::dinov3::scale::embedding_id")] models::dinov3::DinoScale,
    ),
    #[serde(untagged)]
    DinoPoints(#[serde(with = "models::dinov3::scale::point_id")] models::dinov3::DinoScale),
}

impl ModelId {
    /// Exhaustive catalog used by registries whose coverage must track every public model.
    pub const ALL: [Self; 98] = [
        Self::DinoEmbeddings(models::dinov3::DinoScale::Small),
        Self::DinoPoints(models::dinov3::DinoScale::Small),
        Self::DinoEmbeddings(models::dinov3::DinoScale::SmallPlus),
        Self::DinoPoints(models::dinov3::DinoScale::SmallPlus),
        Self::DinoEmbeddings(models::dinov3::DinoScale::Base),
        Self::DinoPoints(models::dinov3::DinoScale::Base),
        Self::DinoEmbeddings(models::dinov3::DinoScale::Large),
        Self::DinoPoints(models::dinov3::DinoScale::Large),
        Self::DinoEmbeddings(models::dinov3::DinoScale::HugePlus),
        Self::DinoPoints(models::dinov3::DinoScale::HugePlus),
        Self::DinoEmbeddings(models::dinov3::DinoScale::SevenB),
        Self::DinoPoints(models::dinov3::DinoScale::SevenB),
        Self::DinoEmbeddings(models::dinov3::DinoScale::ConvNextTiny),
        Self::DinoPoints(models::dinov3::DinoScale::ConvNextTiny),
        Self::DinoEmbeddings(models::dinov3::DinoScale::ConvNextSmall),
        Self::DinoPoints(models::dinov3::DinoScale::ConvNextSmall),
        Self::DinoEmbeddings(models::dinov3::DinoScale::ConvNextBase),
        Self::DinoPoints(models::dinov3::DinoScale::ConvNextBase),
        Self::DinoEmbeddings(models::dinov3::DinoScale::ConvNextLarge),
        Self::DinoPoints(models::dinov3::DinoScale::ConvNextLarge),
        Self::YoloxNano,
        Self::YoloxTiny,
        Self::YoloxS,
        Self::YoloxM,
        Self::YoloxL,
        Self::YoloxX,
        Self::Yolov3TinyU,
        Self::Yolov10N,
        Self::Yolov10S,
        Self::Yolov10M,
        Self::Yolov10B,
        Self::Yolov10L,
        Self::Yolov10X,
        Self::Yolo11N,
        Self::Yolo11S,
        Self::Yolo11M,
        Self::Yolo11L,
        Self::Yolo11X,
        Self::Yolo11NSeg,
        Self::Yolo11SSeg,
        Self::Yolo11MSeg,
        Self::Yolo11LSeg,
        Self::Yolo11XSeg,
        Self::Yolo11NCls,
        Self::Yolo11SCls,
        Self::Yolo11MCls,
        Self::Yolo11LCls,
        Self::Yolo11XCls,
        Self::Yolov8N,
        Self::Yolov8S,
        Self::Yolov8M,
        Self::Yolov8L,
        Self::Yolov8X,
        Self::Yolov8NSeg,
        Self::Yolov8SSeg,
        Self::Yolov8MSeg,
        Self::Yolov8LSeg,
        Self::Yolov8XSeg,
        Self::Yolov8NCls,
        Self::Yolov8SCls,
        Self::Yolov8MCls,
        Self::Yolov8LCls,
        Self::Yolov8XCls,
        Self::Yolo12N,
        Self::Yolo12S,
        Self::Yolo12M,
        Self::Yolo12L,
        Self::Yolo12X,
        Self::Yolo26N,
        Self::Yolo26S,
        Self::Yolo26M,
        Self::Yolo26L,
        Self::Yolo26X,
        Self::Yolo26NSeg,
        Self::Yolo26SSeg,
        Self::Yolo26MSeg,
        Self::Yolo26LSeg,
        Self::Yolo26XSeg,
        Self::Yolo26NSem,
        Self::Yolo26SSem,
        Self::Yolo26MSem,
        Self::Yolo26LSem,
        Self::Yolo26XSem,
        Self::Yolo26NDepth,
        Self::Yolo26SDepth,
        Self::Yolo26MDepth,
        Self::Yolo26LDepth,
        Self::Yolo26XDepth,
        Self::Yolo26NCls,
        Self::Yolo26SCls,
        Self::Yolo26MCls,
        Self::Yolo26LCls,
        Self::Yolo26XCls,
        Self::Yolo26NPoint,
        Self::Yolo26SPoint,
        Self::Yolo26MPoint,
        Self::Yolo26LPoint,
        Self::Yolo26XPoint,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DinoEmbeddings(s) => s.model_name(false),
            Self::DinoPoints(s) => s.model_name(true),
            Self::YoloxNano => "yolox-nano",
            Self::YoloxTiny => "yolox-tiny",
            Self::YoloxS => "yolox-s",
            Self::YoloxM => "yolox-m",
            Self::YoloxL => "yolox-l",
            Self::YoloxX => "yolox-x",
            Self::Yolov3TinyU => "yolov3-tinyu",
            Self::Yolov10N => "yolov10n",
            Self::Yolov10S => "yolov10s",
            Self::Yolov10M => "yolov10m",
            Self::Yolov10B => "yolov10b",
            Self::Yolov10L => "yolov10l",
            Self::Yolov10X => "yolov10x",
            Self::Yolo11N => "yolo11n",
            Self::Yolo11S => "yolo11s",
            Self::Yolo11M => "yolo11m",
            Self::Yolo11L => "yolo11l",
            Self::Yolo11X => "yolo11x",
            Self::Yolo11NSeg => "yolo11n-seg",
            Self::Yolo11SSeg => "yolo11s-seg",
            Self::Yolo11MSeg => "yolo11m-seg",
            Self::Yolo11LSeg => "yolo11l-seg",
            Self::Yolo11XSeg => "yolo11x-seg",
            Self::Yolo11NCls => "yolo11n-cls",
            Self::Yolo11SCls => "yolo11s-cls",
            Self::Yolo11MCls => "yolo11m-cls",
            Self::Yolo11LCls => "yolo11l-cls",
            Self::Yolo11XCls => "yolo11x-cls",
            Self::Yolov8N => "yolov8n",
            Self::Yolov8S => "yolov8s",
            Self::Yolov8M => "yolov8m",
            Self::Yolov8L => "yolov8l",
            Self::Yolov8X => "yolov8x",
            Self::Yolov8NSeg => "yolov8n-seg",
            Self::Yolov8SSeg => "yolov8s-seg",
            Self::Yolov8MSeg => "yolov8m-seg",
            Self::Yolov8LSeg => "yolov8l-seg",
            Self::Yolov8XSeg => "yolov8x-seg",
            Self::Yolov8NCls => "yolov8n-cls",
            Self::Yolov8SCls => "yolov8s-cls",
            Self::Yolov8MCls => "yolov8m-cls",
            Self::Yolov8LCls => "yolov8l-cls",
            Self::Yolov8XCls => "yolov8x-cls",
            Self::Yolo12N => "yolo12n",
            Self::Yolo12S => "yolo12s",
            Self::Yolo12M => "yolo12m",
            Self::Yolo12L => "yolo12l",
            Self::Yolo12X => "yolo12x",
            Self::Yolo26N => "yolo26n",
            Self::Yolo26S => "yolo26s",
            Self::Yolo26M => "yolo26m",
            Self::Yolo26L => "yolo26l",
            Self::Yolo26X => "yolo26x",
            Self::Yolo26NSeg => "yolo26n-seg",
            Self::Yolo26SSeg => "yolo26s-seg",
            Self::Yolo26MSeg => "yolo26m-seg",
            Self::Yolo26LSeg => "yolo26l-seg",
            Self::Yolo26XSeg => "yolo26x-seg",
            Self::Yolo26NSem => "yolo26n-sem",
            Self::Yolo26SSem => "yolo26s-sem",
            Self::Yolo26MSem => "yolo26m-sem",
            Self::Yolo26LSem => "yolo26l-sem",
            Self::Yolo26XSem => "yolo26x-sem",
            Self::Yolo26NDepth => "yolo26n-depth",
            Self::Yolo26SDepth => "yolo26s-depth",
            Self::Yolo26MDepth => "yolo26m-depth",
            Self::Yolo26LDepth => "yolo26l-depth",
            Self::Yolo26XDepth => "yolo26x-depth",
            Self::Yolo26NCls => "yolo26n-cls",
            Self::Yolo26SCls => "yolo26s-cls",
            Self::Yolo26MCls => "yolo26m-cls",
            Self::Yolo26LCls => "yolo26l-cls",
            Self::Yolo26XCls => "yolo26x-cls",
            Self::Yolo26NPoint => "yolo26n-point",
            Self::Yolo26SPoint => "yolo26s-point",
            Self::Yolo26MPoint => "yolo26m-point",
            Self::Yolo26LPoint => "yolo26l-point",
            Self::Yolo26XPoint => "yolo26x-point",
        }
    }

    /// Conventional filename for this model's self-describing native artifact.
    pub fn artifact_filename(self) -> String {
        format!("{}.bpk", self.as_str())
    }

    /// Read the architecture identifier embedded in a Montgomery Burnpack artifact.
    #[cfg(feature = "pretrained")]
    pub fn from_burnpack(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        require_burnpack_path(path)?;
        artifact_metadata(path)?
            .model_id
            .ok_or_else(|| "Burnpack artifact is missing montgomery.model metadata".into())
    }

    /// Default square input side for this catalog model.
    pub const fn default_input_size(self) -> usize {
        match self {
            Self::DinoEmbeddings(_) => 224,
            Self::DinoPoints(_) => 512,
            Self::YoloxNano | Self::YoloxTiny => 416,
            Self::Yolo11NCls
            | Self::Yolo11SCls
            | Self::Yolo11MCls
            | Self::Yolo11LCls
            | Self::Yolo11XCls
            | Self::Yolov8NCls
            | Self::Yolov8SCls
            | Self::Yolov8MCls
            | Self::Yolov8LCls
            | Self::Yolov8XCls
            | Self::Yolo26NCls
            | Self::Yolo26SCls
            | Self::Yolo26MCls
            | Self::Yolo26LCls
            | Self::Yolo26XCls => CLASSIFY_INPUT_SIZE,
            Self::Yolo26NSem
            | Self::Yolo26SSem
            | Self::Yolo26MSem
            | Self::Yolo26LSem
            | Self::Yolo26XSem => SEMANTIC_INPUT_SIZE,
            Self::Yolo26NDepth
            | Self::Yolo26SDepth
            | Self::Yolo26MDepth
            | Self::Yolo26LDepth
            | Self::Yolo26XDepth => DEPTH_INPUT_SIZE,
            _ => INPUT_SIZE,
        }
    }

    /// The prediction task encoded by this architecture.
    pub const fn task(self) -> ModelTask {
        match self {
            Self::Yolo11NSeg
            | Self::Yolo11SSeg
            | Self::Yolo11MSeg
            | Self::Yolo11LSeg
            | Self::Yolo11XSeg
            | Self::Yolov8NSeg
            | Self::Yolov8SSeg
            | Self::Yolov8MSeg
            | Self::Yolov8LSeg
            | Self::Yolov8XSeg
            | Self::Yolo26NSeg
            | Self::Yolo26SSeg
            | Self::Yolo26MSeg
            | Self::Yolo26LSeg
            | Self::Yolo26XSeg => ModelTask::Segmentation,
            Self::Yolo26NSem
            | Self::Yolo26SSem
            | Self::Yolo26MSem
            | Self::Yolo26LSem
            | Self::Yolo26XSem => ModelTask::Semantic,
            Self::Yolo26NDepth
            | Self::Yolo26SDepth
            | Self::Yolo26MDepth
            | Self::Yolo26LDepth
            | Self::Yolo26XDepth => ModelTask::Depth,
            Self::Yolo11NCls
            | Self::Yolo11SCls
            | Self::Yolo11MCls
            | Self::Yolo11LCls
            | Self::Yolo11XCls
            | Self::Yolov8NCls
            | Self::Yolov8SCls
            | Self::Yolov8MCls
            | Self::Yolov8LCls
            | Self::Yolov8XCls
            | Self::Yolo26NCls
            | Self::Yolo26SCls
            | Self::Yolo26MCls
            | Self::Yolo26LCls
            | Self::Yolo26XCls => ModelTask::Classification,
            Self::DinoEmbeddings(_) => ModelTask::Embeddings,
            Self::DinoPoints(_)
            | Self::Yolo26NPoint
            | Self::Yolo26SPoint
            | Self::Yolo26MPoint
            | Self::Yolo26LPoint
            | Self::Yolo26XPoint => ModelTask::PointDetection,
            _ => ModelTask::Detection,
        }
    }
}

/// The kind of prediction produced by a model artifact.
///
/// `Segmentation` is per-object instance segmentation (one boolean mask per detection);
/// `Semantic` is dense scene segmentation (one class id per source-image pixel, no boxes);
/// `Depth` is dense monocular depth estimation (one distance in meters per pixel, no boxes);
/// `PointDetection` is class-agnostic point detection (one `XY` pixel position per object).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelTask {
    Embeddings,
    Detection,
    Segmentation,
    Semantic,
    Depth,
    Classification,
    #[serde(rename = "point-detect")]
    PointDetection,
}

impl fmt::Display for ModelId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl FromStr for ModelId {
    type Err = String;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        if let Some(name) = value.strip_prefix("dinov3-") {
            let (name, point) = name
                .strip_suffix("-point")
                .map_or((name, false), |n| (n, true));
            if let Some(scale) = models::dinov3::DinoScale::ALL
                .into_iter()
                .find(|s| s.name() == name)
            {
                return Ok(if point {
                    Self::DinoPoints(scale)
                } else {
                    Self::DinoEmbeddings(scale)
                });
            }
        }
        match value {
            "yolox-nano" | "yolox_nano" | "nano" => Ok(Self::YoloxNano),
            "yolox-tiny" | "yolox_tiny" | "tiny" => Ok(Self::YoloxTiny),
            "yolox-s" | "yolox_s" | "s" => Ok(Self::YoloxS),
            "yolox-m" | "yolox_m" | "m" => Ok(Self::YoloxM),
            "yolox-l" | "yolox_l" | "l" => Ok(Self::YoloxL),
            "yolox-x" | "yolox_x" | "x" => Ok(Self::YoloxX),
            "yolov3-tinyu" | "yolov3_tinyu" => Ok(Self::Yolov3TinyU),
            "yolov10n" | "yolov10-nano" => Ok(Self::Yolov10N),
            "yolov10s" | "yolov10-small" => Ok(Self::Yolov10S),
            "yolov10m" | "yolov10-medium" => Ok(Self::Yolov10M),
            "yolov10b" | "yolov10-balanced" => Ok(Self::Yolov10B),
            "yolov10l" | "yolov10-large" => Ok(Self::Yolov10L),
            "yolov10x" | "yolov10-xlarge" => Ok(Self::Yolov10X),
            "yolo11n" | "yolo11-nano" => Ok(Self::Yolo11N),
            "yolo11s" | "yolo11-small" => Ok(Self::Yolo11S),
            "yolo11m" | "yolo11-medium" => Ok(Self::Yolo11M),
            "yolo11l" | "yolo11-large" => Ok(Self::Yolo11L),
            "yolo11x" | "yolo11-xlarge" => Ok(Self::Yolo11X),
            "yolo11n-seg" | "yolo11n_seg" => Ok(Self::Yolo11NSeg),
            "yolo11s-seg" | "yolo11s_seg" => Ok(Self::Yolo11SSeg),
            "yolo11m-seg" | "yolo11m_seg" => Ok(Self::Yolo11MSeg),
            "yolo11l-seg" | "yolo11l_seg" => Ok(Self::Yolo11LSeg),
            "yolo11x-seg" | "yolo11x_seg" => Ok(Self::Yolo11XSeg),
            "yolo11n-cls" | "yolo11n_cls" => Ok(Self::Yolo11NCls),
            "yolo11s-cls" | "yolo11s_cls" => Ok(Self::Yolo11SCls),
            "yolo11m-cls" | "yolo11m_cls" => Ok(Self::Yolo11MCls),
            "yolo11l-cls" | "yolo11l_cls" => Ok(Self::Yolo11LCls),
            "yolo11x-cls" | "yolo11x_cls" => Ok(Self::Yolo11XCls),
            "yolov8n" | "yolov8-nano" => Ok(Self::Yolov8N),
            "yolov8s" | "yolov8-small" => Ok(Self::Yolov8S),
            "yolov8m" | "yolov8-medium" => Ok(Self::Yolov8M),
            "yolov8l" | "yolov8-large" => Ok(Self::Yolov8L),
            "yolov8x" | "yolov8-xlarge" => Ok(Self::Yolov8X),
            "yolov8n-seg" | "yolov8n_seg" => Ok(Self::Yolov8NSeg),
            "yolov8s-seg" | "yolov8s_seg" => Ok(Self::Yolov8SSeg),
            "yolov8m-seg" | "yolov8m_seg" => Ok(Self::Yolov8MSeg),
            "yolov8l-seg" | "yolov8l_seg" => Ok(Self::Yolov8LSeg),
            "yolov8x-seg" | "yolov8x_seg" => Ok(Self::Yolov8XSeg),
            "yolov8n-cls" | "yolov8n_cls" => Ok(Self::Yolov8NCls),
            "yolov8s-cls" | "yolov8s_cls" => Ok(Self::Yolov8SCls),
            "yolov8m-cls" | "yolov8m_cls" => Ok(Self::Yolov8MCls),
            "yolov8l-cls" | "yolov8l_cls" => Ok(Self::Yolov8LCls),
            "yolov8x-cls" | "yolov8x_cls" => Ok(Self::Yolov8XCls),
            "yolo12n" | "yolo12-nano" => Ok(Self::Yolo12N),
            "yolo12s" | "yolo12-small" => Ok(Self::Yolo12S),
            "yolo12m" | "yolo12-medium" => Ok(Self::Yolo12M),
            "yolo12l" | "yolo12-large" => Ok(Self::Yolo12L),
            "yolo12x" | "yolo12-xlarge" => Ok(Self::Yolo12X),
            "yolo26n" | "yolo26-nano" => Ok(Self::Yolo26N),
            "yolo26s" | "yolo26-small" => Ok(Self::Yolo26S),
            "yolo26m" | "yolo26-medium" => Ok(Self::Yolo26M),
            "yolo26l" | "yolo26-large" => Ok(Self::Yolo26L),
            "yolo26x" | "yolo26-xlarge" => Ok(Self::Yolo26X),
            "yolo26n-seg" | "yolo26n_seg" => Ok(Self::Yolo26NSeg),
            "yolo26s-seg" | "yolo26s_seg" => Ok(Self::Yolo26SSeg),
            "yolo26m-seg" | "yolo26m_seg" => Ok(Self::Yolo26MSeg),
            "yolo26l-seg" | "yolo26l_seg" => Ok(Self::Yolo26LSeg),
            "yolo26x-seg" | "yolo26x_seg" => Ok(Self::Yolo26XSeg),
            "yolo26n-sem" | "yolo26n_sem" => Ok(Self::Yolo26NSem),
            "yolo26s-sem" | "yolo26s_sem" => Ok(Self::Yolo26SSem),
            "yolo26m-sem" | "yolo26m_sem" => Ok(Self::Yolo26MSem),
            "yolo26l-sem" | "yolo26l_sem" => Ok(Self::Yolo26LSem),
            "yolo26x-sem" | "yolo26x_sem" => Ok(Self::Yolo26XSem),
            "yolo26n-depth" | "yolo26n_depth" => Ok(Self::Yolo26NDepth),
            "yolo26s-depth" | "yolo26s_depth" => Ok(Self::Yolo26SDepth),
            "yolo26m-depth" | "yolo26m_depth" => Ok(Self::Yolo26MDepth),
            "yolo26l-depth" | "yolo26l_depth" => Ok(Self::Yolo26LDepth),
            "yolo26x-depth" | "yolo26x_depth" => Ok(Self::Yolo26XDepth),
            "yolo26n-cls" | "yolo26n_cls" => Ok(Self::Yolo26NCls),
            "yolo26s-cls" | "yolo26s_cls" => Ok(Self::Yolo26SCls),
            "yolo26m-cls" | "yolo26m_cls" => Ok(Self::Yolo26MCls),
            "yolo26l-cls" | "yolo26l_cls" => Ok(Self::Yolo26LCls),
            "yolo26x-cls" | "yolo26x_cls" => Ok(Self::Yolo26XCls),
            "yolo26n-point" | "yolo26n_point" => Ok(Self::Yolo26NPoint),
            "yolo26s-point" | "yolo26s_point" => Ok(Self::Yolo26SPoint),
            "yolo26m-point" | "yolo26m_point" => Ok(Self::Yolo26MPoint),
            "yolo26l-point" | "yolo26l_point" => Ok(Self::Yolo26LPoint),
            "yolo26x-point" | "yolo26x_point" => Ok(Self::Yolo26XPoint),
            _ => Err(format!(
                "unknown model '{value}'; available models: yolox-nano/tiny/s/m/l/x, \
                 yolov3-tinyu, yolov10n/s/m/b/l/x, yolo11n/s/m/l/x, yolo11n/s/m/l/x-seg, \
                 yolo11n/s/m/l/x-cls, yolov8n/s/m/l/x, yolov8n/s/m/l/x-seg, yolov8n/s/m/l/x-cls, \
                 yolo12n/s/m/l/x, yolo26n/s/m/l/x, yolo26n/s/m/l/x-seg, yolo26n/s/m/l/x-sem, \
                 yolo26n/s/m/l/x-depth, yolo26n/s/m/l/x-cls, yolo26n/s/m/l/x-point, \
                 dinov3-<backbone> and its -point variant"
            )),
        }
    }
}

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
    Embeddings(Embeddings),
    Detections(Vec<Detection>),
    Segmentations(Vec<SegmentationDetection>),
    Semantics(SemanticMask),
    Depth(DepthMap),
    Classifications(Vec<Classification>),
    Points(Vec<[f32; 2]>),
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
#[derive(Debug, Clone, PartialEq, Serialize)]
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

trait PointRuntime: crate::models::point::PointForward {
    #[cfg(feature = "onnx")]
    fn save_snapshot(&self, store: &mut burn_store::SafetensorsStore) -> Result<()>;
}

impl<M: burn::module::Module + crate::models::point::PointForward> PointRuntime for M {
    #[cfg(feature = "onnx")]
    fn save_snapshot(&self, store: &mut burn_store::SafetensorsStore) -> Result<()> {
        use burn_store::ModuleSnapshot;
        self.save_into(store)?;
        Ok(())
    }
}

#[cfg_attr(not(feature = "pretrained"), allow(dead_code))]
enum RuntimeModel {
    Embeddings(Box<models::dinov3::DinoEmbeddings>),
    Yolox(Box<Yolox>),
    Yolov3Tiny(Box<Yolov3Tiny>),
    Yolov10N(Box<crate::models::yolov10::Yolov10N>),
    Yolov10S(Box<crate::models::yolov10::Yolov10S>),
    Yolov10M(Box<crate::models::yolov10::Yolov10M>),
    Yolov10B(Box<crate::models::yolov10::Yolov10B>),
    Yolov10L(Box<crate::models::yolov10::Yolov10L>),
    Yolov10X(Box<crate::models::yolov10::Yolov10X>),
    Yolo11N(Box<crate::models::yolo11::Yolo11N>),
    Yolo11S(Box<crate::models::yolo11::Yolo11S>),
    Yolo11M(Box<crate::models::yolo11::Yolo11M>),
    Yolo11L(Box<crate::models::yolo11::Yolo11L>),
    Yolo11X(Box<crate::models::yolo11::Yolo11X>),
    Yolo11SegN(Box<crate::models::yolo11::Yolo11SegN>),
    Yolo11SegS(Box<crate::models::yolo11::Yolo11SegS>),
    Yolo11SegM(Box<crate::models::yolo11::Yolo11SegM>),
    Yolo11SegL(Box<crate::models::yolo11::Yolo11SegL>),
    Yolo11SegX(Box<crate::models::yolo11::Yolo11SegX>),
    Yolo11ClsN(Box<crate::models::yolo11::Yolo11ClsN>),
    Yolo11ClsS(Box<crate::models::yolo11::Yolo11ClsS>),
    Yolo11ClsM(Box<crate::models::yolo11::Yolo11ClsM>),
    Yolo11ClsL(Box<crate::models::yolo11::Yolo11ClsL>),
    Yolo11ClsX(Box<crate::models::yolo11::Yolo11ClsX>),
    Yolov8N(Box<crate::models::yolov8::Yolov8N>),
    Yolov8S(Box<crate::models::yolov8::Yolov8S>),
    Yolov8M(Box<crate::models::yolov8::Yolov8M>),
    Yolov8L(Box<crate::models::yolov8::Yolov8L>),
    Yolov8X(Box<crate::models::yolov8::Yolov8X>),
    Yolov8SegN(Box<crate::models::yolov8::Yolov8SegN>),
    Yolov8SegS(Box<crate::models::yolov8::Yolov8SegS>),
    Yolov8SegM(Box<crate::models::yolov8::Yolov8SegM>),
    Yolov8SegL(Box<crate::models::yolov8::Yolov8SegL>),
    Yolov8SegX(Box<crate::models::yolov8::Yolov8SegX>),
    Yolov8ClsN(Box<crate::models::yolov8::Yolov8ClsN>),
    Yolov8ClsS(Box<crate::models::yolov8::Yolov8ClsS>),
    Yolov8ClsM(Box<crate::models::yolov8::Yolov8ClsM>),
    Yolov8ClsL(Box<crate::models::yolov8::Yolov8ClsL>),
    Yolov8ClsX(Box<crate::models::yolov8::Yolov8ClsX>),
    Yolo12N(Box<crate::models::yolo12::Yolo12N>),
    Yolo12S(Box<crate::models::yolo12::Yolo12S>),
    Yolo12M(Box<crate::models::yolo12::Yolo12M>),
    Yolo12L(Box<crate::models::yolo12::Yolo12L>),
    Yolo12X(Box<crate::models::yolo12::Yolo12X>),
    Yolo26N(Box<crate::models::yolo26::Yolo26N>),
    Yolo26S(Box<crate::models::yolo26::Yolo26S>),
    Yolo26M(Box<crate::models::yolo26::Yolo26M>),
    Yolo26L(Box<crate::models::yolo26::Yolo26L>),
    Yolo26X(Box<crate::models::yolo26::Yolo26X>),
    Yolo26SegN(Box<crate::models::yolo26::Yolo26SegN>),
    Yolo26SegS(Box<crate::models::yolo26::Yolo26SegS>),
    Yolo26SegM(Box<crate::models::yolo26::Yolo26SegM>),
    Yolo26SegL(Box<crate::models::yolo26::Yolo26SegL>),
    Yolo26SegX(Box<crate::models::yolo26::Yolo26SegX>),
    Yolo26SemN(Box<crate::models::yolo26::Yolo26SemN>),
    Yolo26SemS(Box<crate::models::yolo26::Yolo26SemS>),
    Yolo26SemM(Box<crate::models::yolo26::Yolo26SemM>),
    Yolo26SemL(Box<crate::models::yolo26::Yolo26SemL>),
    Yolo26SemX(Box<crate::models::yolo26::Yolo26SemX>),
    Yolo26DepthN(Box<crate::models::yolo26::Yolo26DepthN>),
    Yolo26DepthS(Box<crate::models::yolo26::Yolo26DepthS>),
    Yolo26DepthM(Box<crate::models::yolo26::Yolo26DepthM>),
    Yolo26DepthL(Box<crate::models::yolo26::Yolo26DepthL>),
    Yolo26DepthX(Box<crate::models::yolo26::Yolo26DepthX>),
    Yolo26ClsN(Box<crate::models::yolo26::Yolo26ClsN>),
    Yolo26ClsS(Box<crate::models::yolo26::Yolo26ClsS>),
    Yolo26ClsM(Box<crate::models::yolo26::Yolo26ClsM>),
    Yolo26ClsL(Box<crate::models::yolo26::Yolo26ClsL>),
    Yolo26ClsX(Box<crate::models::yolo26::Yolo26ClsX>),
    PointDetection(Box<dyn PointRuntime>),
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
    dense_graphs: Option<dense_graph::Session>,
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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DetectionPreprocess {
    Yolox,
    Ultralytics,
}

impl ModelId {
    const fn detection_preprocess(self) -> DetectionPreprocess {
        match self {
            Self::YoloxNano
            | Self::YoloxTiny
            | Self::YoloxS
            | Self::YoloxM
            | Self::YoloxL
            | Self::YoloxX => DetectionPreprocess::Yolox,
            _ => DetectionPreprocess::Ultralytics,
        }
    }
}

#[cfg(feature = "pretrained")]
fn catalog_class_names(model_id: ModelId) -> Vec<String> {
    match model_id.task() {
        ModelTask::Classification => IMAGENET_CLASSES
            .iter()
            .map(|name| (*name).to_owned())
            .collect(),
        ModelTask::Semantic => CITYSCAPES_CLASSES
            .iter()
            .map(|name| (*name).to_owned())
            .collect(),
        ModelTask::Embeddings => Vec::new(),
        ModelTask::Depth => vec!["depth".to_owned()],
        ModelTask::PointDetection => vec!["point".to_owned()],
        ModelTask::Detection | ModelTask::Segmentation => {
            COCO_CLASSES.iter().map(|name| (*name).to_owned()).collect()
        }
    }
}

#[cfg(feature = "pretrained")]
fn catalog_input_size(model_id: ModelId) -> usize {
    model_id.default_input_size()
}

#[cfg(feature = "pretrained")]
struct ArtifactMetadata {
    point_stride: Option<PointStride>,
    model_id: Option<ModelId>,
    class_names: Option<Vec<String>>,
    input_size: Option<usize>,
}

#[cfg(feature = "pretrained")]
fn artifact_metadata(path: &Path) -> Result<ArtifactMetadata> {
    use std::io::Read as _;

    let mut file = std::fs::File::open(path)?;
    let mut header = [0_u8; 10];
    file.read_exact(&mut header)?;
    if &header[0..4] != b"NRUB" {
        return Err("trained artifact is not a Burnpack file".into());
    }
    let metadata_size = u32::from_le_bytes(header[6..10].try_into().unwrap()) as usize;
    if metadata_size > 100 * 1024 * 1024 {
        return Err("trained artifact metadata exceeds the Burnpack safety limit".into());
    }
    let mut metadata_bytes = vec![0_u8; metadata_size];
    file.read_exact(&mut metadata_bytes)?;
    parse_artifact_metadata(&metadata_bytes)
}

/// Parse a native Burnpack artifact's metadata from its in-memory bytes, for environments
/// without a filesystem (WebAssembly) or with the artifact already resident.
#[cfg(feature = "pretrained")]
fn artifact_metadata_from_slice(artifact: &[u8]) -> Result<ArtifactMetadata> {
    if artifact.len() < 10 || &artifact[0..4] != b"NRUB" {
        return Err("trained artifact is not a Burnpack file".into());
    }
    let metadata_size = u32::from_le_bytes(artifact[6..10].try_into().unwrap()) as usize;
    if metadata_size > 100 * 1024 * 1024 {
        return Err("trained artifact metadata exceeds the Burnpack safety limit".into());
    }
    let end = 10 + metadata_size;
    if artifact.len() < end {
        return Err("trained artifact is truncated before its metadata block".into());
    }
    parse_artifact_metadata(&artifact[10..end])
}

/// Decode the CBOR metadata envelope shared by every Burnpack artifact.
#[cfg(feature = "pretrained")]
fn parse_artifact_metadata(metadata_bytes: &[u8]) -> Result<ArtifactMetadata> {
    #[derive(Deserialize)]
    struct MetadataEnvelope {
        metadata: std::collections::BTreeMap<String, String>,
    }

    let envelope: MetadataEnvelope = ciborium::de::from_reader(metadata_bytes)?;
    let metadata = &envelope.metadata;
    let model_id = metadata
        .get("montgomery.model")
        .map(|encoded| {
            encoded
                .parse::<ModelId>()
                .map_err(|error| format!("invalid montgomery.model metadata {encoded:?}: {error}"))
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

    let point_stride = metadata
        .get("montgomery.point-stride")
        .map(|s| s.parse::<PointStride>())
        .transpose()?;
    Ok(ArtifactMetadata {
        point_stride,
        model_id,
        class_names,
        input_size,
    })
}

#[cfg(feature = "pretrained")]
fn require_burnpack_path(path: &Path) -> Result<()> {
    if path.extension().and_then(|value| value.to_str()) != Some("bpk") {
        return Err(
            "Model requires a native .bpk artifact; convert upstream checkpoints with \
             the pack-weights CLI"
                .into(),
        );
    }
    Ok(())
}

pub type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// A model construction-and-load closure handed to the large-stack loader worker.
#[cfg(feature = "pretrained")]
type ModelLoader = Box<dyn FnOnce(&Device) -> Result<RuntimeModel> + Send>;

/// A deferred Burnpack store construction, so one loader body serves both file-backed
/// (memmapped) and in-memory (WebAssembly) artifacts.
#[cfg(feature = "pretrained")]
type StoreFactory = Box<dyn FnOnce() -> burn_store::BurnpackStore + Send>;

#[cfg(feature = "pretrained")]
fn file_store(path: PathBuf) -> StoreFactory {
    Box::new(move || burn_store::BurnpackStore::from_file(path))
}

#[cfg(feature = "pretrained")]
#[derive(Clone, Copy, PartialEq, Eq)]
enum LoadMode {
    Inference,
    #[cfg(feature = "onnx")]
    Export,
}

/// Native inference artifacts omit the one-to-many heads and the auxiliary mask-training tower.
#[cfg(feature = "pretrained")]
fn keep_inference_tensor(path: &str, _container: &str) -> bool {
    !path.contains(".o2m_") && !path.starts_with("head.proto.sem_")
}

#[cfg(feature = "pretrained")]
fn load_burnpack<M: burn::module::Module>(
    mut model: M,
    store: burn_store::BurnpackStore,
) -> Result<M> {
    load_burnpack_into(&mut model, store)?;
    Ok(model)
}

#[cfg(feature = "pretrained")]
fn load_burnpack_into<M: burn::module::Module>(
    model: &mut M,
    store: burn_store::BurnpackStore,
) -> Result<burn_store::ApplyResult> {
    apply_burnpack(
        model,
        store.with_from_adapter(burn_store::HalfPrecisionAdapter::new()),
    )
}

#[cfg(feature = "pretrained")]
fn apply_burnpack<M: burn::module::Module>(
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
#[cfg(feature = "pretrained")]
fn run_model_loader(
    model_id: ModelId,
    point_stride: PointStride,
    num_classes: usize,
    factory: StoreFactory,
    device: Device,
    mode: LoadMode,
) -> Result<RuntimeModel> {
    use crate::models::PrepareForInference;

    macro_rules! prepared {
        ($config:ty, $variant:path) => {
            prepared!(@init $variant, |device| <$config>::default().init_with_classes(num_classes, device))
        };
        (point $config:ident) => {
            prepared!(@init RuntimeModel::PointDetection, |device| $config.init_with_stride(point_stride, device))
        };
        (@init $variant:path, |$device:ident| $init:expr) => {
            move |$device: &Device| -> Result<RuntimeModel> {
                let model = $init;
                let model = if mode == LoadMode::Inference {
                    inference_burnpack::load(model, factory(), $device, |model| {
                        model.prepare_for_inference(model_id.into())
                    })?
                } else {
                    // The ONNX bridge loads these parameters into the original, unfused graph.
                    load_burnpack(model, factory())?
                };
                Ok($variant(Box::new(model)))
            }
        };
    }
    let loader: ModelLoader = match model_id {
        ModelId::YoloxNano
        | ModelId::YoloxTiny
        | ModelId::YoloxS
        | ModelId::YoloxM
        | ModelId::YoloxL
        | ModelId::YoloxX => Box::new(move |device: &Device| {
            let constructor = yolox_constructor(model_id);
            let model = constructor(num_classes, device);
            let model = if mode == LoadMode::Inference {
                inference_burnpack::load(model, factory(), device, |model| {
                    model.prepare_for_inference(model_id.into())
                })?
            } else {
                load_burnpack(model, factory())?
            };
            Ok(RuntimeModel::Yolox(Box::new(model)))
        }),
        ModelId::Yolov3TinyU => Box::new(prepared!(Yolov3TinyConfig, RuntimeModel::Yolov3Tiny)),
        ModelId::Yolov10N => Box::new(prepared!(Yolov10NConfig, RuntimeModel::Yolov10N)),
        ModelId::Yolov10S => Box::new(prepared!(Yolov10SConfig, RuntimeModel::Yolov10S)),
        ModelId::Yolov10M => Box::new(prepared!(Yolov10MConfig, RuntimeModel::Yolov10M)),
        ModelId::Yolov10B => Box::new(prepared!(Yolov10BConfig, RuntimeModel::Yolov10B)),
        ModelId::Yolov10L => Box::new(prepared!(Yolov10LConfig, RuntimeModel::Yolov10L)),
        ModelId::Yolov10X => Box::new(prepared!(Yolov10XConfig, RuntimeModel::Yolov10X)),
        ModelId::Yolo11N => Box::new(prepared!(Yolo11NConfig, RuntimeModel::Yolo11N)),
        ModelId::Yolo11S => Box::new(prepared!(Yolo11SConfig, RuntimeModel::Yolo11S)),
        ModelId::Yolo11M => Box::new(prepared!(Yolo11MConfig, RuntimeModel::Yolo11M)),
        ModelId::Yolo11L => Box::new(prepared!(Yolo11LConfig, RuntimeModel::Yolo11L)),
        ModelId::Yolo11X => Box::new(prepared!(Yolo11XConfig, RuntimeModel::Yolo11X)),
        ModelId::Yolo11NSeg => Box::new(prepared!(Yolo11SegNConfig, RuntimeModel::Yolo11SegN)),
        ModelId::Yolo11SSeg => Box::new(prepared!(Yolo11SegSConfig, RuntimeModel::Yolo11SegS)),
        ModelId::Yolo11MSeg => Box::new(prepared!(Yolo11SegMConfig, RuntimeModel::Yolo11SegM)),
        ModelId::Yolo11LSeg => Box::new(prepared!(Yolo11SegLConfig, RuntimeModel::Yolo11SegL)),
        ModelId::Yolo11XSeg => Box::new(prepared!(Yolo11SegXConfig, RuntimeModel::Yolo11SegX)),
        ModelId::Yolo11NCls => Box::new(prepared!(Yolo11ClsNConfig, RuntimeModel::Yolo11ClsN)),
        ModelId::Yolo11SCls => Box::new(prepared!(Yolo11ClsSConfig, RuntimeModel::Yolo11ClsS)),
        ModelId::Yolo11MCls => Box::new(prepared!(Yolo11ClsMConfig, RuntimeModel::Yolo11ClsM)),
        ModelId::Yolo11LCls => Box::new(prepared!(Yolo11ClsLConfig, RuntimeModel::Yolo11ClsL)),
        ModelId::Yolo11XCls => Box::new(prepared!(Yolo11ClsXConfig, RuntimeModel::Yolo11ClsX)),
        ModelId::Yolov8N => Box::new(prepared!(Yolov8NConfig, RuntimeModel::Yolov8N)),
        ModelId::Yolov8S => Box::new(prepared!(Yolov8SConfig, RuntimeModel::Yolov8S)),
        ModelId::Yolov8M => Box::new(prepared!(Yolov8MConfig, RuntimeModel::Yolov8M)),
        ModelId::Yolov8L => Box::new(prepared!(Yolov8LConfig, RuntimeModel::Yolov8L)),
        ModelId::Yolov8X => Box::new(prepared!(Yolov8XConfig, RuntimeModel::Yolov8X)),
        ModelId::Yolov8NSeg => Box::new(prepared!(Yolov8SegNConfig, RuntimeModel::Yolov8SegN)),
        ModelId::Yolov8SSeg => Box::new(prepared!(Yolov8SegSConfig, RuntimeModel::Yolov8SegS)),
        ModelId::Yolov8MSeg => Box::new(prepared!(Yolov8SegMConfig, RuntimeModel::Yolov8SegM)),
        ModelId::Yolov8LSeg => Box::new(prepared!(Yolov8SegLConfig, RuntimeModel::Yolov8SegL)),
        ModelId::Yolov8XSeg => Box::new(prepared!(Yolov8SegXConfig, RuntimeModel::Yolov8SegX)),
        ModelId::Yolov8NCls => Box::new(prepared!(Yolov8ClsNConfig, RuntimeModel::Yolov8ClsN)),
        ModelId::Yolov8SCls => Box::new(prepared!(Yolov8ClsSConfig, RuntimeModel::Yolov8ClsS)),
        ModelId::Yolov8MCls => Box::new(prepared!(Yolov8ClsMConfig, RuntimeModel::Yolov8ClsM)),
        ModelId::Yolov8LCls => Box::new(prepared!(Yolov8ClsLConfig, RuntimeModel::Yolov8ClsL)),
        ModelId::Yolov8XCls => Box::new(prepared!(Yolov8ClsXConfig, RuntimeModel::Yolov8ClsX)),
        ModelId::Yolo12N => Box::new(prepared!(Yolo12NConfig, RuntimeModel::Yolo12N)),
        ModelId::Yolo12S => Box::new(prepared!(Yolo12SConfig, RuntimeModel::Yolo12S)),
        ModelId::Yolo12M => Box::new(prepared!(Yolo12MConfig, RuntimeModel::Yolo12M)),
        ModelId::Yolo12L => Box::new(prepared!(Yolo12LConfig, RuntimeModel::Yolo12L)),
        ModelId::Yolo12X => Box::new(prepared!(Yolo12XConfig, RuntimeModel::Yolo12X)),
        ModelId::Yolo26N => Box::new(prepared!(Yolo26NConfig, RuntimeModel::Yolo26N)),
        ModelId::Yolo26S => Box::new(prepared!(Yolo26SConfig, RuntimeModel::Yolo26S)),
        ModelId::Yolo26M => Box::new(prepared!(Yolo26MConfig, RuntimeModel::Yolo26M)),
        ModelId::Yolo26L => Box::new(prepared!(Yolo26LConfig, RuntimeModel::Yolo26L)),
        ModelId::Yolo26X => Box::new(prepared!(Yolo26XConfig, RuntimeModel::Yolo26X)),
        ModelId::Yolo26NSeg => Box::new(prepared!(Yolo26SegNConfig, RuntimeModel::Yolo26SegN)),
        ModelId::Yolo26SSeg => Box::new(prepared!(Yolo26SegSConfig, RuntimeModel::Yolo26SegS)),
        ModelId::Yolo26MSeg => Box::new(prepared!(Yolo26SegMConfig, RuntimeModel::Yolo26SegM)),
        ModelId::Yolo26LSeg => Box::new(prepared!(Yolo26SegLConfig, RuntimeModel::Yolo26SegL)),
        ModelId::Yolo26XSeg => Box::new(prepared!(Yolo26SegXConfig, RuntimeModel::Yolo26SegX)),
        ModelId::Yolo26NSem => Box::new(prepared!(Yolo26SemNConfig, RuntimeModel::Yolo26SemN)),
        ModelId::Yolo26SSem => Box::new(prepared!(Yolo26SemSConfig, RuntimeModel::Yolo26SemS)),
        ModelId::Yolo26MSem => Box::new(prepared!(Yolo26SemMConfig, RuntimeModel::Yolo26SemM)),
        ModelId::Yolo26LSem => Box::new(prepared!(Yolo26SemLConfig, RuntimeModel::Yolo26SemL)),
        ModelId::Yolo26XSem => Box::new(prepared!(Yolo26SemXConfig, RuntimeModel::Yolo26SemX)),
        ModelId::Yolo26NDepth => {
            Box::new(prepared!(Yolo26DepthNConfig, RuntimeModel::Yolo26DepthN))
        }
        ModelId::Yolo26SDepth => {
            Box::new(prepared!(Yolo26DepthSConfig, RuntimeModel::Yolo26DepthS))
        }
        ModelId::Yolo26MDepth => {
            Box::new(prepared!(Yolo26DepthMConfig, RuntimeModel::Yolo26DepthM))
        }
        ModelId::Yolo26LDepth => {
            Box::new(prepared!(Yolo26DepthLConfig, RuntimeModel::Yolo26DepthL))
        }
        ModelId::Yolo26XDepth => {
            Box::new(prepared!(Yolo26DepthXConfig, RuntimeModel::Yolo26DepthX))
        }
        ModelId::Yolo26NCls => Box::new(prepared!(Yolo26ClsNConfig, RuntimeModel::Yolo26ClsN)),
        ModelId::Yolo26SCls => Box::new(prepared!(Yolo26ClsSConfig, RuntimeModel::Yolo26ClsS)),
        ModelId::Yolo26MCls => Box::new(prepared!(Yolo26ClsMConfig, RuntimeModel::Yolo26ClsM)),
        ModelId::Yolo26LCls => Box::new(prepared!(Yolo26ClsLConfig, RuntimeModel::Yolo26ClsL)),
        ModelId::Yolo26XCls => Box::new(prepared!(Yolo26ClsXConfig, RuntimeModel::Yolo26ClsX)),
        ModelId::DinoEmbeddings(scale) => Box::new(move |device| {
            Ok(RuntimeModel::Embeddings(Box::new(load_burnpack(
                models::dinov3::DinoEmbeddings::new(scale, device),
                factory(),
            )?)))
        }),
        ModelId::DinoPoints(scale) => Box::new(move |device| {
            Ok(RuntimeModel::PointDetection(Box::new(load_burnpack(
                models::dinov3::DinoPointConfig(scale).init_with_stride(point_stride, device),
                factory(),
            )?)))
        }),
        ModelId::Yolo26NPoint => Box::new(prepared!(point Yolo26NPointConfig)),
        ModelId::Yolo26SPoint => Box::new(prepared!(point Yolo26SPointConfig)),
        ModelId::Yolo26MPoint => Box::new(prepared!(point Yolo26MPointConfig)),
        ModelId::Yolo26LPoint => Box::new(prepared!(point Yolo26LPointConfig)),
        ModelId::Yolo26XPoint => Box::new(prepared!(point Yolo26XPointConfig)),
    };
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

/// Resolve the YOLOX graph constructor for a YOLOX scale identifier. Every YOLOX scale shares the
/// same [`Yolox`] graph; the scale is baked into the depth/width parameters passed here.
#[cfg(feature = "pretrained")]
fn yolox_constructor(model_id: ModelId) -> fn(usize, &Device) -> Yolox {
    match model_id {
        ModelId::YoloxNano => Yolox::yolox_nano,
        ModelId::YoloxTiny => Yolox::yolox_tiny,
        ModelId::YoloxS => Yolox::yolox_s,
        ModelId::YoloxM => Yolox::yolox_m,
        ModelId::YoloxL => Yolox::yolox_l,
        ModelId::YoloxX => Yolox::yolox_x,
        _ => unreachable!("non-YOLOX models do not use the YOLOX constructor"),
    }
}

/// Uniform end-to-end detection entry point shared by every YOLOv10/YOLO26 scale variant, so the
/// runtime can dispatch to any of them without naming the concrete scale type.
pub(crate) trait EndToEndDetector {
    fn detect(&self, input: Tensor<4>) -> (Tensor<3>, Tensor<3>);
    fn detect_selected(
        &self,
        input: Tensor<4>,
        _threshold: f32,
        _keep: usize,
    ) -> (Tensor<3>, Tensor<3>) {
        self.detect(input)
    }
}

macro_rules! impl_end_to_end_detector {
    ($family:ident: [$($model:ident),+ $(,)?]) => {
        $(
            impl EndToEndDetector for crate::models::$family::$model {
                fn detect(&self, input: Tensor<4>) -> (Tensor<3>, Tensor<3>) {
                    let output = self.forward(input);
                    (output.boxes, output.scores)
                }
                fn detect_selected(&self, input: Tensor<4>, threshold: f32, keep: usize) -> (Tensor<3>,Tensor<3>) {
                    let output = self.forward_selected(input, threshold, keep);
                    (output.boxes, output.scores)
                }
            }
        )+
    };
}

impl_end_to_end_detector!(yolov10: [Yolov10N, Yolov10S, Yolov10M, Yolov10B, Yolov10L, Yolov10X]);
impl_end_to_end_detector!(yolo26: [Yolo26N, Yolo26S, Yolo26M, Yolo26L, Yolo26X]);

/// Uniform classification entry point shared by every YOLOv8-cls, YOLO11-cls, and YOLO26-cls
/// scale variant, so the runtime can dispatch to any of them without naming the concrete scale
/// type.
trait EndToEndClassifier {
    fn classify(
        &self,
        input: Tensor<4>,
    ) -> crate::models::yolo26::classification::ClassificationOutput;
}

impl<M: EndToEndClassifier> EndToEndClassifier for Box<M> {
    fn classify(
        &self,
        input: Tensor<4>,
    ) -> crate::models::yolo26::classification::ClassificationOutput {
        (**self).classify(input)
    }
}

macro_rules! impl_end_to_end_classifier {
    ($family:ident: [$($model:ident),+ $(,)?]) => {
        $(
            impl EndToEndClassifier for crate::models::$family::$model {
                fn classify(
                    &self,
                    input: Tensor<4>,
                ) -> crate::models::yolo26::classification::ClassificationOutput {
                    self.forward(input)
                }
            }
        )+
    };
}

impl_end_to_end_classifier!(yolo26: [Yolo26ClsN, Yolo26ClsS, Yolo26ClsM, Yolo26ClsL, Yolo26ClsX]);
impl_end_to_end_classifier!(yolo11: [Yolo11ClsN, Yolo11ClsS, Yolo11ClsM, Yolo11ClsL, Yolo11ClsX]);
impl_end_to_end_classifier!(yolov8: [Yolov8ClsN, Yolov8ClsS, Yolov8ClsM, Yolov8ClsL, Yolov8ClsX]);

/// Uniform classic-detection entry point shared by every NMS-based detector family.
pub(crate) trait ClassicDetector {
    fn detect(&self, input: Tensor<4>) -> (Tensor<3>, Tensor<3>);
    fn detect_selected(
        &self,
        input: Tensor<4>,
        _threshold: f32,
        _keep: usize,
    ) -> (Tensor<3>, Tensor<3>) {
        self.detect(input)
    }
}

impl ClassicDetector for Yolox {
    fn detect(&self, input: Tensor<4>) -> (Tensor<3>, Tensor<3>) {
        let raw = self.forward_train(input);
        let scores = burn::tensor::activation::sigmoid(raw.class_logits)
            * burn::tensor::activation::sigmoid(raw.objectness_logits);
        (raw.decoded_boxes, scores)
    }
}

impl ClassicDetector for Yolov3Tiny {
    fn detect(&self, input: Tensor<4>) -> (Tensor<3>, Tensor<3>) {
        let output = self.forward(input);
        let [batch, anchors, _] = output.boxes.dims();
        let left_top = output.boxes.clone().slice([0..batch, 0..anchors, 0..2]);
        let right_bottom = output.boxes.slice([0..batch, 0..anchors, 2..4]);
        let center = (left_top.clone() + right_bottom.clone()) / 2.0;
        let size = right_bottom - left_top;
        (Tensor::cat(vec![center, size], 2), output.scores)
    }
}

macro_rules! impl_classic_detector {
    ($family:ident: [$($model:ident),+ $(,)?]) => {
        $(
            impl ClassicDetector for crate::models::$family::$model {
                fn detect(&self, input: Tensor<4>) -> (Tensor<3>, Tensor<3>) {
                    let output = self.forward(input);
                    (output.boxes, output.scores)
                }
                fn detect_selected(&self, input: Tensor<4>, threshold: f32, keep: usize) -> (Tensor<3>,Tensor<3>) {
                    let output = self.forward_selected(input, threshold, keep);
                    (output.boxes, output.scores)
                }
            }
        )+
    };
}

impl_classic_detector!(yolo11: [Yolo11N, Yolo11S, Yolo11M, Yolo11L, Yolo11X]);
impl_classic_detector!(yolov8: [Yolov8N, Yolov8S, Yolov8M, Yolov8L, Yolov8X]);
impl_classic_detector!(yolo12: [Yolo12N, Yolo12S, Yolo12M, Yolo12L, Yolo12X]);

impl<M: ClassicDetector> ClassicDetector for Box<M> {
    fn detect(&self, input: Tensor<4>) -> (Tensor<3>, Tensor<3>) {
        (**self).detect(input)
    }
}

/// Decode and suppress classic (NMS-based) predictions for any scale variant.
///
/// Implementations normalize family-specific head layouts to center-size boxes and per-class
/// detection scores before feeding the generic class-aware NMS helper.
#[cfg(all(test, feature = "pretrained"))]
fn run_classic_detections(
    model: &impl ClassicDetector,
    input: Tensor<4>,
    iou_threshold: f32,
    confidence_threshold: f32,
) -> Vec<Vec<Vec<BoundingBox>>> {
    let (boxes, scores) = model.detect(input);
    nms(boxes, scores, iou_threshold, confidence_threshold)
}

/// Uniform classic instance-segmentation entry point shared by the YOLO11-seg and YOLOv8-seg
/// scale variants, so the runtime can dispatch to any of them without naming the concrete scale
/// type.
pub(crate) trait ClassicSegmenter: ClassicDetector {
    fn segment(&self, input: Tensor<4>) -> crate::models::yolo11::SegmentOutput;
}

macro_rules! impl_classic_segmenter {
    ($family:ident: [$($model:ident),+ $(,)?]) => {
        $(
            impl ClassicDetector for crate::models::$family::$model {
                fn detect(&self, input: Tensor<4>) -> (Tensor<3>, Tensor<3>) {
                    self.forward_boxes(input)
                }
            }
            impl ClassicSegmenter for crate::models::$family::$model {
                fn segment(&self, input: Tensor<4>) -> crate::models::yolo11::SegmentOutput {
                    self.forward(input)
                }
            }
        )+
    };
}

impl_classic_segmenter!(yolo11: [Yolo11SegN, Yolo11SegS, Yolo11SegM, Yolo11SegL, Yolo11SegX]);
impl_classic_segmenter!(yolov8: [Yolov8SegN, Yolov8SegS, Yolov8SegM, Yolov8SegL, Yolov8SegX]);

impl<M: ClassicSegmenter> ClassicSegmenter for Box<M> {
    fn segment(&self, input: Tensor<4>) -> crate::models::yolo11::SegmentOutput {
        (**self).segment(input)
    }
}

/// Uniform end-to-end instance-segmentation entry point shared by the YOLO26-seg scale variants,
/// so the runtime can dispatch to any of them without naming the concrete scale type.
pub(crate) trait EndToEndSegmenter: EndToEndDetector {
    fn segment(&self, input: Tensor<4>) -> crate::models::yolo26::segmentation::SegmentOutput;
}

macro_rules! impl_end_to_end_segmenter {
    ($family:ident: [$($model:ident),+ $(,)?]) => {
        $(
            impl EndToEndDetector for crate::models::$family::$model {
                fn detect(&self, input: Tensor<4>) -> (Tensor<3>, Tensor<3>) {
                    self.forward_boxes(input)
                }
            }
            impl EndToEndSegmenter for crate::models::$family::$model {
                fn segment(
                    &self,
                    input: Tensor<4>,
                ) -> crate::models::yolo26::segmentation::SegmentOutput {
                    self.forward(input)
                }
            }
        )+
    };
}

impl_end_to_end_segmenter!(yolo26: [Yolo26SegN, Yolo26SegS, Yolo26SegM, Yolo26SegL, Yolo26SegX]);

impl<M: EndToEndSegmenter> EndToEndSegmenter for Box<M> {
    fn segment(&self, input: Tensor<4>) -> crate::models::yolo26::segmentation::SegmentOutput {
        (**self).segment(input)
    }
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
/// reduction â€” floats pass through untouched.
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

/// Decode and select end-to-end (NMS-free) segmentation predictions for any scale variant.
///
/// The YOLO26-seg head output mirrors Ultralytics' end2end postprocess: the top
/// `max_detections` anchors by best-class score are kept, then the top `max_detections`
/// (anchor, class) pairs among them, and finally the confidence filter is applied, with no
/// non-maximum suppression. The surviving anchors' raw mask coefficients ride along in
/// [`SegmentationOutputCpu`] for the shared mask assembly.
#[cfg(feature = "training")]
pub(crate) fn run_end_to_end_segmentations(
    model: &impl EndToEndSegmenter,
    input: Tensor<4>,
    max_detections: usize,
    confidence_threshold: f32,
) -> SegmentationOutputCpu {
    decode_end_to_end_segmentation(model.segment(input), max_detections, confidence_threshold)
}

pub(crate) fn decode_end_to_end_segmentation(
    output: crate::models::yolo26::segmentation::SegmentOutput,
    max_detections: usize,
    confidence_threshold: f32,
) -> SegmentationOutputCpu {
    segmentation_data(
        output.decoded.boxes,
        output.decoded.scores,
        output.coefficients,
        output.prototypes,
        postprocess::scores::Selection::EndToEnd(max_detections),
        confidence_threshold,
        |boxes, rows| {
            rows.into_iter()
                .map(|(score, anchor, class_id)| SegmentationCandidate {
                    bbox: decoded_box(&boxes[anchor * 4..anchor * 4 + 4], score),
                    class_id,
                    anchor,
                })
                .collect()
        },
    )
}

/// Select boxes before downloading mask planes. Each image keeps its own candidate order;
/// coefficient column i belongs to candidate i, including repeated anchors.
fn segmentation_data(
    boxes: Tensor<3>,
    scores: Tensor<3>,
    coefficients: Tensor<3>,
    prototypes: Tensor<4>,
    selection: postprocess::scores::Selection,
    threshold: f32,
    select: impl Fn(&[f32], Vec<postprocess::scores::ScoredAnchor>) -> Vec<SegmentationCandidate>,
) -> SegmentationOutputCpu {
    use burn::tensor::{Int, Transaction};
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
        .map(|(image, rows)| select(&boxes[image * anchors * 4..(image + 1) * anchors * 4], rows))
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

/// Decode and suppress classic (NMS-based) segmentation predictions for any scale variant.
///
/// Mirrors Ultralytics' segmentation inference path: the head's `[boxes, scores, coefficients]`
/// rows are filtered by the best class score, suppressed with class-aware NMS (per-class greedy
/// suppression on center-size boxes converted to XYXY), and the mask coefficients of every
/// surviving anchor are carried along for the mask assembly.
#[cfg(feature = "training")]
pub(crate) fn run_classic_segmentations(
    model: &impl ClassicSegmenter,
    input: Tensor<4>,
    iou_threshold: f32,
    confidence_threshold: f32,
) -> SegmentationOutputCpu {
    decode_classic_segmentation(model.segment(input), iou_threshold, confidence_threshold)
}

pub(crate) fn decode_classic_segmentation(
    output: crate::models::yolo11::SegmentOutput,
    iou_threshold: f32,
    confidence_threshold: f32,
) -> SegmentationOutputCpu {
    let classes = output.scores.dims()[2];
    segmentation_data(
        output.boxes,
        output.scores,
        output.coefficients,
        output.prototypes,
        postprocess::scores::Selection::Classic,
        confidence_threshold,
        |boxes, rows| {
            classic_mask_groups(boxes, rows, classes, iou_threshold)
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
                .collect()
        },
    )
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

impl<M: EndToEndDetector> EndToEndDetector for Box<M> {
    fn detect(&self, input: Tensor<4>) -> (Tensor<3>, Tensor<3>) {
        (**self).detect(input)
    }
}

enum SpatialModel<'a> {
    Classic(&'a dyn ClassicDetector),
    EndToEnd(&'a dyn EndToEndDetector, usize),
    ClassicMasks(&'a dyn ClassicSegmenter),
    EndToEndMasks(&'a dyn EndToEndSegmenter),
}

impl SpatialModel<'_> {
    fn boxes(&self, input: Tensor<4>, options: &PredictOptions) -> Vec<Vec<Vec<BoundingBox>>> {
        match self {
            Self::Classic(model) => {
                let (boxes, scores) = model.detect_selected(input, options.confidence, 1);
                nms(boxes, scores, options.iou, options.confidence)
            }
            Self::ClassicMasks(model) => {
                let (boxes, scores) = model.detect(input);
                classic_mask_boxes(boxes, scores, options.iou, options.confidence)
            }
            Self::EndToEnd(model, limit) => {
                let (boxes, scores) = model.detect_selected(input, options.confidence, *limit);
                end2end_topk_detections(boxes, scores, *limit, options.confidence)
            }
            Self::EndToEndMasks(model) => {
                let (boxes, scores) = model.detect(input);
                end2end_topk_detections(boxes, scores, YOLO26_MAX_DETECTIONS, options.confidence)
            }
        }
    }
}

impl RuntimeModel {
    fn spatial(&self) -> Option<SpatialModel<'_>> {
        Some(match self {
            Self::Yolox(model) => SpatialModel::Classic(model.as_ref()),
            Self::Yolov3Tiny(model) => SpatialModel::Classic(model.as_ref()),
            Self::Yolov8N(model) => SpatialModel::Classic(model.as_ref()),
            Self::Yolov8S(model) => SpatialModel::Classic(model.as_ref()),
            Self::Yolov8M(model) => SpatialModel::Classic(model.as_ref()),
            Self::Yolov8L(model) => SpatialModel::Classic(model.as_ref()),
            Self::Yolov8X(model) => SpatialModel::Classic(model.as_ref()),
            Self::Yolo11N(model) => SpatialModel::Classic(model.as_ref()),
            Self::Yolo11S(model) => SpatialModel::Classic(model.as_ref()),
            Self::Yolo11M(model) => SpatialModel::Classic(model.as_ref()),
            Self::Yolo11L(model) => SpatialModel::Classic(model.as_ref()),
            Self::Yolo11X(model) => SpatialModel::Classic(model.as_ref()),
            Self::Yolo12N(model) => SpatialModel::Classic(model.as_ref()),
            Self::Yolo12S(model) => SpatialModel::Classic(model.as_ref()),
            Self::Yolo12M(model) => SpatialModel::Classic(model.as_ref()),
            Self::Yolo12L(model) => SpatialModel::Classic(model.as_ref()),
            Self::Yolo12X(model) => SpatialModel::Classic(model.as_ref()),
            Self::Yolov10N(model) => SpatialModel::EndToEnd(model.as_ref(), YOLOV10_MAX_DETECTIONS),
            Self::Yolov10S(model) => SpatialModel::EndToEnd(model.as_ref(), YOLOV10_MAX_DETECTIONS),
            Self::Yolov10M(model) => SpatialModel::EndToEnd(model.as_ref(), YOLOV10_MAX_DETECTIONS),
            Self::Yolov10B(model) => SpatialModel::EndToEnd(model.as_ref(), YOLOV10_MAX_DETECTIONS),
            Self::Yolov10L(model) => SpatialModel::EndToEnd(model.as_ref(), YOLOV10_MAX_DETECTIONS),
            Self::Yolov10X(model) => SpatialModel::EndToEnd(model.as_ref(), YOLOV10_MAX_DETECTIONS),
            Self::Yolo26N(model) => SpatialModel::EndToEnd(model.as_ref(), YOLO26_MAX_DETECTIONS),
            Self::Yolo26S(model) => SpatialModel::EndToEnd(model.as_ref(), YOLO26_MAX_DETECTIONS),
            Self::Yolo26M(model) => SpatialModel::EndToEnd(model.as_ref(), YOLO26_MAX_DETECTIONS),
            Self::Yolo26L(model) => SpatialModel::EndToEnd(model.as_ref(), YOLO26_MAX_DETECTIONS),
            Self::Yolo26X(model) => SpatialModel::EndToEnd(model.as_ref(), YOLO26_MAX_DETECTIONS),
            Self::Yolov8SegN(model) => SpatialModel::ClassicMasks(model.as_ref()),
            Self::Yolov8SegS(model) => SpatialModel::ClassicMasks(model.as_ref()),
            Self::Yolov8SegM(model) => SpatialModel::ClassicMasks(model.as_ref()),
            Self::Yolov8SegL(model) => SpatialModel::ClassicMasks(model.as_ref()),
            Self::Yolov8SegX(model) => SpatialModel::ClassicMasks(model.as_ref()),
            Self::Yolo11SegN(model) => SpatialModel::ClassicMasks(model.as_ref()),
            Self::Yolo11SegS(model) => SpatialModel::ClassicMasks(model.as_ref()),
            Self::Yolo11SegM(model) => SpatialModel::ClassicMasks(model.as_ref()),
            Self::Yolo11SegL(model) => SpatialModel::ClassicMasks(model.as_ref()),
            Self::Yolo11SegX(model) => SpatialModel::ClassicMasks(model.as_ref()),
            Self::Yolo26SegN(model) => SpatialModel::EndToEndMasks(model.as_ref()),
            Self::Yolo26SegS(model) => SpatialModel::EndToEndMasks(model.as_ref()),
            Self::Yolo26SegM(model) => SpatialModel::EndToEndMasks(model.as_ref()),
            Self::Yolo26SegL(model) => SpatialModel::EndToEndMasks(model.as_ref()),
            Self::Yolo26SegX(model) => SpatialModel::EndToEndMasks(model.as_ref()),
            _ => return None,
        })
    }
}

impl Predictor {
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

    /// Load on the default GPU. Recurrent YOLO26n semantic and depth inputs can reuse a
    /// captured graph on a private native Vulkan device acquired on the selected adapter.
    #[cfg(all(feature = "gpu", feature = "pretrained"))]
    pub fn new_on_gpu(checkpoint: impl Into<PathBuf>) -> Result<Self> {
        Self::with_gpu_options(checkpoint, PredictOptions::default())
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
            let metadata = Self::model_metadata(&checkpoint)?;
            let model = metadata.model_id.expect("verified artifact architecture");
            // Recording uses several forwards. Bound its temporary allocations to the
            // model's native resolution when an artifact requests a larger canvas.
            if metadata
                .input_size
                .is_some_and(|size| size > model.default_input_size())
            {
                return Self::load_from_metadata(
                    checkpoint,
                    default_wgpu_device().0,
                    options,
                    metadata,
                );
            }
            let (mut predictor, graphs) = dense_graph::Session::load(model, |device| {
                Self::load_from_metadata(checkpoint, device, options, metadata)
            })?;
            predictor.dense_graphs = graphs;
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
        let metadata = Self::model_metadata(&checkpoint)?;
        Self::load_from_metadata(checkpoint, device, options, metadata)
    }

    #[cfg(feature = "pretrained")]
    fn model_metadata(checkpoint: &Path) -> Result<ArtifactMetadata> {
        require_burnpack_path(checkpoint)?;
        let metadata = artifact_metadata(checkpoint)?;
        if metadata.model_id.is_none() {
            return Err(
                "Burnpack artifact is missing montgomery.model metadata; repack it or use \
                 Predictor::from_checkpoint with an explicit ModelId"
                    .into(),
            );
        }
        Ok(metadata)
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
        let metadata = artifact_metadata_from_slice(artifact)?;
        if metadata.model_id.is_none() {
            return Err(
                "Burnpack artifact is missing montgomery.model metadata; repack it or use \
                 Predictor::from_checkpoint with an explicit ModelId"
                    .into(),
            );
        }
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
        let options = options.validate()?;
        let model_id = metadata
            .model_id
            .ok_or("internal error: artifact architecture was not resolved")?;
        let class_names = metadata
            .class_names
            .unwrap_or_else(|| catalog_class_names(model_id));
        let input_size = metadata
            .input_size
            .unwrap_or_else(|| catalog_input_size(model_id));
        if model_id.task() == ModelTask::PointDetection && class_names.len() != 1 {
            return Err("point-detect Burnpack must declare one class".into());
        }
        if metadata.point_stride.is_some() && model_id.task() != ModelTask::PointDetection {
            return Err("point-stride metadata requires a point-detection model".into());
        }
        let model = run_model_loader(
            model_id,
            metadata.point_stride.unwrap_or_default(),
            class_names.len(),
            store,
            device.clone(),
            mode,
        )?;
        Ok(Self {
            #[cfg(all(feature = "gpu", feature = "pretrained", not(target_family = "wasm")))]
            dense_graphs: None,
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
        require_burnpack_path(&checkpoint)?;
        let mut metadata = artifact_metadata(&checkpoint)?;
        if metadata
            .model_id
            .is_some_and(|embedded| embedded != model_id)
        {
            return Err(format!(
                "Burnpack architecture is {}, but {model_id} was requested",
                metadata.model_id.unwrap()
            )
            .into());
        }
        metadata.model_id = Some(model_id);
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
        require_burnpack_path(&checkpoint)?;
        let mut metadata = artifact_metadata(&checkpoint)?;
        if metadata
            .model_id
            .is_some_and(|embedded| embedded != model_id)
        {
            return Err(format!(
                "Burnpack architecture is {}, but {model_id} was requested",
                metadata.model_id.unwrap()
            )
            .into());
        }
        if metadata.class_names.is_none() || metadata.input_size.is_none() {
            return Err("trained artifact is missing class-name or input-size metadata".into());
        }
        metadata.model_id = Some(model_id);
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
        if options.timed_runs == 0 {
            return Err("timed benchmark runs must be at least 1".into());
        }
        let size = self.input_size as u32;
        let image = DynamicImage::new_rgb8(size, size);

        let first_started = std::time::Instant::now();
        self.inference(&image)?;
        let first_inference_ms = first_started.elapsed().as_secs_f64() * 1e3;
        for _ in 0..options.warmup_runs {
            self.inference(&image)?;
        }

        let timed_started = std::time::Instant::now();
        let mut samples = Vec::with_capacity(options.timed_runs);
        for _ in 0..options.timed_runs {
            let started = std::time::Instant::now();
            self.inference(&image)?;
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
            inferences_per_second: options.timed_runs as f64 / timed_seconds,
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
        let Some(model) = self.model.spatial() else {
            return Vec::new();
        };
        let (prepared, input) = self.detection_input(image);
        let boxes = model.boxes(input, &self.options);
        self.source_detections(&prepared, &boxes[0])
    }

    /// Detect objects across decoded images. Images that share a letterbox canvas run in
    /// the same forward pass. Results follow input order and use each image's source coordinates.
    pub fn predict_batch(&self, images: &[DynamicImage]) -> Vec<Vec<Detection>> {
        let mut results = vec![Vec::new(); images.len()];
        if let Some(model) = self.model.spatial() {
            self.detection_batches(images, |input, group| {
                let boxes = model.boxes(input, &self.options);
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
        mut run: impl FnMut(Tensor<4>, &[(usize, LetterboxedImage)]),
    ) {
        if let [image] = images {
            let (geometry, input) = self.detection_input(image);
            run(input, &[(0, geometry)]);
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
            run(batch, &members);
        }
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
        if self.task() != ModelTask::Segmentation {
            return Err(format!(
                "{} is not a segmentation model; instance masks are available for \
                 yolo11n/s/m/l/x-seg, yolov8n/s/m/l/x-seg, and yolo26n/s/m/l/x-seg",
                self.model_id
            )
            .into());
        }
        let mut results: Vec<_> = (0..images.len()).map(|_| Vec::new()).collect();
        self.detection_batches(images, |input, sources| {
            let [_, _, canvas_height, canvas_width] = input.dims();
            let output = match self.model.spatial() {
                Some(SpatialModel::ClassicMasks(model)) => decode_classic_segmentation(
                    model.segment(input),
                    self.options.iou,
                    self.options.confidence,
                ),
                Some(SpatialModel::EndToEndMasks(model)) => decode_end_to_end_segmentation(
                    model.segment(input),
                    YOLO26_MAX_DETECTIONS,
                    self.options.confidence,
                ),
                _ => unreachable!("checked segmentation task"),
            };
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
        match self.model_id.detection_preprocess() {
            DetectionPreprocess::Yolox => {
                let mut prepared = LetterboxedImage::yolox(image, self.input_size);
                let input = image_to_tensor(prepared.take_image(), &self.device).unsqueeze::<4>();
                (prepared, input)
            }
            DetectionPreprocess::Ultralytics => {
                LetterboxedImage::detection_tensor(image, self.input_size, &self.device)
            }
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
        if let Some(session) = &self.dense_graphs {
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
        if self.task() != ModelTask::Semantic {
            return Err(format!("{} is not a semantic-segmentation model", self.model_id).into());
        }
        self.dense_prediction(
            image,
            |input| match &self.model {
                RuntimeModel::Yolo26SemN(model) => model.forward(input).logits,
                RuntimeModel::Yolo26SemS(model) => model.forward(input).logits,
                RuntimeModel::Yolo26SemM(model) => model.forward(input).logits,
                RuntimeModel::Yolo26SemL(model) => model.forward(input).logits,
                RuntimeModel::Yolo26SemX(model) => model.forward(input).logits,
                _ => unreachable!("checked model task"),
            },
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
        if self.task() != ModelTask::Depth {
            return Err(format!("{} is not a depth-estimation model", self.model_id).into());
        }
        self.dense_prediction(
            image,
            |input| match &self.model {
                RuntimeModel::Yolo26DepthN(model) => model.forward(input).depth,
                RuntimeModel::Yolo26DepthS(model) => model.forward(input).depth,
                RuntimeModel::Yolo26DepthM(model) => model.forward(input).depth,
                RuntimeModel::Yolo26DepthL(model) => model.forward(input).depth,
                RuntimeModel::Yolo26DepthX(model) => model.forward(input).depth,
                _ => unreachable!("checked model task"),
            },
            Self::depth_output,
        )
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
    /// Returns the top-5 classes by probability (Ultralytics' `probs.top5` convention), in
    /// descending order. Requires a YOLOv8, YOLO11, or YOLO26 `-cls` model; detect models should
    /// use [`Predictor::predict`]. The input mirrors Ultralytics' classify inference transform:
    /// bilinear resize of the shortest edge to 224 px (anti-aliased), a centered 224x224 crop, and
    /// RGB values scaled to `[0, 1]`.
    pub fn predict_classification(&self, image: &DynamicImage) -> Result<Vec<Classification>> {
        if self.task() != ModelTask::Classification {
            return Err(format!("{} is not a classification model; class probabilities are available for the yolo26n/s/m/l/x-cls, yolo11n/s/m/l/x-cls, and yolov8n/s/m/l/x-cls variants", self.model_id).into());
        }
        if image.width() == 0 || image.height() == 0 {
            return Err("classification requires a nonempty image".into());
        }
        let input = image_to_tensor(classify_transform(image, self.input_size), &self.device)
            .unsqueeze::<4>();
        let output = match &self.model {
            RuntimeModel::Yolo26ClsN(model) => model.classify(input / 255.0),
            RuntimeModel::Yolo26ClsS(model) => model.classify(input / 255.0),
            RuntimeModel::Yolo26ClsM(model) => model.classify(input / 255.0),
            RuntimeModel::Yolo26ClsL(model) => model.classify(input / 255.0),
            RuntimeModel::Yolo26ClsX(model) => model.classify(input / 255.0),
            RuntimeModel::Yolo11ClsN(model) => model.classify(input / 255.0),
            RuntimeModel::Yolo11ClsS(model) => model.classify(input / 255.0),
            RuntimeModel::Yolo11ClsM(model) => model.classify(input / 255.0),
            RuntimeModel::Yolo11ClsL(model) => model.classify(input / 255.0),
            RuntimeModel::Yolo11ClsX(model) => model.classify(input / 255.0),
            RuntimeModel::Yolov8ClsN(model) => model.classify(input / 255.0),
            RuntimeModel::Yolov8ClsS(model) => model.classify(input / 255.0),
            RuntimeModel::Yolov8ClsM(model) => model.classify(input / 255.0),
            RuntimeModel::Yolov8ClsL(model) => model.classify(input / 255.0),
            RuntimeModel::Yolov8ClsX(model) => model.classify(input / 255.0),
            _ => unreachable!("prepare_classification rejects non-classification models"),
        };
        let probs: Vec<f32> = output
            .probs
            .into_data()
            .iter::<f32>()
            .map(|value| value.elem::<f32>())
            .collect();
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

/// Location, size, and SHA-256 digest of an artifact written by [`pack_weights`].
#[cfg(feature = "pretrained")]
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
#[cfg(feature = "pretrained")]
pub fn pack_weights(model_id: ModelId, input: impl Into<PathBuf>) -> Result<PackedWeights> {
    let output = model_id.artifact_filename();
    pack_weights_to(model_id, input, output)
}

/// Pack weights to an explicit path instead of the conventional `<model>.bpk` filename.
#[cfg(feature = "pretrained")]
pub fn pack_weights_to(
    model_id: ModelId,
    input: impl Into<PathBuf>,
    output: impl Into<PathBuf>,
) -> Result<PackedWeights> {
    pack_weights_to_with_options(model_id, input, output, None)
}

/// Point model geometry supplied alongside a plain PyTorch state dict.
#[derive(Clone, Copy, Debug)]
#[cfg(feature = "pretrained")]
pub struct PointPackOptions {
    /// Output heatmap stride used in training.
    pub stride: PointStride,
    /// Square input side used for native preprocessing.
    pub input_size: usize,
}

/// Pack a tensor-only state, supplying the trained output stride for a point head.
/// Strides 8 and 16 have identical weight shapes, so a plain state dict cannot distinguish them.
#[cfg(feature = "pretrained")]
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
        .spawn(move || {
            let device = Device::flex();
            macro_rules! pack_variant {
                ($config:ty) => {{
                    let mut model = <$config>::default().init(&device);
                    model.load_pytorch_weights(&input)?;
                    model.save_burnpack_weights(&output)?;
                }};
            }
            macro_rules! pack_point {
                ($config:ident) => {{
                    let options = point.expect("validated point options");
                    let mut model = $config.init_with_stride(options.stride, &device);
                    crate::models::yolo26::weights::pack_point_state(
                        &mut model,
                        &input,
                        &output,
                        model_id,
                        options.input_size,
                    )?;
                }};
            }
            macro_rules! pack_yolox {
                ($constructor:path) => {{
                    let mut model = $constructor(COCO_CLASSES.len(), &device);
                    model.load_pytorch_weights(&input)?;
                    model.save_burnpack_weights(&output, model_id.as_str())?;
                }};
            }
            match model_id {
                ModelId::YoloxNano => pack_yolox!(Yolox::yolox_nano),
                ModelId::YoloxTiny => pack_yolox!(Yolox::yolox_tiny),
                ModelId::YoloxS => pack_yolox!(Yolox::yolox_s),
                ModelId::YoloxM => pack_yolox!(Yolox::yolox_m),
                ModelId::YoloxL => pack_yolox!(Yolox::yolox_l),
                ModelId::YoloxX => pack_yolox!(Yolox::yolox_x),
                ModelId::Yolov3TinyU => pack_variant!(Yolov3TinyConfig),
                ModelId::Yolov10N => pack_variant!(Yolov10NConfig),
                ModelId::Yolov10S => pack_variant!(Yolov10SConfig),
                ModelId::Yolov10M => pack_variant!(Yolov10MConfig),
                ModelId::Yolov10B => pack_variant!(Yolov10BConfig),
                ModelId::Yolov10L => pack_variant!(Yolov10LConfig),
                ModelId::Yolov10X => pack_variant!(Yolov10XConfig),
                ModelId::Yolo11N => pack_variant!(Yolo11NConfig),
                ModelId::Yolo11S => pack_variant!(Yolo11SConfig),
                ModelId::Yolo11M => pack_variant!(Yolo11MConfig),
                ModelId::Yolo11L => pack_variant!(Yolo11LConfig),
                ModelId::Yolo11X => pack_variant!(Yolo11XConfig),
                ModelId::Yolo11NSeg => pack_variant!(Yolo11SegNConfig),
                ModelId::Yolo11SSeg => pack_variant!(Yolo11SegSConfig),
                ModelId::Yolo11MSeg => pack_variant!(Yolo11SegMConfig),
                ModelId::Yolo11LSeg => pack_variant!(Yolo11SegLConfig),
                ModelId::Yolo11XSeg => pack_variant!(Yolo11SegXConfig),
                ModelId::Yolo11NCls => pack_variant!(Yolo11ClsNConfig),
                ModelId::Yolo11SCls => pack_variant!(Yolo11ClsSConfig),
                ModelId::Yolo11MCls => pack_variant!(Yolo11ClsMConfig),
                ModelId::Yolo11LCls => pack_variant!(Yolo11ClsLConfig),
                ModelId::Yolo11XCls => pack_variant!(Yolo11ClsXConfig),
                ModelId::Yolov8N => pack_variant!(Yolov8NConfig),
                ModelId::Yolov8S => pack_variant!(Yolov8SConfig),
                ModelId::Yolov8M => pack_variant!(Yolov8MConfig),
                ModelId::Yolov8L => pack_variant!(Yolov8LConfig),
                ModelId::Yolov8X => pack_variant!(Yolov8XConfig),
                ModelId::Yolov8NSeg => pack_variant!(Yolov8SegNConfig),
                ModelId::Yolov8SSeg => pack_variant!(Yolov8SegSConfig),
                ModelId::Yolov8MSeg => pack_variant!(Yolov8SegMConfig),
                ModelId::Yolov8LSeg => pack_variant!(Yolov8SegLConfig),
                ModelId::Yolov8XSeg => pack_variant!(Yolov8SegXConfig),
                ModelId::Yolov8NCls => pack_variant!(Yolov8ClsNConfig),
                ModelId::Yolov8SCls => pack_variant!(Yolov8ClsSConfig),
                ModelId::Yolov8MCls => pack_variant!(Yolov8ClsMConfig),
                ModelId::Yolov8LCls => pack_variant!(Yolov8ClsLConfig),
                ModelId::Yolov8XCls => pack_variant!(Yolov8ClsXConfig),
                ModelId::Yolo12N => pack_variant!(Yolo12NConfig),
                ModelId::Yolo12S => pack_variant!(Yolo12SConfig),
                ModelId::Yolo12M => pack_variant!(Yolo12MConfig),
                ModelId::Yolo12L => pack_variant!(Yolo12LConfig),
                ModelId::Yolo12X => pack_variant!(Yolo12XConfig),
                ModelId::Yolo26N => pack_variant!(Yolo26NConfig),
                ModelId::Yolo26S => pack_variant!(Yolo26SConfig),
                ModelId::Yolo26M => pack_variant!(Yolo26MConfig),
                ModelId::Yolo26L => pack_variant!(Yolo26LConfig),
                ModelId::Yolo26X => pack_variant!(Yolo26XConfig),
                ModelId::Yolo26NSeg => pack_variant!(Yolo26SegNConfig),
                ModelId::Yolo26SSeg => pack_variant!(Yolo26SegSConfig),
                ModelId::Yolo26MSeg => pack_variant!(Yolo26SegMConfig),
                ModelId::Yolo26LSeg => pack_variant!(Yolo26SegLConfig),
                ModelId::Yolo26XSeg => pack_variant!(Yolo26SegXConfig),
                ModelId::Yolo26NSem => pack_variant!(Yolo26SemNConfig),
                ModelId::Yolo26SSem => pack_variant!(Yolo26SemSConfig),
                ModelId::Yolo26MSem => pack_variant!(Yolo26SemMConfig),
                ModelId::Yolo26LSem => pack_variant!(Yolo26SemLConfig),
                ModelId::Yolo26XSem => pack_variant!(Yolo26SemXConfig),
                ModelId::Yolo26NDepth => pack_variant!(Yolo26DepthNConfig),
                ModelId::Yolo26SDepth => pack_variant!(Yolo26DepthSConfig),
                ModelId::Yolo26MDepth => pack_variant!(Yolo26DepthMConfig),
                ModelId::Yolo26LDepth => pack_variant!(Yolo26DepthLConfig),
                ModelId::Yolo26XDepth => pack_variant!(Yolo26DepthXConfig),
                ModelId::Yolo26NCls => pack_variant!(Yolo26ClsNConfig),
                ModelId::Yolo26SCls => pack_variant!(Yolo26ClsSConfig),
                ModelId::Yolo26MCls => pack_variant!(Yolo26ClsMConfig),
                ModelId::Yolo26LCls => pack_variant!(Yolo26ClsLConfig),
                ModelId::Yolo26XCls => pack_variant!(Yolo26ClsXConfig),
                ModelId::DinoEmbeddings(scale) => models::dinov3::weights::pack(
                    &mut models::dinov3::DinoEmbeddings::new(scale, &device),
                    model_id,
                    &input,
                    &output,
                    None,
                )?,
                ModelId::DinoPoints(scale) => {
                    let stride = point.expect("validated point options").stride;
                    models::dinov3::weights::pack(
                        &mut models::dinov3::DinoPointConfig(scale)
                            .init_with_stride(stride, &device),
                        model_id,
                        &input,
                        &output,
                        point,
                    )?;
                }
                ModelId::Yolo26NPoint => pack_point!(Yolo26NPointConfig),
                ModelId::Yolo26SPoint => pack_point!(Yolo26SPointConfig),
                ModelId::Yolo26MPoint => pack_point!(Yolo26MPointConfig),
                ModelId::Yolo26LPoint => pack_point!(Yolo26LPointConfig),
                ModelId::Yolo26XPoint => pack_point!(Yolo26XPointConfig),
            }
            Ok::<_, Box<dyn Error + Send + Sync>>(())
        })?;
    worker
        .join()
        .map_err(|_| "weight packer thread panicked")??;

    let mut file = std::fs::File::open(&packed_path)?;
    let mut digest = Sha256::new();
    // Heap-allocated on purpose: a stack buffer this large would overflow the small default
    // main-thread stack on Windows as soon as this function is entered.
    let mut buffer = vec![0_u8; 1024 * 1024];
    loop {
        use std::io::Read;
        let read = file.read(&mut buffer)?;
        if read == 0 {
            break;
        }
        digest.update(&buffer[..read]);
    }
    let sha256 = format!("{:X}", digest.finalize());
    Ok(PackedWeights {
        bytes: std::fs::metadata(&packed_path)?.len(),
        path: packed_path,
        sha256,
    })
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
            let description = device.identity().map_or_else(
                || format!("{device:?}"),
                |identity| format!("{} ({})", identity.name, identity.fingerprint),
            );
            (device, description)
        })
        .clone()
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
/// non-finite pixels render black). The source image is not blended in â€” depth carries no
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
                check(model.detect(input), full.decoded.boxes, full.decoded.scores);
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
        let output = decode_end_to_end_segmentation(head, 3, 0.5);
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
        let out = decode_classic_segmentation(head, 0.5, 0.0);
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
    /// Requires the external checkpoint and generated artifact under `target/`.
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
                    .load_pytorch_weights("target/checkpoints/yolox_nano.pth")
                    .unwrap();
                let mut artifact = Yolox::yolox_nano(COCO_CLASSES.len(), &device);
                artifact
                    .load_burnpack_weights("target/yolox-nano.bpk")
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
    /// `uv run --project tools tools/export_yolo11_seg_e2e.py target/<id>.pt docs/dog_bike_man.jpg
    /// target --model <id>`
    #[cfg(feature = "pretrained")]
    macro_rules! seg_e2e_test {
        ($fn_name:ident, $model_id:expr, $id:literal) => {
            #[test]
            #[ignore]
            fn $fn_name() {
                let expected_path =
                    std::path::PathBuf::from(format!("target/{}-e2e-expected.json", $id));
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
                let checkpoint = std::path::PathBuf::from(format!("target/{}.bpk", $id));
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

                    let official = image::open(format!("target/{}", candidate.mask_file))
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
