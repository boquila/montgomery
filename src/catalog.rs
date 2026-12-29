//! Stable model identities and the concrete graph selected by each one.

use std::{fmt, str::FromStr};

use serde::{Deserialize, Serialize};

use crate::{
    CLASSIFY_INPUT_SIZE, DEPTH_INPUT_SIZE, INPUT_SIZE, SEMANTIC_INPUT_SIZE,
    models::{dinov3::DinoScale, efficientnetv2::EfficientConfig},
};

/// Architecture family shared by all of its scales and tasks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename = "ExportFamily", rename_all = "kebab-case")]
pub enum ModelFamily {
    Yolox,
    Yolov3Tiny,
    Yolov10,
    Yolo11,
    Yolov8,
    Yolo12,
    Yolo26,
    Dinov3,
    Efficientnetv2,
}

/// Prediction returned by an artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ModelTask {
    /// Source-image XYXY boxes.
    Detection,
    /// One boolean mask per detected instance.
    Segmentation,
    /// One class ID per pixel.
    Semantic,
    /// Depth in meters per pixel.
    Depth,
    /// Ranked image labels.
    Classification,
    /// Class-agnostic centers in source-image pixels.
    #[serde(rename = "point-detect")]
    PointDetection,
    /// An image descriptor and optional patch grid.
    Embeddings,
}

#[cfg(feature = "onnx")]
macro_rules! graph_config {
    (Yolox, $name:literal) => {
        $name
    };
    (Yolov3Tiny, $name:literal) => {
        "yolov3-tiny.yaml"
    };
    ($family:ident, $name:literal, $base:ident) => {
        ModelId::$base.graph_config()
    };
    ($family:ident, $name:literal) => {
        concat!($name, ".yaml")
    };
}

// Burnpack metadata follows the constructor even when callers build a graph directly.
#[cfg(feature = "pretrained")]
macro_rules! bind_config {
    (Yolox, $id:ident, $builder:path) => {};
    ($family:ident, $id:ident, $config:path) => {
        impl $config {
            pub(crate) const fn model_id(&self) -> ModelId {
                ModelId::$id
            }
        }
    };
}

// Preserve the original externally tagged unit variants on the wire. Binary serializers
// use their declaration order as a discriminant, while JSON uses their Serde names.
macro_rules! model_catalog {
    (
        $( $family:ident :: $task:ident {
            $( $(#[$attr:meta])* $variant:ident ($size:ident, $($ctor:ident)::+)
               $(from $base:ident)? => $name:literal $(| $alias:literal)*
               $(serde($($wire_attr:tt)*))?, )+
        } )+
        ;
        $( $scale:ident => ($embedding:ident, $point:ident), )+
        ;
        $( $config:ident => $wire:ident => $efficient_name:literal, )+
    ) => {
        /// Stable identifier for an architecture, scale and task.
        #[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
        #[serde(from = "WireModelId", into = "WireModelId")]
        pub enum ModelId {
            $( $( $(#[$attr])* $variant, )+ )+
            DinoEmbeddings(DinoScale),
            DinoPoints(DinoScale),
            EfficientNet(EfficientConfig),
        }

        #[derive(Serialize, Deserialize)]
        #[serde(rename = "ModelId", rename_all = "kebab-case")]
        enum WireModelId {
            $( $( $(#[serde($($wire_attr)*)])? $variant, )+ )+
            $( $embedding, $point, )+
            $( #[serde(rename = $efficient_name)] $wire, )+
        }

        impl From<ModelId> for WireModelId {
            fn from(id: ModelId) -> Self {
                match id {
                    $( ModelId::EfficientNet(EfficientConfig::$config) => Self::$wire, )+
                    $( $( ModelId::$variant => Self::$variant, )+ )+
                    $( ModelId::DinoEmbeddings(DinoScale::$scale) => Self::$embedding,
                       ModelId::DinoPoints(DinoScale::$scale) => Self::$point, )+
                }
            }
        }

        impl From<WireModelId> for ModelId {
            fn from(id: WireModelId) -> Self {
                match id {
                    $( WireModelId::$wire => Self::EfficientNet(EfficientConfig::$config), )+
                    $( $( WireModelId::$variant => Self::$variant, )+ )+
                    $( WireModelId::$embedding => Self::DinoEmbeddings(DinoScale::$scale),
                       WireModelId::$point => Self::DinoPoints(DinoScale::$scale), )+
                }
            }
        }

        impl ModelId {
            /// All public models in display order. Wire indices follow the original declaration order.
            pub const ALL: [Self; 103] = [
                $( Self::DinoEmbeddings(DinoScale::$scale),
                   Self::DinoPoints(DinoScale::$scale), )+
                $( $( Self::$variant, )+ )+
                $( Self::EfficientNet(EfficientConfig::$config), )+
            ];

            fn parse_name(value: &str) -> Option<Self> {
                match value {
                    $( $( $name $(| $alias)* => Some(Self::$variant), )+ )+
                    $( $efficient_name => Some(Self::EfficientNet(EfficientConfig::$config)), )+
                    _ => DinoScale::ALL.into_iter().find_map(|scale| {
                        if value == scale.model_name(false) {
                            Some(Self::DinoEmbeddings(scale))
                        } else if value == scale.model_name(true) {
                            Some(Self::DinoPoints(scale))
                        } else {
                            None
                        }
                    }),
                }
            }

            /// Canonical CLI and Burnpack name. Serialized IDs retain their original spelling.
            pub const fn as_str(self) -> &'static str {
                match self {
                    $(Self::EfficientNet(EfficientConfig::$config) => $efficient_name,)+
                    $( $( Self::$variant => $name, )+ )+
                    Self::DinoEmbeddings(scale) => scale.model_name(false),
                    Self::DinoPoints(scale) => scale.model_name(true),
                }
            }

            /// Prediction task encoded in the model ID.
            pub const fn task(self) -> ModelTask {
                match self {
                    $( $( Self::$variant => ModelTask::$task, )+ )+
                    Self::DinoEmbeddings(_) => ModelTask::Embeddings,
                    Self::DinoPoints(_) => ModelTask::PointDetection,
                    Self::EfficientNet(_) => ModelTask::Classification,
                }
            }

            pub(crate) const fn family(self) -> ModelFamily {
                match self {
                    $( $( Self::$variant )|+ => ModelFamily::$family, )+
                    Self::DinoEmbeddings(_) | Self::DinoPoints(_) => ModelFamily::Dinov3,
                    Self::EfficientNet(_) => ModelFamily::Efficientnetv2,
                }
            }

            #[cfg(feature = "training")]
            pub(crate) const fn point_variant(self) -> Option<Self> {
                match self {
                    $( $( $( Self::$base => Some(Self::$variant), )? )+ )+
                    Self::DinoEmbeddings(scale) => Some(Self::DinoPoints(scale)),
                    _ => None,
                }
            }

            #[cfg(feature = "onnx")]
            pub(crate) const fn scale(self) -> &'static str {
                match self {
                    $( $( Self::$variant => stringify!($size), )+ )+
                    Self::DinoEmbeddings(scale) | Self::DinoPoints(scale) => scale.name(),
                    Self::EfficientNet(EfficientConfig::Small) => "s",
                    Self::EfficientNet(EfficientConfig::Large) => "l",
                    Self::EfficientNet(_) => "m",
                }
            }

            #[cfg(feature = "onnx")]
            pub(crate) const fn graph_config(self) -> &'static str {
                match self {
                    $( $( Self::$variant => graph_config!($family, $name $(, $base)?), )+ )+
                    Self::DinoEmbeddings(scale) | Self::DinoPoints(scale) => scale.model_name(false),
                    Self::EfficientNet(_) => self.as_str(),
                }
            }
        }

        $( $(
            #[cfg(feature = "pretrained")]
            bind_config!($family, $variant, crate::models::$($ctor)::+);
        )+ )+

        // Burn needs the concrete module type to load parameters and train. Each caller
        // supplies a local macro accepting (family, task, constructor).
        #[cfg(feature = "pretrained")]
        macro_rules! dispatch_model {
            ($id:expr, $apply:ident) => {
                match $id {
                    $( $( $crate::ModelId::$variant => $apply!($family, $task, $crate::models::$($ctor)::+), )+ )+
                    $crate::ModelId::EfficientNet(config) => $apply!(Efficientnetv2, Classification, config),
                    $crate::ModelId::DinoEmbeddings(_scale) => $apply!(Dinov3, Embeddings, _scale),
                    $crate::ModelId::DinoPoints(_scale) => $apply!(Dinov3, PointDetection, $crate::models::dinov3::DinoPointConfig(_scale)),
                }
            };
        }
        #[cfg(feature = "pretrained")]
        pub(crate) use dispatch_model;
    };
}

// Rows bind a scale and a concrete constructor to a CLI name and aliases.
// "from" pairs a point head with its detector for training and export.
model_catalog! {
    Yolox::Detection {
        #[default]
        YoloxNano(nano, yolox::Yolox::yolox_nano) => "yolox-nano" | "yolox_nano" | "nano",
        YoloxTiny(tiny, yolox::Yolox::yolox_tiny) => "yolox-tiny" | "yolox_tiny" | "tiny",
        YoloxS(s, yolox::Yolox::yolox_s) => "yolox-s" | "yolox_s" | "s",
        YoloxM(m, yolox::Yolox::yolox_m) => "yolox-m" | "yolox_m" | "m",
        YoloxL(l, yolox::Yolox::yolox_l) => "yolox-l" | "yolox_l" | "l",
        YoloxX(x, yolox::Yolox::yolox_x) => "yolox-x" | "yolox_x" | "x",
    }
    Yolov3Tiny::Detection {
        Yolov3TinyU(tiny, yolov3_tiny::Yolov3TinyConfig) => "yolov3-tinyu" | "yolov3_tinyu",
    }
    Yolov10::Detection {
        Yolov10N(n, yolov10::Yolov10NConfig) => "yolov10n" | "yolov10-nano",
        Yolov10S(s, yolov10::Yolov10SConfig) => "yolov10s" | "yolov10-small",
        Yolov10M(m, yolov10::Yolov10MConfig) => "yolov10m" | "yolov10-medium",
        Yolov10B(b, yolov10::Yolov10BConfig) => "yolov10b" | "yolov10-balanced",
        Yolov10L(l, yolov10::Yolov10LConfig) => "yolov10l" | "yolov10-large",
        Yolov10X(x, yolov10::Yolov10XConfig) => "yolov10x" | "yolov10-xlarge",
    }
    Yolo11::Detection {
        Yolo11N(n, yolo11::Yolo11NConfig) => "yolo11n" | "yolo11-nano",
        Yolo11S(s, yolo11::Yolo11SConfig) => "yolo11s" | "yolo11-small",
        Yolo11M(m, yolo11::Yolo11MConfig) => "yolo11m" | "yolo11-medium",
        Yolo11L(l, yolo11::Yolo11LConfig) => "yolo11l" | "yolo11-large",
        Yolo11X(x, yolo11::Yolo11XConfig) => "yolo11x" | "yolo11-xlarge",
    }
    Yolo11::Segmentation {
        Yolo11NSeg(n, yolo11::Yolo11SegNConfig) => "yolo11n-seg" | "yolo11n_seg",
        Yolo11SSeg(s, yolo11::Yolo11SegSConfig) => "yolo11s-seg" | "yolo11s_seg",
        Yolo11MSeg(m, yolo11::Yolo11SegMConfig) => "yolo11m-seg" | "yolo11m_seg",
        Yolo11LSeg(l, yolo11::Yolo11SegLConfig) => "yolo11l-seg" | "yolo11l_seg",
        Yolo11XSeg(x, yolo11::Yolo11SegXConfig) => "yolo11x-seg" | "yolo11x_seg",
    }
    Yolo11::Classification {
        Yolo11NCls(n, yolo11::Yolo11ClsNConfig) => "yolo11n-cls" | "yolo11n_cls",
        Yolo11SCls(s, yolo11::Yolo11ClsSConfig) => "yolo11s-cls" | "yolo11s_cls",
        Yolo11MCls(m, yolo11::Yolo11ClsMConfig) => "yolo11m-cls" | "yolo11m_cls",
        Yolo11LCls(l, yolo11::Yolo11ClsLConfig) => "yolo11l-cls" | "yolo11l_cls",
        Yolo11XCls(x, yolo11::Yolo11ClsXConfig) => "yolo11x-cls" | "yolo11x_cls",
    }
    Yolov8::Detection {
        Yolov8N(n, yolov8::Yolov8NConfig) => "yolov8n" | "yolov8-nano",
        Yolov8S(s, yolov8::Yolov8SConfig) => "yolov8s" | "yolov8-small",
        Yolov8M(m, yolov8::Yolov8MConfig) => "yolov8m" | "yolov8-medium",
        Yolov8L(l, yolov8::Yolov8LConfig) => "yolov8l" | "yolov8-large",
        Yolov8X(x, yolov8::Yolov8XConfig) => "yolov8x" | "yolov8-xlarge",
    }
    Yolov8::Segmentation {
        Yolov8NSeg(n, yolov8::Yolov8SegNConfig) => "yolov8n-seg" | "yolov8n_seg",
        Yolov8SSeg(s, yolov8::Yolov8SegSConfig) => "yolov8s-seg" | "yolov8s_seg",
        Yolov8MSeg(m, yolov8::Yolov8SegMConfig) => "yolov8m-seg" | "yolov8m_seg",
        Yolov8LSeg(l, yolov8::Yolov8SegLConfig) => "yolov8l-seg" | "yolov8l_seg",
        Yolov8XSeg(x, yolov8::Yolov8SegXConfig) => "yolov8x-seg" | "yolov8x_seg",
    }
    Yolov8::Classification {
        Yolov8NCls(n, yolov8::Yolov8ClsNConfig) => "yolov8n-cls" | "yolov8n_cls",
        Yolov8SCls(s, yolov8::Yolov8ClsSConfig) => "yolov8s-cls" | "yolov8s_cls",
        Yolov8MCls(m, yolov8::Yolov8ClsMConfig) => "yolov8m-cls" | "yolov8m_cls",
        Yolov8LCls(l, yolov8::Yolov8ClsLConfig) => "yolov8l-cls" | "yolov8l_cls",
        Yolov8XCls(x, yolov8::Yolov8ClsXConfig) => "yolov8x-cls" | "yolov8x_cls",
    }
    Yolo12::Detection {
        Yolo12N(n, yolo12::Yolo12NConfig) => "yolo12n" | "yolo12-nano",
        Yolo12S(s, yolo12::Yolo12SConfig) => "yolo12s" | "yolo12-small",
        Yolo12M(m, yolo12::Yolo12MConfig) => "yolo12m" | "yolo12-medium",
        Yolo12L(l, yolo12::Yolo12LConfig) => "yolo12l" | "yolo12-large",
        Yolo12X(x, yolo12::Yolo12XConfig) => "yolo12x" | "yolo12-xlarge",
    }
    Yolo26::Detection {
        Yolo26N(n, yolo26::Yolo26NConfig) => "yolo26n" | "yolo26-nano",
        Yolo26S(s, yolo26::Yolo26SConfig) => "yolo26s" | "yolo26-small",
        Yolo26M(m, yolo26::Yolo26MConfig) => "yolo26m" | "yolo26-medium",
        Yolo26L(l, yolo26::Yolo26LConfig) => "yolo26l" | "yolo26-large",
        Yolo26X(x, yolo26::Yolo26XConfig) => "yolo26x" | "yolo26-xlarge",
    }
    Yolo26::Segmentation {
        Yolo26NSeg(n, yolo26::Yolo26SegNConfig) => "yolo26n-seg" | "yolo26n_seg",
        Yolo26SSeg(s, yolo26::Yolo26SegSConfig) => "yolo26s-seg" | "yolo26s_seg",
        Yolo26MSeg(m, yolo26::Yolo26SegMConfig) => "yolo26m-seg" | "yolo26m_seg",
        Yolo26LSeg(l, yolo26::Yolo26SegLConfig) => "yolo26l-seg" | "yolo26l_seg",
        Yolo26XSeg(x, yolo26::Yolo26SegXConfig) => "yolo26x-seg" | "yolo26x_seg",
    }
    Yolo26::Semantic {
        Yolo26NSem(n, yolo26::Yolo26SemNConfig) => "yolo26n-sem" | "yolo26n_sem",
        Yolo26SSem(s, yolo26::Yolo26SemSConfig) => "yolo26s-sem" | "yolo26s_sem",
        Yolo26MSem(m, yolo26::Yolo26SemMConfig) => "yolo26m-sem" | "yolo26m_sem",
        Yolo26LSem(l, yolo26::Yolo26SemLConfig) => "yolo26l-sem" | "yolo26l_sem",
        Yolo26XSem(x, yolo26::Yolo26SemXConfig) => "yolo26x-sem" | "yolo26x_sem",
    }
    Yolo26::Depth {
        Yolo26NDepth(n, yolo26::Yolo26DepthNConfig) => "yolo26n-depth" | "yolo26n_depth",
        Yolo26SDepth(s, yolo26::Yolo26DepthSConfig) => "yolo26s-depth" | "yolo26s_depth",
        Yolo26MDepth(m, yolo26::Yolo26DepthMConfig) => "yolo26m-depth" | "yolo26m_depth",
        Yolo26LDepth(l, yolo26::Yolo26DepthLConfig) => "yolo26l-depth" | "yolo26l_depth",
        Yolo26XDepth(x, yolo26::Yolo26DepthXConfig) => "yolo26x-depth" | "yolo26x_depth",
    }
    Yolo26::Classification {
        Yolo26NCls(n, yolo26::Yolo26ClsNConfig) => "yolo26n-cls" | "yolo26n_cls",
        Yolo26SCls(s, yolo26::Yolo26ClsSConfig) => "yolo26s-cls" | "yolo26s_cls",
        Yolo26MCls(m, yolo26::Yolo26ClsMConfig) => "yolo26m-cls" | "yolo26m_cls",
        Yolo26LCls(l, yolo26::Yolo26ClsLConfig) => "yolo26l-cls" | "yolo26l_cls",
        Yolo26XCls(x, yolo26::Yolo26ClsXConfig) => "yolo26x-cls" | "yolo26x_cls",
    }
    Yolo26::PointDetection {
        Yolo26NPoint(n, yolo26::Yolo26NPointConfig) from Yolo26N => "yolo26n-point" | "yolo26n_point"
            serde(rename = "yolo26n-point", alias = "yolo26-n-point"),
        Yolo26SPoint(s, yolo26::Yolo26SPointConfig) from Yolo26S => "yolo26s-point" | "yolo26s_point"
            serde(rename = "yolo26s-point"),
        Yolo26MPoint(m, yolo26::Yolo26MPointConfig) from Yolo26M => "yolo26m-point" | "yolo26m_point"
            serde(rename = "yolo26m-point"),
        Yolo26LPoint(l, yolo26::Yolo26LPointConfig) from Yolo26L => "yolo26l-point" | "yolo26l_point"
            serde(rename = "yolo26l-point"),
        Yolo26XPoint(x, yolo26::Yolo26XPointConfig) from Yolo26X => "yolo26x-point" | "yolo26x_point"
            serde(rename = "yolo26x-point"),
    }
    ;
    Small => (Dinov3Vits16, Dinov3Vits16Point),
    SmallPlus => (Dinov3Vits16plus, Dinov3Vits16plusPoint),
    Base => (Dinov3Vitb16, Dinov3Vitb16Point),
    Large => (Dinov3Vitl16, Dinov3Vitl16Point),
    HugePlus => (Dinov3Vith16plus, Dinov3Vith16plusPoint),
    SevenB => (Dinov3Vit7b16, Dinov3Vit7b16Point),
    ConvNextTiny => (Dinov3ConvnextTiny, Dinov3ConvnextTinyPoint),
    ConvNextSmall => (Dinov3ConvnextSmall, Dinov3ConvnextSmallPoint),
    ConvNextBase => (Dinov3ConvnextBase, Dinov3ConvnextBasePoint),
    ConvNextLarge => (Dinov3ConvnextLarge, Dinov3ConvnextLargePoint),
    ;
    Small => Efficientnetv2S => "efficientnetv2-s",
    Medium => Efficientnetv2M => "efficientnetv2-m",
    Large => Efficientnetv2L => "efficientnetv2-l",
    SpeciesCrop => SpeciesnetCrop => "speciesnet-crop",
    SpeciesFull => SpeciesnetFull => "speciesnet-full",
}

impl ModelId {
    /// Conventional filename for this model's native artifact.
    pub fn artifact_filename(self) -> String {
        crate::models::weights::artifact_filename(self.as_str())
    }

    /// Default square input side in pixels, before artifact overrides.
    pub const fn default_input_size(self) -> usize {
        match self {
            Self::EfficientNet(config) => config.input_size(),
            Self::DinoEmbeddings(_) => 224,
            Self::DinoPoints(_) => 512,
            Self::YoloxNano | Self::YoloxTiny => 416,
            _ => match self.task() {
                ModelTask::Classification => CLASSIFY_INPUT_SIZE,
                ModelTask::Semantic => SEMANTIC_INPUT_SIZE,
                ModelTask::Depth => DEPTH_INPUT_SIZE,
                _ => INPUT_SIZE,
            },
        }
    }
}

impl fmt::Display for ModelId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

impl FromStr for ModelId {
    type Err = String;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        Self::parse_name(value).ok_or_else(|| format!(
                "unknown model '{value}'; available models: yolox-nano/tiny/s/m/l/x, \
                 yolov3-tinyu, yolov10n/s/m/b/l/x, yolo11n/s/m/l/x, yolo11n/s/m/l/x-seg, \
                 yolo11n/s/m/l/x-cls, yolov8n/s/m/l/x, yolov8n/s/m/l/x-seg, yolov8n/s/m/l/x-cls, \
                 yolo12n/s/m/l/x, yolo26n/s/m/l/x, yolo26n/s/m/l/x-seg, yolo26n/s/m/l/x-sem, \
                 yolo26n/s/m/l/x-depth, yolo26n/s/m/l/x-cls, yolo26n/s/m/l/x-point, \
                 dinov3-<backbone> and its -point variant, efficientnetv2-s/m/l, speciesnet-crop/full"
        ))
    }
}

#[cfg(all(test, feature = "training"))]
#[test]
fn point_variants_keep_their_backbone_and_scale() {
    for id in ModelId::ALL {
        let expected = format!("{id}-point").parse::<ModelId>().ok();
        assert_eq!(id.point_variant(), expected, "{id}");
        if let Some(point) = expected {
            assert_eq!(point.family(), id.family());
            assert_eq!(point.task(), ModelTask::PointDetection);
        }
    }
}

#[cfg(all(test, feature = "pretrained"))]
#[test]
fn constructors_match_the_checkpoint_catalog() {
    macro_rules! check {
        (Yolox, Detection, $build:expr) => {
            stringify!($build)
                .rsplit("::")
                .next()
                .unwrap()
                .trim()
                .replace('_', "-")
        };
        (Yolov3Tiny, Detection, $config:expr) => {
            String::from("yolov3-tinyu")
        };
        (Dinov3, Embeddings, $scale:expr) => {
            $scale.model_name(false).to_owned()
        };
        (Dinov3, PointDetection, $config:expr) => {
            $config.0.model_name(true).to_owned()
        };
        (Efficientnetv2, Classification, $config:expr) => {
            ModelId::EfficientNet($config).as_str().to_owned()
        };
        ($family:ident, $task:ident, $config:expr) => {
            $config.fixture_name().to_owned()
        };
    }

    for id in ModelId::ALL {
        let checkpoint = dispatch_model!(id, check);
        assert_eq!(id.as_str(), checkpoint, "{id}");
    }
}
