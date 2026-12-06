// Keep the CLI identifier, public model name and tensor dimensions in one catalog.
macro_rules! backbones {
    ($(($variant:ident, $name:literal, $width:literal, $depth:literal)),+ $(,)?) => {
        /// Backbones in Meta's released DINOv3 catalog.
        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        pub enum DinoScale { $($variant),+ }

        impl DinoScale {
            pub const ALL: [Self; 10] = [$(Self::$variant),+];
            pub const fn name(self) -> &'static str { match self { $(Self::$variant => $name),+ } }
            pub const fn model_name(self, point: bool) -> &'static str {
                match self { $(Self::$variant => if point {
                    concat!("dinov3-", $name, "-point")
                } else { concat!("dinov3-", $name) }),+ }
            }
            pub(crate) const fn width(self) -> usize { match self { $(Self::$variant => $width),+ } }
            /// Number of transformer blocks or hierarchical ConvNeXt stages.
            pub const fn depth(self) -> usize { match self { $(Self::$variant => $depth),+ } }
        }
    };
}

backbones!(
    (Small, "vits16", 384, 12),
    (SmallPlus, "vits16plus", 384, 12),
    (Base, "vitb16", 768, 12),
    (Large, "vitl16", 1024, 24),
    (HugePlus, "vith16plus", 1280, 32),
    (SevenB, "vit7b16", 4096, 40),
    (ConvNextTiny, "convnext-tiny", 768, 4),
    (ConvNextSmall, "convnext-small", 768, 4),
    (ConvNextBase, "convnext-base", 1024, 4),
    (ConvNextLarge, "convnext-large", 1536, 4),
);

impl DinoScale {
    pub(crate) const fn is_convnext(self) -> bool {
        matches!(
            self,
            Self::ConvNextTiny | Self::ConvNextSmall | Self::ConvNextBase | Self::ConvNextLarge
        )
    }
    pub const fn patch_stride(self) -> usize {
        if self.is_convnext() { 32 } else { 16 }
    }
    pub(crate) fn head_dim(self) -> usize {
        if self == Self::SevenB { 128 } else { 64 }
    }
    pub(crate) fn gated(self) -> bool {
        matches!(self, Self::SmallPlus | Self::HugePlus | Self::SevenB)
    }
    pub(crate) fn hidden(self) -> usize {
        if self == Self::SevenB {
            2 * self.width()
        } else {
            4 * self.width()
        }
    }
    pub(super) fn decoder_channels(self) -> usize {
        if self.width() <= 384 || self == Self::ConvNextTiny {
            96
        } else {
            256
        }
    }
    pub(super) fn tap_channels(self) -> [usize; 4] {
        let w = self.width();
        if self.is_convnext() {
            [w / 8, w / 4, w / 2, w]
        } else {
            [w; 4]
        }
    }
}

macro_rules! task_serde {
    ($module:ident,$point:literal) => {
        pub(crate) mod $module {
            use super::DinoScale;
            use serde::{Deserialize, Deserializer, Serializer};
            pub fn serialize<S: Serializer>(
                scale: &DinoScale,
                serializer: S,
            ) -> Result<S::Ok, S::Error> {
                serializer.serialize_str(scale.model_name($point))
            }
            pub fn deserialize<'de, D: Deserializer<'de>>(
                deserializer: D,
            ) -> Result<DinoScale, D::Error> {
                let value = String::deserialize(deserializer)?;
                DinoScale::ALL
                    .into_iter()
                    .find(|s| s.model_name($point) == value)
                    .ok_or_else(|| serde::de::Error::custom("unknown DINOv3 model identifier"))
            }
        }
    };
}
task_serde!(embedding_id, false);
task_serde!(point_id, true);
