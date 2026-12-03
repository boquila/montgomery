//! Native model implementations owned and versioned by Montgomery.

/// Define one concrete Ultralytics classification scale without repeating the shared wrapper,
/// checkpoint I/O, and head construction. Body configs remain explicit because they encode the
/// checkpoint graph; this macro only captures the behavior that is identical for every scale.
macro_rules! classify_model {
    (
        $model:ident,
        $config:ident,
        $body:ident,
        $body_config:ident,
        $head_channels:expr,
        $id:literal,
        $doc:literal,
        $checkpoint_doc:literal
    ) => {
        #[doc = $doc]
        #[derive(Module, Debug)]
        pub struct $model {
            body: $body,
            head: ClassifyHead,
        }

        fold_children!($model => [body, head]);

        impl $model {
            pub fn forward(&self, input: Tensor<4>) -> ClassificationOutput {
                self.head.forward(self.body.forward(input))
            }

            pub fn forward_train(&self, input: Tensor<4>) -> Tensor<2> {
                self.head.forward_train(self.body.forward(input))
            }

            #[doc = $checkpoint_doc]
            #[cfg(feature = "pretrained")]
            pub fn load_pytorch_weights(
                &mut self,
                path: impl Into<std::path::PathBuf>,
            ) -> Result<(), burn_store::PytorchStoreError> {
                let mut store = pytorch_store(path);
                self.load_from(&mut store).map(|_| ())
            }

            /// Load Montgomery's versioned, half-precision native Burnpack artifact.
            #[cfg(feature = "pretrained")]
            pub fn load_burnpack_weights(
                &mut self,
                path: impl Into<std::path::PathBuf>,
            ) -> Result<(), burn_pack::Error> {
                let mut store = burn_store::BurnpackStore::from_file(path.into())
                    .with_from_adapter(burn_store::HalfPrecisionAdapter::new());
                self.load_from(&mut store).map(|_| ())
            }

            /// Save a versioned native artifact. Existing files are deliberately not overwritten.
            #[cfg(feature = "pretrained")]
            pub fn save_burnpack_weights(
                &self,
                path: impl Into<std::path::PathBuf>,
            ) -> Result<(), burn_pack::Error> {
                let mut store = burn_store::BurnpackStore::from_file(path.into())
                    .metadata(
                        "montgomery.artifact-format",
                        super::weights::artifact_format($id),
                    )
                    .metadata("montgomery.model", $id)
                    .metadata("montgomery.classes", "imagenet-1000")
                    .metadata("montgomery.precision", "f16")
                    .metadata("montgomery.source", "ultralytics-v8.4")
                    .metadata("montgomery.license", "AGPL-3.0")
                    .with_to_adapter(burn_store::HalfPrecisionAdapter::new());
                self.save_into(&mut store)
            }
        }

        #[derive(Debug, Default)]
        pub struct $config;

        impl $config {
            pub fn init(&self, device: &Device) -> $model {
                self.init_with_classes(crate::models::yolo26::classification::NUM_CLASSES, device)
            }

            pub fn init_with_classes(&self, num_classes: usize, device: &Device) -> $model {
                $model {
                    body: $body_config.init(device),
                    head: ClassifyHeadConfig::new($head_channels)
                        .with_num_classes(num_classes)
                        .init(device),
                }
            }
        }
    };
}

// A segmentation checkpoint also serves plain detection without executing its mask towers.
macro_rules! segment_box_branch {
    ($($model:ty),+ $(,)?) => {$(
        impl $model {
            pub(crate) fn forward_boxes(&self, input: Tensor<4>) -> (Tensor<3>, Tensor<3>) {
                let out = self.head.detect.forward(self.body.forward(input));
                (out.boxes, out.scores)
            }
        }
    )+};
}

// Prepare only layers executed by prediction. Training-only heads keep their original parameters.
macro_rules! fold_children {
    ($($model:ty),+ => $fields:tt) => { $(fold_children!(@impl $model, $fields);)+ };
    (@impl $model:ty, [$($child:ident),+]) => {
        #[cfg(feature = "pretrained")]
        impl $crate::models::PrepareForInference for $model {
            fn prepare_for_inference(&mut self, policy: $crate::models::KernelPolicy) {
                $($crate::models::PrepareForInference::prepare_for_inference(&mut self.$child, policy);)+
            }
        }
    };
}

mod conv;
mod decode;
#[cfg(feature = "pretrained")]
pub(crate) use conv::inference::{KernelPolicy, PrepareForInference};
pub mod yolo11;
pub mod yolo12;
pub mod yolo26;
pub mod yolov10;
pub mod yolov3_tiny;
pub mod yolov8;
pub mod yolox;
