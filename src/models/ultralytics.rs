//! Shared YOLO wrappers. Family modules supply the checkpoint's body, head and widths.

#[cfg(feature = "pretrained")]
pub(crate) mod keys;
#[cfg(all(test, feature = "pretrained"))]
pub(crate) mod parity;
#[cfg(feature = "pretrained")]
pub(super) mod weights;

// Concrete structs preserve Burn record names. Each row gives the model, constructor,
// body and input widths in head order. A fourth width sets the prototype channels.
macro_rules! yolo_models {
    ($task:ident: $head:ident($head_config:ident) -> $output:ty, $classes:expr;
     $( $model:ident($config:ident) =>
        $body:ident($body_config:path) [$($width:literal),+]; )+) => { $(
        #[doc = concat!(stringify!($model), " graph with a shared body and task head.")]
        #[derive(Module, Debug)]
        pub struct $model {
            body: $body,
            head: $head,
        }

        fold_children!($model => [body, head]);
        yolo_weights!($model, $config);
        task_forward!($task, $model);

        impl $model {
            pub fn forward(&self, input: Tensor<4>) -> $output {
                self.head.forward(self.body.forward(input))
            }
        }

        #[doc = concat!("Builds a [", stringify!($model), "] graph.")]
        #[derive(Debug, Default)]
        pub struct $config;

        impl $config {
            /// Use the checkpoint's default class count.
            pub fn init(&self, device: &Device) -> $model {
                self.init_with_classes($classes, device)
            }

            /// Build an output head for a custom class table.
            pub fn init_with_classes(&self, num_classes: usize, device: &Device) -> $model {
                $model {
                    body: $body_config.init(device),
                    head: $head_config::new($($width),+)
                        .with_num_classes(num_classes)
                        .init(device),
                }
            }
        }
    )+ };
}

macro_rules! task_forward {
    (detect, $model:ident) => {
        impl $model {
            pub fn forward_train(&self, input: Tensor<4>) -> RawPredictions {
                self.head.forward_raw(self.body.forward(input))
            }
        }

        impl $crate::runtime::Detector for $model {
            fn detect(&self, input: Tensor<4>) -> (Tensor<3>, Tensor<3>) {
                let out = self.forward(input);
                (out.boxes, out.scores)
            }

            fn detect_selected(&self, input: Tensor<4>, threshold: f32, keep: usize) -> (Tensor<3>, Tensor<3>) {
                let out = self.head.forward_selected(self.body.forward(input), Some((threshold, keep)));
                (out.boxes, out.scores)
            }
        }
    };
    (dual_detect, $model:ident) => {
        task_forward!(detect, $model);

        #[cfg(feature = "training")]
        impl $model {
            pub fn forward_train_dual(&self, input: Tensor<4>) -> super::head::DualRawPredictions {
                self.head.forward_dual(self.body.forward(input))
            }
        }
    };
    (segment, $model:ident) => {
        task_forward!(@masks $model, SegmentTrainOutput);
    };
    (dual_segment, $model:ident) => {
        task_forward!(@masks $model, #[cfg(feature = "training")] DualSegmentTrainOutput);
    };
    (@masks $model:ident, $(#[$attr:meta])* $training:ty) => {
        impl $model {
            $(#[$attr])*
            pub fn forward_train(&self, input: Tensor<4>) -> $training {
                self.head.forward_train(self.body.forward(input))
            }
        }

        impl $crate::runtime::Detector for $model {
            fn detect(&self, input: Tensor<4>) -> (Tensor<3>, Tensor<3>) {
                // A boxes-only request skips the prototype and coefficient towers.
                let out = self.head.detect.forward(self.body.forward(input));
                (out.boxes, out.scores)
            }
        }

        impl $crate::runtime::Segmenter for $model {
            fn segment(&self, input: Tensor<4>) -> $crate::runtime::MaskPredictions {
                self.forward(input).into()
            }
        }
    };
    (classify, $model:ident) => {
        impl $model {
            pub fn forward_train(&self, input: Tensor<4>) -> Tensor<2> {
                self.head.forward_train(self.body.forward(input))
            }
        }

        impl $crate::runtime::Classifier for $model {
            fn classify(&self, input: Tensor<4>) -> ClassificationOutput {
                self.forward(input)
            }
        }
    };
}

macro_rules! yolo_weights {
    ($model:ident, $config:ident) => {
        #[cfg(feature = "pretrained")]
        impl $model {
            /// Import a tensor-only PyTorch state.
            pub fn load_pytorch_weights(
                &mut self,
                path: impl Into<std::path::PathBuf>,
            ) -> Result<(), burn_store::PytorchStoreError> {
                $crate::models::ultralytics::weights::import(self, path.into(), $config.model_id())
                    .map(|_| ())
            }

            /// Load a native half-precision Burnpack.
            pub fn load_burnpack_weights(
                &mut self,
                path: impl Into<std::path::PathBuf>,
            ) -> Result<(), burn_pack::Error> {
                $crate::models::ultralytics::weights::load(self, path.into())
            }

            /// Save a native Burnpack without overwriting an existing file.
            pub fn save_burnpack_weights(
                &self,
                path: impl Into<std::path::PathBuf>,
            ) -> Result<(), burn_pack::Error> {
                $crate::models::ultralytics::weights::save(self, path.into(), $config.model_id())
            }
        }
    };
}
