use crate::{
    ModelId,
    models::{
        yolo11::{
            Yolo11ClsL, Yolo11ClsM, Yolo11ClsN, Yolo11ClsS, Yolo11ClsX, Yolo11L, Yolo11M, Yolo11N,
            Yolo11S, Yolo11SegL, Yolo11SegM, Yolo11SegN, Yolo11SegS, Yolo11SegX, Yolo11X,
        },
        yolo12::{Yolo12L, Yolo12M, Yolo12N, Yolo12S, Yolo12X},
        yolo26::{
            Yolo26ClsL, Yolo26ClsM, Yolo26ClsN, Yolo26ClsS, Yolo26ClsX, Yolo26L, Yolo26M, Yolo26N,
            Yolo26S, Yolo26SegL, Yolo26SegM, Yolo26SegN, Yolo26SegS, Yolo26SegX, Yolo26X,
        },
        yolov3_tiny::Yolov3Tiny,
        yolov8::{
            Yolov8ClsL, Yolov8ClsM, Yolov8ClsN, Yolov8ClsS, Yolov8ClsX, Yolov8L, Yolov8M, Yolov8N,
            Yolov8S, Yolov8SegL, Yolov8SegM, Yolov8SegN, Yolov8SegS, Yolov8SegX, Yolov8X,
        },
        yolov10::{Yolov10B, Yolov10L, Yolov10M, Yolov10N, Yolov10S, Yolov10X},
        yolox::Yolox,
    },
    training::{
        assign::GroundTruth,
        data::batch::{ClassificationBatch, DetectionBatch, SegmentationBatch},
        engine::{LossContext, TrainableTask},
        geometry::FeatureLevelLayout,
        loss::{classification, segmentation, ultralytics_detect, yolox},
    },
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum LossFamily {
    YoloxSimOta,
    TalDfl,
    TalDflSegment,
    Yolov10DualDfl,
    Yolo26DualDirect,
    Yolo26DualSegment,
    Semantic,
    Depth,
    Classification,
    PointHeatmap,
    Embeddings,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrainingRecipe {
    pub loss: LossFamily,
    pub levels: usize,
    pub reg_max: usize,
    pub end_to_end: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PixelRange {
    /// RGB channels scaled to `[0, 1]`.
    Unit,
    /// YOLOX RGB channels in the original byte range.
    Raw255,
}

impl TrainingRecipe {
    pub fn pixel_range(self) -> PixelRange {
        match self.loss {
            LossFamily::YoloxSimOta => PixelRange::Raw255,
            _ => PixelRange::Unit,
        }
    }

    pub fn uses_semantic_targets(self) -> bool {
        self.loss == LossFamily::Yolo26DualSegment
    }
}

pub(super) trait ClassificationForward {
    fn classification_logits(&self, images: burn::tensor::Tensor<4>) -> burn::tensor::Tensor<2>;
}

macro_rules! classification_task {
    ($($model:ty),+ $(,)?) => {$ (
        impl ClassificationForward for $model {
            fn classification_logits(&self, images: burn::tensor::Tensor<4>) -> burn::tensor::Tensor<2> {
                self.forward_train(images)
            }
        }

        impl TrainableTask for $model {
            type Batch = ClassificationBatch;
            fn forward_loss(
                &self,
                batch: &Self::Batch,
                _context: LossContext,
            ) -> Result<crate::training::loss::common::LossOutput, String> {
                classification::tensor_loss(
                    self.classification_logits(batch.images.clone()),
                    batch.classes.clone(),
                )
                .map_err(str::to_string)
            }
        }
    )+ };
}

// One table for exhaustive task matches and concrete classifier construction.
// EfficientNetV2 carries its config directly in the model ID.
macro_rules! classifiers {
    ($($id:ident => $model:ident, $config:ident;)+) => {
        macro_rules! classifier_ids {
            () => { ModelId::EfficientNet(_) $(| ModelId::$id)+ };
        }
        macro_rules! dispatch_classifier {
            ($architecture:expr, $run:ident) => {
                match $architecture {
                    ModelId::EfficientNet(config) => $run!(config),
                    $(ModelId::$id => $run!($config),)+
                    _ => return Err("model is not a supported classifier".into()),
                }
            };
        }
        classification_task!(crate::models::efficientnetv2::EfficientNet, $($model),+);
    };
}

classifiers! {
    Yolo11NCls => Yolo11ClsN, Yolo11ClsNConfig;
    Yolo11SCls => Yolo11ClsS, Yolo11ClsSConfig;
    Yolo11MCls => Yolo11ClsM, Yolo11ClsMConfig;
    Yolo11LCls => Yolo11ClsL, Yolo11ClsLConfig;
    Yolo11XCls => Yolo11ClsX, Yolo11ClsXConfig;
    Yolo26NCls => Yolo26ClsN, Yolo26ClsNConfig;
    Yolo26SCls => Yolo26ClsS, Yolo26ClsSConfig;
    Yolo26MCls => Yolo26ClsM, Yolo26ClsMConfig;
    Yolo26LCls => Yolo26ClsL, Yolo26ClsLConfig;
    Yolo26XCls => Yolo26ClsX, Yolo26ClsXConfig;
    Yolov8NCls => Yolov8ClsN, Yolov8ClsNConfig;
    Yolov8SCls => Yolov8ClsS, Yolov8ClsSConfig;
    Yolov8MCls => Yolov8ClsM, Yolov8ClsMConfig;
    Yolov8LCls => Yolov8ClsL, Yolov8ClsLConfig;
    Yolov8XCls => Yolov8ClsX, Yolov8ClsXConfig;
}
pub(super) use {classifier_ids, dispatch_classifier};

/// Resolve architecture semantics once before entering a monomorphized family-specific loop.
pub const fn recipe_for(model: ModelId) -> TrainingRecipe {
    use ModelId::*;
    match model {
        YoloxNano | YoloxTiny | YoloxS | YoloxM | YoloxL | YoloxX => TrainingRecipe {
            loss: LossFamily::YoloxSimOta,
            levels: 3,
            reg_max: 1,
            end_to_end: false,
        },
        DinoEmbeddings(_) => TrainingRecipe {
            loss: LossFamily::Embeddings,
            levels: 1,
            reg_max: 0,
            end_to_end: false,
        },
        DinoPoints(_) | Yolo26NPoint | Yolo26SPoint | Yolo26MPoint | Yolo26LPoint
        | Yolo26XPoint => TrainingRecipe {
            loss: LossFamily::PointHeatmap,
            levels: 1,
            reg_max: 0,
            end_to_end: false,
        },
        Yolov3TinyU => TrainingRecipe {
            loss: LossFamily::TalDfl,
            levels: 2,
            reg_max: 16,
            end_to_end: false,
        },
        Yolov10N | Yolov10S | Yolov10M | Yolov10B | Yolov10L | Yolov10X => TrainingRecipe {
            loss: LossFamily::Yolov10DualDfl,
            levels: 3,
            reg_max: 16,
            end_to_end: true,
        },
        Yolo11N | Yolo11S | Yolo11M | Yolo11L | Yolo11X | Yolov8N | Yolov8S | Yolov8M | Yolov8L
        | Yolov8X | Yolo12N | Yolo12S | Yolo12M | Yolo12L | Yolo12X => TrainingRecipe {
            loss: LossFamily::TalDfl,
            levels: 3,
            reg_max: 16,
            end_to_end: false,
        },
        Yolo11NSeg | Yolo11SSeg | Yolo11MSeg | Yolo11LSeg | Yolo11XSeg | Yolov8NSeg
        | Yolov8SSeg | Yolov8MSeg | Yolov8LSeg | Yolov8XSeg => TrainingRecipe {
            loss: LossFamily::TalDflSegment,
            levels: 3,
            reg_max: 16,
            end_to_end: false,
        },
        Yolo26N | Yolo26S | Yolo26M | Yolo26L | Yolo26X => TrainingRecipe {
            loss: LossFamily::Yolo26DualDirect,
            levels: 3,
            reg_max: 1,
            end_to_end: true,
        },
        Yolo26NSeg | Yolo26SSeg | Yolo26MSeg | Yolo26LSeg | Yolo26XSeg => TrainingRecipe {
            loss: LossFamily::Yolo26DualSegment,
            levels: 3,
            reg_max: 1,
            end_to_end: true,
        },
        // Semantic models are inference-only: the native trainer rejects them before any
        // loss is built, so this recipe is unreachable. It carries the family's real
        // geometry (three backbone levels feeding a stride-8 head) for introspection.
        Yolo26NSem | Yolo26SSem | Yolo26MSem | Yolo26LSem | Yolo26XSem => TrainingRecipe {
            loss: LossFamily::Semantic,
            levels: 3,
            reg_max: 0,
            end_to_end: false,
        },
        // Depth models are inference-only for the same reason (three backbone levels
        // feeding a stride-4 head).
        Yolo26NDepth | Yolo26SDepth | Yolo26MDepth | Yolo26LDepth | Yolo26XDepth => {
            TrainingRecipe {
                loss: LossFamily::Depth,
                levels: 3,
                reg_max: 0,
                end_to_end: false,
            }
        }
        classifier_ids!() => TrainingRecipe {
            loss: LossFamily::Classification,
            levels: 0,
            reg_max: 0,
            end_to_end: false,
        },
    }
}

fn detection_targets(batch: &DetectionBatch) -> Result<&[Vec<GroundTruth>], String> {
    let images = batch.images.dims()[0];
    if batch.targets.len() != images {
        return Err("host target batch size differs from image batch".into());
    }
    Ok(&batch.targets)
}

impl<M: burn::module::Module + crate::models::point::PointForward> TrainableTask for M {
    type Batch = crate::training::data::point::PointBatch;
    fn frozen_parameters(&self) -> Vec<burn::module::ParamId> {
        self.frozen_encoder_ids()
    }

    fn forward_loss(
        &self,
        batch: &Self::Batch,
        _: LossContext,
    ) -> Result<crate::training::loss::common::LossOutput, String> {
        crate::training::loss::point::point_loss(
            self.forward_points(batch.images.clone()),
            &batch.points,
        )
    }
}

impl TrainableTask for Yolox {
    type Batch = DetectionBatch;

    fn forward_loss(
        &self,
        batch: &Self::Batch,
        context: LossContext,
    ) -> Result<crate::training::loss::common::LossOutput, String> {
        yolox::tensor_loss_cached(
            self.forward_train(batch.images.clone()),
            detection_targets(batch)?,
            context.anchors,
            context.yolox_l1,
        )
        .map_err(str::to_string)
    }
}

impl TrainableTask for Yolov3Tiny {
    type Batch = DetectionBatch;

    fn forward_loss(
        &self,
        batch: &Self::Batch,
        context: LossContext,
    ) -> Result<crate::training::loss::common::LossOutput, String> {
        let [_, _, height, width] = batch.images.dims();
        let output = self.forward_train(batch.images.clone());
        ultralytics_detect::loss_cached::<false>(
            context.anchors,
            output.boxes,
            output.scores,
            &FeatureLevelLayout::from_image([height, width], [16, 32]),
            detection_targets(batch)?,
            ultralytics_detect::DetectionLossConfig::dfl([height, width], 10),
        )
        .map(|(loss, _)| loss)
        .map_err(str::to_string)
    }
}

macro_rules! yolo11_detect_task {
    ($($model:ty),+ $(,)?) => {$ (
        impl TrainableTask for $model {
            type Batch = DetectionBatch;
            fn forward_loss(
                &self,
                batch: &Self::Batch,
                context: LossContext,
            ) -> Result<crate::training::loss::common::LossOutput, String> {
                let [_, _, height, width] = batch.images.dims();
                let output = self.forward_train(batch.images.clone());
                ultralytics_detect::loss_cached::<false>(
                    context.anchors,
                    output.boxes,
                    output.scores,
                    &FeatureLevelLayout::from_image([height, width], [8, 16, 32]),
                    detection_targets(batch)?,
                    ultralytics_detect::DetectionLossConfig::dfl([height, width], 10),
                )
                .map(|(loss, _)| loss)
                .map_err(str::to_string)
            }
        }
    )+ };
}

yolo11_detect_task!(
    Yolo11N, Yolo11S, Yolo11M, Yolo11L, Yolo11X, Yolov8N, Yolov8S, Yolov8M, Yolov8L, Yolov8X,
    Yolo12N, Yolo12S, Yolo12M, Yolo12L, Yolo12X,
);

fn combine_dual(
    mut one_to_many: crate::training::loss::common::LossOutput,
    mut one_to_one: crate::training::loss::common::LossOutput,
    weights: [f32; 2],
) -> crate::training::loss::common::LossOutput {
    let has_deferred_total = one_to_many.has_deferred_total() || one_to_one.has_deferred_total();
    let mut components = std::collections::BTreeMap::new();
    for (name, value) in one_to_many.components {
        components.insert(format!("one_to_many_{name}"), value);
    }
    for (name, value) in one_to_one.components {
        components.insert(format!("one_to_one_{name}"), value);
    }
    let total_value = one_to_many.total_value * weights[0] + one_to_one.total_value * weights[1];
    let total = one_to_many.total * weights[0] as f64 + one_to_one.total * weights[1] as f64;
    let mut deferred = Vec::new();
    for mut value in one_to_many.deferred.drain(..) {
        if !value.total {
            value.component = value.component.map(|name| format!("one_to_many_{name}"));
            deferred.push(value);
        }
    }
    for mut value in one_to_one.deferred.drain(..) {
        if !value.total {
            value.component = value.component.map(|name| format!("one_to_one_{name}"));
            deferred.push(value);
        }
    }
    if has_deferred_total {
        deferred.push(crate::training::loss::common::DeferredScalar::total(
            total.clone(),
        ));
    }
    let finite =
        one_to_many.finite && one_to_one.finite && (has_deferred_total || total_value.is_finite());
    crate::training::loss::common::LossOutput {
        backward_multiplier: one_to_many.backward_multiplier,
        total,
        total_value,
        deferred,
        components,
        targets: one_to_many.targets.max(one_to_one.targets),
        foreground: one_to_many.foreground + one_to_one.foreground,
        finite,
    }
}

macro_rules! dual_detect_task {
    ($config:ident; $($model:ty),+ $(,)?) => {$ (
        impl TrainableTask for $model {
            type Batch = DetectionBatch;

            fn forward_loss(
                &self,
                batch: &Self::Batch,
                context: LossContext,
            ) -> Result<crate::training::loss::common::LossOutput, String> {
                let [_, _, height, width] = batch.images.dims();
                let output = self.forward_train_dual(batch.images.clone());
                let levels = FeatureLevelLayout::from_image([height, width], [8, 16, 32]);
                let targets = detection_targets(batch)?;
                let ((one_to_many, _), (one_to_one, _)) = ultralytics_detect::dual_loss_cached::<false>(
                    context.anchors,
                    (
                        output.one_to_many.boxes,
                        output.one_to_many.scores,
                        ultralytics_detect::DetectionLossConfig::$config([height, width], 10),
                    ),
                    (
                        output.one_to_one.boxes,
                        output.one_to_one.scores,
                        ultralytics_detect::DetectionLossConfig::$config([height, width], 7).one_to_one(),
                    ),
                    &levels,
                    &targets,
                ).map_err(str::to_string)?;
                Ok(combine_dual(
                    one_to_many,
                    one_to_one,
                    [context.one_to_many, context.one_to_one],
                ))
            }
        }
    )+ };
}

dual_detect_task!(dfl; Yolov10N, Yolov10S, Yolov10M, Yolov10B, Yolov10L, Yolov10X);
dual_detect_task!(direct; Yolo26N, Yolo26S, Yolo26M, Yolo26L, Yolo26X);

macro_rules! segment_batch_adapters {
    ($model:ty) => {
        impl TrainableTask for $model {
            type Batch = SegmentationBatch;
            fn forward_loss(
                &self,
                batch: &Self::Batch,
                context: LossContext,
            ) -> Result<crate::training::loss::common::LossOutput, String> {
                self.forward_segmentation_loss(batch, context)
            }
        }
        impl crate::training::engine::BatchLoss<$model>
            for crate::training::data::batch::PackedSegmentationBatch
        {
            fn loss(
                &self,
                model: &$model,
                context: LossContext,
            ) -> Result<crate::training::loss::common::LossOutput, String> {
                model.forward_segmentation_loss(self, context)
            }
        }
    };
}

macro_rules! yolo11_segment_task {
    ($($model:ty),+ $(,)?) => {$ (
        segment_batch_adapters!($model);
        impl $model {
            fn forward_segmentation_loss<Mask: segmentation::InstanceMaskTargets>(
                &self,
                batch: &SegmentationBatch<Mask>,
                context: LossContext,
            ) -> Result<crate::training::loss::common::LossOutput, String> {
                let [_, _, height, width] = batch.detection.images.dims();
                let output = self.forward_train(batch.detection.images.clone());
                let (mut detection, matches) = ultralytics_detect::loss_cached::<true>(
                    context.anchors,
                    output.detection.boxes,
                    output.detection.scores,
                    &FeatureLevelLayout::from_image([height, width], [8, 16, 32]),
                    detection_targets(&batch.detection)?,
                    ultralytics_detect::DetectionLossConfig::dfl([height, width], 10),
                ).map_err(str::to_string)?;
                let mask = batch.masks.loss(
                    output.coefficients,
                    output.prototypes,
                    &matches,
                ).map_err(str::to_string)?;
                detection.total =
                    detection.total + mask.clone() * segmentation::SEGMENTATION_GAIN;
                detection.defer_component("mask_loss", mask);
                detection.replace_deferred_total();
                Ok(detection)
            }
        }
    )+ };
}

yolo11_segment_task!(
    Yolo11SegN, Yolo11SegS, Yolo11SegM, Yolo11SegL, Yolo11SegX, Yolov8SegN, Yolov8SegS, Yolov8SegM,
    Yolov8SegL, Yolov8SegX,
);

macro_rules! yolo26_segment_task {
    ($($model:ty),+ $(,)?) => {$ (
        segment_batch_adapters!($model);
        impl $model {
            fn forward_segmentation_loss<Mask: segmentation::InstanceMaskTargets>(
                &self,
                batch: &SegmentationBatch<Mask>,
                context: LossContext,
            ) -> Result<crate::training::loss::common::LossOutput, String> {
                let [_, _, height, width] = batch.detection.images.dims();
                let output = self.forward_train(batch.detection.images.clone());
                let levels = FeatureLevelLayout::from_image([height, width], [8, 16, 32]);
                let targets = detection_targets(&batch.detection)?;
                let ((mut many, many_matches), (mut one, one_matches)) =
                    ultralytics_detect::dual_loss_cached::<true>(
                        context.anchors,
                    (
                        output.detection.one_to_many.boxes,
                        output.detection.one_to_many.scores,
                        ultralytics_detect::DetectionLossConfig::direct([height, width], 10),
                    ),
                    (
                        output.detection.one_to_one.boxes,
                        output.detection.one_to_one.scores,
                        ultralytics_detect::DetectionLossConfig::direct([height, width], 7).one_to_one(),
                    ),
                    &levels,
                    &targets,
                ).map_err(str::to_string)?;
                let many_mask = batch.masks.loss(
                    output.one_to_many_coefficients,
                    output.one_to_many_prototypes,
                    &many_matches,
                ).map_err(str::to_string)?;
                let one_mask = batch.masks.loss(
                    output.one_to_one_coefficients,
                    output.one_to_one_prototypes,
                    &one_matches,
                ).map_err(str::to_string)?;
                let (many_semantic, one_semantic) = segmentation::dual_semantic_bce_dice_loss(
                    output.one_to_many_semantic,
                    batch.semantic_labels.clone().ok_or("YOLO26 segmentation requires semantic labels")?,
                    [!many_matches.is_empty(), !one_matches.is_empty()],
                ).map_err(str::to_string)?;
                many.total = many.total
                    + (many_mask.clone() + many_semantic.clone())
                        * segmentation::SEGMENTATION_GAIN;
                many.defer_component("mask_loss", many_mask);
                many.defer_component("semantic_loss", many_semantic);
                many.replace_deferred_total();
                one.total = one.total
                    + (one_mask.clone() + one_semantic.clone())
                        * segmentation::SEGMENTATION_GAIN;
                one.defer_component("mask_loss", one_mask);
                one.defer_component("semantic_loss", one_semantic);
                one.replace_deferred_total();
                Ok(combine_dual(
                    many,
                    one,
                    [context.one_to_many, context.one_to_one],
                ))
            }
        }
    )+ };
}

yolo26_segment_task!(Yolo26SegN, Yolo26SegS, Yolo26SegM, Yolo26SegL, Yolo26SegX,);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_level_and_dfl_free_invariants_are_explicit() {
        assert_eq!(recipe_for(ModelId::Yolov3TinyU).levels, 2);
        assert_eq!(recipe_for(ModelId::Yolo26N).reg_max, 1);
        assert!(recipe_for(ModelId::Yolov10N).end_to_end);
        assert_eq!(recipe_for(ModelId::Yolo11NCls).levels, 0);
        assert_eq!(
            recipe_for(ModelId::YoloxNano).pixel_range(),
            PixelRange::Raw255
        );
        assert_eq!(recipe_for(ModelId::Yolov8N).pixel_range(), PixelRange::Unit);
        assert!(recipe_for(ModelId::Yolo26NSeg).uses_semantic_targets());
        assert!(!recipe_for(ModelId::Yolo11NSeg).uses_semantic_targets());
    }

    #[test]
    fn detached_targets_use_the_host_batch() {
        use crate::training::geometry::BoxXyxy;
        use burn::tensor::Tensor;

        let device = burn::tensor::Device::flex();
        let batch = DetectionBatch {
            images: Tensor::zeros([1, 3, 8, 8], &device),
            targets: vec![vec![GroundTruth {
                class_id: 7,
                bbox: BoxXyxy::new([1.0, 1.0, 7.0, 7.0]).unwrap(),
            }]],
            metadata: Vec::new(),
        };

        let targets = detection_targets(&batch).unwrap();
        assert_eq!(targets.len(), 1);
        assert_eq!(targets[0].len(), 1);
        assert_eq!(targets[0][0].class_id, 7);
    }

    #[test]
    fn yolo26_one_to_one_features_are_detached_from_body() {
        use burn::{
            module::{Module, ModuleVisitor, Param, ParamId},
            optim::GradientsParams,
            tensor::Tensor,
        };

        struct Paths {
            body: Vec<ParamId>,
            stack: Vec<String>,
        }
        impl ModuleVisitor for Paths {
            fn enter_module(&mut self, name: &str, _container_type: &str) {
                self.stack.push(name.to_owned());
            }
            fn exit_module(&mut self, _name: &str, _container_type: &str) {
                self.stack.pop();
            }
            fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
                if self.stack.iter().any(|part| part == "body") {
                    self.body.push(param.id);
                }
            }
        }

        std::thread::Builder::new()
            .stack_size(64 * 1024 * 1024)
            .spawn(|| {
                let device = burn::tensor::Device::flex().autodiff();
                let model = crate::models::yolo26::Yolo26NConfig.init(&device);
                let mut paths = Paths {
                    body: Vec::new(),
                    stack: Vec::new(),
                };
                model.visit(&mut paths);
                assert!(!paths.body.is_empty());

                let input = Tensor::ones([1, 3, 32, 32], &device);
                let output = model.forward_train_dual(input.clone());
                let mut gradients =
                    (output.one_to_one.boxes.mean() + output.one_to_one.scores.mean()).backward();
                let detached = GradientsParams::from_params(&mut gradients, &model, &paths.body);
                assert!(
                    detached.is_empty(),
                    "one-to-one loss reached body parameters"
                );

                let output = model.forward_train_dual(input);
                let mut gradients =
                    (output.one_to_many.boxes.mean() + output.one_to_many.scores.mean()).backward();
                let connected = GradientsParams::from_params(&mut gradients, &model, &paths.body);
                assert!(!connected.is_empty(), "one-to-many loss did not reach body");
            })
            .unwrap()
            .join()
            .unwrap();
    }
}
