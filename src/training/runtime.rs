use std::{
    collections::{HashMap, VecDeque},
    error::Error,
    path::PathBuf,
    sync::Arc,
    time::Instant,
};

use burn::{
    module::Module,
    optim::{SgdConfig, momentum::MomentumConfig},
    tensor::{Device, Element, Tensor, TensorData},
};
use burn_store::{ApplyError, ModuleSnapshot, PathFilter};
use serde::{Deserialize, Serialize};

use crate::{
    ModelId,
    data::augmentation::{
        AugSample, AugmentationError, AugmentationPipeline, ByteImage, ClassificationPipeline,
        ColorOrder, FormattedDetectionSample, SeedKey,
    },
    models::{
        yolo11::{
            Yolo11ClsLConfig, Yolo11ClsMConfig, Yolo11ClsNConfig, Yolo11ClsSConfig,
            Yolo11ClsXConfig,
        },
        yolo12::{Yolo12LConfig, Yolo12MConfig, Yolo12NConfig, Yolo12SConfig, Yolo12XConfig},
        yolo26::{
            Yolo26ClsLConfig, Yolo26ClsMConfig, Yolo26ClsNConfig, Yolo26ClsSConfig,
            Yolo26ClsXConfig, Yolo26LConfig, Yolo26LPointConfig, Yolo26MConfig, Yolo26MPointConfig,
            Yolo26NConfig, Yolo26NPointConfig, Yolo26SConfig, Yolo26SPointConfig, Yolo26XConfig,
            Yolo26XPointConfig,
        },
        yolov3_tiny::Yolov3TinyConfig,
        yolov8::{
            Yolov8ClsLConfig, Yolov8ClsMConfig, Yolov8ClsNConfig, Yolov8ClsSConfig,
            Yolov8ClsXConfig, Yolov8LConfig, Yolov8MConfig, Yolov8NConfig, Yolov8SConfig,
            Yolov8SegLConfig, Yolov8SegMConfig, Yolov8SegNConfig, Yolov8SegSConfig,
            Yolov8SegXConfig, Yolov8XConfig,
        },
        yolov10::{
            Yolov10BConfig, Yolov10LConfig, Yolov10MConfig, Yolov10NConfig, Yolov10SConfig,
            Yolov10XConfig,
        },
        yolox::Yolox,
    },
    training::{
        ModelSpec, Trainer,
        checkpoint::{
            CheckpointManifest, PendingCheckpoint, decode_record, encode_record,
            spawn_epoch_publication,
        },
        config::{OptimizerKind, ScheduleKind, TrainingConfig},
        data::{
            DatasetFormat, DatasetManifest,
            batch::{
                ClassificationBatch, DetectionBatch, FormattedDetectionBatch,
                FormattedSegmentationBatch, PackedSegmentationBatch,
            },
            point::PointBatch,
            prefetch::{PrepareBatch, with_prefetch},
            sample::ImageMeta,
        },
        engine::{BatchLoss, EpochBatchSource, TrainableTask},
        report::ResultsRow,
    },
};

impl<T> EpochBatchSource<T> for VecDeque<T> {
    fn batch_count(&self) -> usize {
        self.len()
    }

    fn next_batch(&mut self) -> Result<Option<T>, String> {
        Ok(self.pop_front())
    }
}

impl<T, S> EpochBatchSource<T> for Box<S>
where
    S: EpochBatchSource<T> + ?Sized,
{
    fn batch_count(&self) -> usize {
        (**self).batch_count()
    }

    fn next_batch(&mut self) -> Result<Option<T>, String> {
        (**self).next_batch()
    }
}

fn prefetch_sample_capacity(batch_size: usize, prefetch: usize) -> usize {
    batch_size.saturating_mul(prefetch).max(1)
}

struct HostBatch<P, T, M = ImageMeta> {
    pixels: Vec<P>,
    samples: Vec<T>,
    metadata: Vec<M>,
}

/// Workers write disjoint image slots in the final batch allocation. Joining in permutation
/// order preserves the logical seed positions and the order seen by the optimizer.
fn prepare_window<W: Send, P: Default + Clone + Send, T: Send, M: Send>(
    workers: impl ExactSizeIterator<Item = W>,
    indices: &[usize],
    start: usize,
    batch_size: usize,
    image_shape: [usize; 3],
    prepare: impl Fn(&mut W, usize, usize, &mut [P]) -> crate::Result<(T, M)> + Sync,
) -> crate::Result<Vec<HostBatch<P, T, M>>> {
    let image_len = image_shape
        .into_iter()
        .try_fold(1usize, usize::checked_mul)
        .filter(|&len| len > 0)
        .ok_or("invalid batch image shape")?;
    let chunk_size = indices.len().div_ceil(workers.len()).max(1);
    let mut buffers: Vec<_> = indices
        .chunks(batch_size)
        .map(|batch| {
            let len = batch
                .len()
                .checked_mul(image_len)
                .ok_or("batch size overflow")?;
            Ok(vec![P::default(); len])
        })
        .collect::<Result<_, &'static str>>()?;
    let mut slots: Vec<_> = buffers
        .iter_mut()
        .flat_map(|buffer| buffer.chunks_exact_mut(image_len))
        .collect();
    let mut samples = std::thread::scope(|scope| {
        let prepare = &prepare;
        let handles: Vec<_> = workers
            .zip(indices.chunks(chunk_size).zip(slots.chunks_mut(chunk_size)))
            .enumerate()
            .map(|(i, (mut worker, (chunk, slots)))| {
                scope.spawn(move || {
                    chunk
                        .iter()
                        .zip(slots)
                        .enumerate()
                        .map(|(j, (&index, slot))| {
                            prepare(&mut worker, start + i * chunk_size + j, index, slot)
                        })
                        .collect::<Result<Vec<_>, _>>()
                })
            })
            .collect();
        let mut ordered = Vec::with_capacity(indices.len());
        for handle in handles {
            ordered.extend(
                handle
                    .join()
                    .map_err(|_| "training data worker panicked")??,
            );
        }
        Ok::<_, Box<dyn Error + Send + Sync>>(ordered)
    })?
    .into_iter();
    Ok(buffers
        .into_iter()
        .map(|pixels| {
            let (samples, metadata) = samples.by_ref().take(batch_size).unzip();
            HostBatch {
                pixels,
                samples,
                metadata,
            }
        })
        .collect())
}

struct PointBatchSource<'a> {
    config: &'a TrainingConfig,
    images: &'a [PathBuf],
    device: &'a Device,
    order: Vec<usize>,
    epoch: u64,
    next: usize,
}

impl<'a> PointBatchSource<'a> {
    fn new(
        config: &'a TrainingConfig,
        images: &'a [PathBuf],
        device: &'a Device,
        epoch: u64,
    ) -> Self {
        Self {
            config,
            images,
            device,
            epoch,
            next: 0,
            order: crate::training::data::loader::epoch_permutation(
                images.len(),
                config.seed,
                epoch,
            ),
        }
    }
}

impl EpochBatchSource<PointBatch> for PointBatchSource<'_> {
    fn batch_count(&self) -> usize {
        self.images.len().div_ceil(self.config.batch_size)
    }
    fn next_batch(&mut self) -> Result<Option<PointBatch>, String> {
        self.prepare()?
            .map(|host| Self::upload(host, self.device))
            .transpose()
    }
}

impl PrepareBatch<PointBatch> for PointBatchSource<'_> {
    type Host = (TensorData, Vec<Vec<[f32; 2]>>);
    fn prepare(&mut self) -> Result<Option<Self::Host>, String> {
        if self.next >= self.order.len() {
            return Ok(None);
        }
        let end = (self.next + self.config.batch_size).min(self.order.len());
        let side = self.config.model.input_size[0];
        let mut batches = prepare_window(
            std::iter::repeat_n((), self.config.workers.min(end - self.next)),
            &self.order[self.next..end],
            self.next,
            self.config.batch_size,
            [3, side, side],
            |_, position, index, pixels| {
                let path = &self.images[index];
                let key = SeedKey {
                    run_seed: self.config.seed,
                    epoch: self.epoch,
                    logical_position: position as u64,
                    sample_index: index as u64,
                    rank: 0,
                    path: &path.to_string_lossy(),
                };
                crate::training::data::point::prepare(path, &self.config.augmentation, key, pixels)
                    .map(|points| (points, ()))
            },
        )
        .map_err(|e| e.to_string())?;
        self.next = end;
        let batch = batches.pop().expect("nonempty point batch");
        Ok(Some((
            TensorData::new(batch.pixels, [batch.samples.len(), 3, side, side]),
            batch.samples,
        )))
    }
    fn upload((data, points): Self::Host, device: &Device) -> Result<PointBatch, String> {
        Ok(PointBatch {
            images: crate::training::data::batch::rgb_tensor(
                data,
                device,
                crate::training::dispatch::PixelRange::Unit,
            ),
            points,
        })
    }
}

struct HostClassificationBatch {
    images: TensorData,
    classes: Vec<u32>,
    metadata: Vec<ImageMeta>,
}

struct ClassificationBatchSource<'a> {
    config: &'a TrainingConfig,
    labels: crate::dataset::manifest::ClassificationLabels<'a>,
    images: &'a [PathBuf],
    device: &'a Device,
    pipeline: ClassificationPipeline,
    use_inference_crop: bool,
    order: Vec<usize>,
    epoch: u64,
    next_sample: usize,
    pending: VecDeque<HostClassificationBatch>,
}

impl<'a> ClassificationBatchSource<'a> {
    fn new(
        config: &'a TrainingConfig,
        dataset: &'a crate::training::data::ResolvedDataset,
        images: &'a [PathBuf],
        device: &'a Device,
        epoch: u64,
        training: bool,
    ) -> Result<Self, Box<dyn Error + Send + Sync>> {
        Ok(Self {
            config,
            labels: dataset.classification_labels(),
            images,
            device,
            use_inference_crop: !training
                && matches!(config.model.architecture, ModelId::EfficientNet(_)),
            pipeline: ClassificationPipeline::new(
                config
                    .augmentation
                    .resolve(crate::training::TaskKind::Classify, training)?,
            )?,
            order: crate::training::data::loader::epoch_permutation(
                images.len(),
                config.seed,
                epoch,
            ),
            epoch,
            next_sample: 0,
            pending: VecDeque::with_capacity(config.prefetch),
        })
    }

    fn refill(&mut self) -> Result<(), Box<dyn Error + Send + Sync>> {
        let aug = &self.config.augmentation;
        if aug.classification_mean == [0.; 3] && aug.classification_std == [1.; 3] {
            self.refill_with(|_, image, out| image.write_chw(false, out))
        } else {
            self.refill_with(ClassificationPipeline::write_normalized_chw)
        }
    }

    fn refill_with<T: Element + Default>(
        &mut self,
        format: impl Fn(&ClassificationPipeline, ByteImage, &mut [T]) -> Result<(), AugmentationError>
        + Sync,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        if self.next_sample >= self.order.len() {
            return Ok(());
        }
        let sample_count = prefetch_sample_capacity(self.config.batch_size, self.config.prefetch);
        let end = self
            .next_sample
            .saturating_add(sample_count)
            .min(self.order.len());
        let workers = self.config.workers.min(end - self.next_sample);
        let [channels, height, width] = self.pipeline.image_shape();
        let batches = prepare_window(
            std::iter::repeat_n((), workers),
            &self.order[self.next_sample..end],
            self.next_sample,
            self.config.batch_size,
            [channels, height, width],
            |_, position, index, slot| {
                let (image, class_id, metadata) = load_classification_image(
                    self.config,
                    &self.labels,
                    &self.images[index],
                    self.use_inference_crop,
                )?;
                if self.use_inference_crop {
                    format(&self.pipeline, image, slot)?;
                    return Ok((class_id, metadata));
                }
                let key = SeedKey {
                    run_seed: self.config.seed,
                    epoch: self.epoch,
                    logical_position: position as u64,
                    sample_index: index as u64,
                    rank: 0,
                    path: &metadata.image_id,
                };
                self.pipeline.apply_pixels(image, key, None, |image| {
                    format(&self.pipeline, image, slot)?;
                    Ok(slot)
                })?;
                Ok((class_id, metadata))
            },
        )?;
        for HostBatch {
            pixels,
            samples: classes,
            metadata,
        } in batches
        {
            let shape = [classes.len(), channels, height, width];
            self.pending.push_back(HostClassificationBatch {
                images: TensorData::new(pixels, shape),
                classes,
                metadata,
            });
        }
        self.next_sample = end;
        Ok(())
    }
}

impl EpochBatchSource<ClassificationBatch> for ClassificationBatchSource<'_> {
    fn batch_count(&self) -> usize {
        self.images.len().div_ceil(self.config.batch_size)
    }

    fn next_batch(&mut self) -> Result<Option<ClassificationBatch>, String> {
        self.prepare()?
            .map(|host| Self::upload(host, self.device))
            .transpose()
    }
}

impl PrepareBatch<ClassificationBatch> for ClassificationBatchSource<'_> {
    type Host = HostClassificationBatch;

    fn prepare(&mut self) -> Result<Option<Self::Host>, String> {
        if self.pending.is_empty() {
            self.refill().map_err(|error| error.to_string())?;
        }
        Ok(self.pending.pop_front())
    }

    fn upload(batch: Self::Host, device: &Device) -> Result<ClassificationBatch, String> {
        ClassificationBatch::from_data(batch.images, batch.classes, batch.metadata, device)
    }
}

#[derive(Clone)]
enum VisionSampleLoader<'a> {
    Yolo {
        dataset: &'a crate::training::data::ResolvedDataset,
        images: &'a [PathBuf],
    },
    Coco {
        index: Arc<crate::training::data::coco::CocoIndex>,
    },
}

#[derive(Clone, Copy)]
enum VisionDatasetSplit {
    Train,
    Validation,
}

impl VisionDatasetSplit {
    fn images(self, dataset: &crate::training::data::ResolvedDataset) -> &[PathBuf] {
        match self {
            Self::Train => &dataset.train_images,
            Self::Validation => &dataset.val_images,
        }
    }

    fn annotations(self, dataset: &crate::training::data::ResolvedDataset) -> Option<&PathBuf> {
        match self {
            Self::Train => dataset.train_annotations.as_ref(),
            Self::Validation => dataset.val_annotations.as_ref(),
        }
    }

    fn is_training(self) -> bool {
        matches!(self, Self::Train)
    }
}

fn order_images_by_target_density(
    images: &[PathBuf],
    counts: &[usize],
) -> Result<Vec<PathBuf>, Box<dyn Error + Send + Sync>> {
    if counts.len() != images.len() {
        return Err("target-density index differs from the training image table".into());
    }
    let mut order = (0..images.len()).collect::<Vec<_>>();
    order.sort_by(|left, right| {
        counts[*right]
            .cmp(&counts[*left])
            .then_with(|| images[*left].cmp(&images[*right]))
    });
    Ok(order
        .into_iter()
        .map(|index| images[index].clone())
        .collect())
}

impl<'a> VisionSampleLoader<'a> {
    fn new(
        dataset: &'a crate::training::data::ResolvedDataset,
        images: &'a [PathBuf],
        split: VisionDatasetSplit,
    ) -> Result<Self, Box<dyn Error + Send + Sync>> {
        match dataset.format {
            DatasetFormat::PointDetect => {
                Err("expected box or mask labels, found point labels".into())
            }
            DatasetFormat::Yolo => Ok(Self::Yolo { dataset, images }),
            DatasetFormat::Coco => {
                // Auto-batch probes may reorder samples, so never infer the split from equality.
                let annotation = split
                    .annotations(dataset)
                    .ok_or("COCO split has no resolved annotation file")?;
                let images_root = split
                    .images(dataset)
                    .first()
                    .and_then(|path| path.parent())
                    .ok_or("COCO split contains no image root")?;
                let mut index = crate::training::data::coco::load_index(annotation, images_root)?;
                if index.class_names != dataset.class_names {
                    return Err("COCO category table differs from dataset names".into());
                }
                let mut by_path = index
                    .records
                    .drain(..)
                    .map(|record| (record.path.clone(), record))
                    .collect::<std::collections::BTreeMap<_, _>>();
                index.records = images
                    .iter()
                    .map(|path| {
                        by_path.remove(path).ok_or_else(|| {
                            format!(
                                "COCO annotations have no image record for {}",
                                path.display()
                            )
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                if split.is_training() {
                    for record in &mut index.records {
                        record.targets.retain(|target| !target.crowd);
                    }
                }
                Ok(Self::Coco {
                    index: Arc::new(index),
                })
            }
            DatasetFormat::ClassificationFolders => {
                Err("classification folders cannot feed a detector loader".into())
            }
        }
    }

    fn len(&self) -> usize {
        match self {
            Self::Yolo { images, .. } => images.len(),
            Self::Coco { index } => index.records.len(),
        }
    }

    /// Put annotation-dense samples first so a short segmentation memory probe observes the
    /// dataset's largest raw instance counts instead of an arbitrary shuffled prefix.
    fn images_by_target_density(
        &self,
        images: &[PathBuf],
    ) -> Result<Vec<PathBuf>, Box<dyn Error + Send + Sync>> {
        let counts = match self {
            Self::Yolo { .. } => images
                .iter()
                .map(|image| {
                    let labels = crate::training::data::manifest::yolo_label_path(image);
                    if !labels.exists() {
                        return Ok(0);
                    }
                    Ok(std::fs::read_to_string(labels)?
                        .lines()
                        .filter(|line| !line.trim().is_empty())
                        .count())
                })
                .collect::<Result<Vec<_>, std::io::Error>>()?,
            Self::Coco { index } => index
                .records
                .iter()
                .map(|record| record.targets.len())
                .collect(),
        };
        order_images_by_target_density(images, &counts)
    }

    fn load(
        &self,
        index: usize,
    ) -> Result<crate::training::data::VisionSample, Box<dyn Error + Send + Sync>> {
        match self {
            Self::Yolo { dataset, images } => Ok(crate::training::data::loader::load_yolo_sample(
                dataset,
                &images[index],
            )?),
            Self::Coco { index: dataset } => Ok(dataset.load_sample(index, false)?),
        }
    }
}

#[derive(Clone)]
struct CachedAugSample {
    sample: AugSample,
    crowd: Vec<bool>,
}

struct BoundedLru<T> {
    entries: HashMap<usize, T>,
    order: VecDeque<usize>,
    capacity: usize,
    peak: usize,
}

impl<T: Clone> BoundedLru<T> {
    fn new(capacity: usize) -> Self {
        Self {
            entries: HashMap::new(),
            order: VecDeque::new(),
            capacity: capacity.max(1),
            peak: 0,
        }
    }

    fn get(&mut self, index: usize) -> Option<T> {
        let entry = self.entries.get(&index).cloned()?;
        self.touch(index);
        Some(entry)
    }

    fn insert(&mut self, index: usize, entry: T) {
        if self.entries.len() == self.capacity
            && !self.entries.contains_key(&index)
            && let Some(evicted) = self.order.pop_front()
        {
            self.entries.remove(&evicted);
        }
        self.entries.insert(index, entry);
        self.touch(index);
        self.peak = self.peak.max(self.entries.len());
    }

    fn touch(&mut self, index: usize) {
        if let Some(position) = self.order.iter().position(|cached| *cached == index) {
            self.order.remove(position);
        }
        self.order.push_back(index);
    }
}

struct LazyPartnerPool<'a> {
    loader: VisionSampleLoader<'a>,
    cache: Option<BoundedLru<CachedAugSample>>,
    imgsz: usize,
}

impl<'a> LazyPartnerPool<'a> {
    fn new(loader: VisionSampleLoader<'a>, capacity: usize, imgsz: usize) -> Self {
        Self {
            loader,
            cache: (capacity > 0).then(|| BoundedLru::new(capacity)),
            imgsz,
        }
    }

    fn load(
        &mut self,
        index: usize,
    ) -> Result<CachedAugSample, crate::data::augmentation::AugmentationError> {
        if let Some(entry) = self.cache.as_mut().and_then(|cache| cache.get(index)) {
            return Ok(entry);
        }
        let vision = self.loader.load(index).map_err(|error| {
            crate::data::augmentation::AugmentationError::new(error.to_string())
        })?;
        let crowd = vision.targets.iter().map(|target| target.crowd).collect();
        let sample = AugSample::from_vision(vision, index, self.imgsz, false)?;
        let entry = CachedAugSample { sample, crowd };
        if let Some(cache) = &mut self.cache {
            cache.insert(index, entry.clone());
        }
        Ok(entry)
    }
}

impl crate::data::augmentation::PartnerProvider for LazyPartnerPool<'_> {
    fn len(&self) -> usize {
        self.loader.len()
    }

    fn get(
        &mut self,
        index: usize,
    ) -> Result<AugSample, crate::data::augmentation::AugmentationError> {
        Ok(self.load(index)?.sample)
    }

    fn candidate_index(&self, logical_position: usize, draw: usize) -> usize {
        let len = self.len();
        if len == 0 {
            return 0;
        }
        let start = logical_position.saturating_sub(len - 1) % len;
        (start + draw.wrapping_mul(0x9e3779b9usize) % len) % len
    }
}

struct VisionEpochFormatter<'a> {
    config: &'a TrainingConfig,
    images: &'a [PathBuf],
    // YOLOX validation uses its inference letterbox in manifest order.
    pipeline: Option<AugmentationPipeline>,
    pools: Vec<LazyPartnerPool<'a>>,
    order: Vec<usize>,
    epoch: u64,
    next_sample: usize,
    pending: VecDeque<FormattedVisionBatch>,
}

type FormattedVisionBatch = HostBatch<u8, FormattedDetectionSample<()>>;

impl<'a> VisionEpochFormatter<'a> {
    fn new(
        config: &'a TrainingConfig,
        images: &'a [PathBuf],
        epoch: u64,
        task: crate::training::TaskKind,
        loader: VisionSampleLoader<'a>,
        training: bool,
        shuffle: bool,
    ) -> Result<Self, Box<dyn Error + Send + Sync>> {
        let yolox_validation = !training
            && crate::training::dispatch::recipe_for(config.model.architecture).loss
                == crate::training::dispatch::LossFamily::YoloxSimOta;
        if yolox_validation && config.model.input_size[0] != config.model.input_size[1] {
            return Err("YOLOX validation currently requires a square input".into());
        }
        let pipeline = if yolox_validation {
            None
        } else {
            Some(AugmentationPipeline::for_epoch(
                config.augmentation.resolve(task, training)?,
                epoch as usize,
                config.epochs,
            )?)
        };
        let capacity = prefetch_sample_capacity(config.batch_size, config.prefetch);
        let worker_count = config.workers.max(1).min(capacity);
        let cached_samples = if pipeline
            .as_ref()
            .is_some_and(AugmentationPipeline::mixed_images_enabled)
        {
            capacity
        } else {
            0
        };
        let capacity_per_worker = cached_samples / worker_count;
        let capacity_remainder = cached_samples % worker_count;
        let pools = (0..worker_count)
            .map(|worker| {
                LazyPartnerPool::new(
                    loader.clone(),
                    capacity_per_worker + usize::from(worker < capacity_remainder),
                    config.augmentation.imgsz,
                )
            })
            .collect();
        Ok(Self {
            config,
            images,
            pipeline,
            pools,
            order: if shuffle && !yolox_validation {
                crate::training::data::loader::epoch_permutation(images.len(), config.seed, epoch)
            } else {
                (0..images.len()).collect()
            },
            epoch,
            next_sample: 0,
            pending: VecDeque::with_capacity(config.prefetch),
        })
    }

    fn batch_count(&self) -> usize {
        self.images.len().div_ceil(self.config.batch_size)
    }

    fn next_formatted(&mut self) -> Result<Option<FormattedVisionBatch>, String> {
        if self.pending.is_empty() {
            self.refill().map_err(|error| error.to_string())?;
        }
        Ok(self.pending.pop_front())
    }

    fn refill(&mut self) -> Result<(), Box<dyn Error + Send + Sync>> {
        let end = self
            .next_sample
            .saturating_add(prefetch_sample_capacity(
                self.config.batch_size,
                self.config.prefetch,
            ))
            .min(self.order.len());
        if self.next_sample == end {
            return Ok(());
        }
        let side = if self.pipeline.is_some() {
            self.config.augmentation.imgsz
        } else {
            self.config.model.input_size[0]
        };
        let batches = prepare_window(
            self.pools.iter_mut(),
            &self.order[self.next_sample..end],
            self.next_sample,
            self.config.batch_size,
            [3, side, side],
            |pool, position, index, slot| {
                let Some(pipeline) = &self.pipeline else {
                    return prepare_yolox_validation_sample(pool.loader.load(index)?, side, slot);
                };
                let path = self.images[index].to_string_lossy();
                prepare_vision_sample(
                    pipeline,
                    pool,
                    SeedKey {
                        run_seed: self.config.seed,
                        epoch: self.epoch,
                        logical_position: position as u64,
                        sample_index: index as u64,
                        rank: 0,
                        path: &path,
                    },
                    index,
                    slot,
                )
            },
        )?;
        self.pending.extend(batches);
        self.next_sample = end;
        Ok(())
    }
}

fn prepare_vision_sample(
    pipeline: &AugmentationPipeline,
    pool: &mut LazyPartnerPool<'_>,
    key: SeedKey<'_>,
    index: usize,
    slot: &mut [u8],
) -> Result<(FormattedDetectionSample<()>, ImageMeta), Box<dyn Error + Send + Sync>> {
    let primary = pool.load(index)?;
    let path = key.path.to_owned();
    let (sample, _) = pipeline.apply_with(primary.sample, pool, key, |image, bgr| {
        image.write_chw(bgr, slot)
    })?;
    let [_, canvas_height, canvas_width] = sample.image_shape;
    let geometry = &sample.geometry;
    let metadata = ImageMeta {
        image_id: path,
        source_size: [
            geometry.original_shape[1] as u32,
            geometry.original_shape[0] as u32,
        ],
        canvas_size: [canvas_width as u32, canvas_height as u32],
        scale: geometry.ratio,
        pad: geometry.pad,
        crowd: primary.crowd,
    };
    Ok((sample, metadata))
}

struct DetectionBatchSource<'a> {
    upload: Option<&'a Device>,
    formatter: VisionEpochFormatter<'a>,
    device: &'a Device,
}

impl<'a> DetectionBatchSource<'a> {
    fn validation(
        config: &'a TrainingConfig,
        dataset: &'a crate::training::data::ResolvedDataset,
        device: &'a Device,
        epoch: u64,
    ) -> Result<Self, Box<dyn Error + Send + Sync>> {
        let images = &dataset.val_images;
        let loader = VisionSampleLoader::new(dataset, images, VisionDatasetSplit::Validation)?;
        Self::new(config, images, device, epoch, loader, false)
    }

    fn new(
        config: &'a TrainingConfig,
        images: &'a [PathBuf],
        device: &'a Device,
        epoch: u64,
        loader: VisionSampleLoader<'a>,
        training: bool,
    ) -> Result<Self, Box<dyn Error + Send + Sync>> {
        Ok(Self {
            upload: (training && device.supports_dtype(burn::tensor::DType::U8)).then_some(device),
            formatter: VisionEpochFormatter::new(
                config,
                images,
                epoch,
                crate::training::TaskKind::Detect,
                loader,
                training,
                true,
            )?,
            device,
        })
    }
}

impl EpochBatchSource<DetectionBatch> for DetectionBatchSource<'_> {
    fn batch_count(&self) -> usize {
        self.formatter.batch_count()
    }

    fn next_batch(&mut self) -> Result<Option<DetectionBatch>, String> {
        self.prepare()?
            .map(|host| Self::upload(host, self.device))
            .transpose()
    }
}

impl PrepareBatch<DetectionBatch> for DetectionBatchSource<'_> {
    type Host = super::data::batch::PreparedDetectionBatch;

    fn prepare(&mut self) -> Result<Option<Self::Host>, String> {
        self.formatter
            .next_formatted()?
            .map(|batch| {
                let range =
                    crate::training::dispatch::recipe_for(self.formatter.config.model.architecture)
                        .pixel_range();
                FormattedDetectionBatch::with_pixels(&batch.samples, batch.pixels)?.prepare(
                    batch.metadata,
                    range,
                    self.upload,
                )
            })
            .transpose()
    }

    fn upload(batch: Self::Host, device: &Device) -> Result<DetectionBatch, String> {
        Ok(batch.into_device(device))
    }
}

struct SegmentationBatchSource<'a> {
    semantic_targets: bool,
    formatter: VisionEpochFormatter<'a>,
    device: &'a Device,
}

impl<'a> SegmentationBatchSource<'a> {
    fn new(
        config: &'a TrainingConfig,
        images: &'a [PathBuf],
        device: &'a Device,
        epoch: u64,
        loader: VisionSampleLoader<'a>,
        training: bool,
        shuffle: bool,
    ) -> Result<Self, Box<dyn Error + Send + Sync>> {
        Ok(Self {
            semantic_targets: training
                && crate::training::dispatch::recipe_for(config.model.architecture)
                    .uses_semantic_targets(),
            formatter: VisionEpochFormatter::new(
                config,
                images,
                epoch,
                crate::training::TaskKind::Segment,
                loader,
                training,
                shuffle,
            )?,
            device,
        })
    }
}

impl EpochBatchSource<PackedSegmentationBatch> for SegmentationBatchSource<'_> {
    fn batch_count(&self) -> usize {
        self.formatter.batch_count()
    }

    fn next_batch(&mut self) -> Result<Option<PackedSegmentationBatch>, String> {
        self.prepare()?
            .map(|host| Self::upload(host, self.device))
            .transpose()
    }
}

impl SegmentationBatchSource<'_> {
    fn formatted(
        &mut self,
    ) -> Result<Option<(FormattedSegmentationBatch, Vec<ImageMeta>)>, String> {
        self.formatter
            .next_formatted()?
            .map(|batch| {
                let detection = FormattedDetectionBatch::with_pixels(&batch.samples, batch.pixels)?;
                Ok((
                    FormattedSegmentationBatch::with_detection(
                        &batch.samples,
                        detection,
                        self.semantic_targets,
                    )?,
                    batch.metadata,
                ))
            })
            .transpose()
    }
}

impl PrepareBatch<PackedSegmentationBatch> for SegmentationBatchSource<'_> {
    type Host = PackedSegmentationBatch;

    fn prepare(&mut self) -> Result<Option<Self::Host>, String> {
        self.formatted()?
            .map(|(batch, metadata)| {
                let ready = batch.into_packed_device(metadata, self.device)?;
                self.device.flush().map_err(|error| error.to_string())?;
                Ok(ready)
            })
            .transpose()
    }

    fn upload(batch: Self::Host, _: &Device) -> Result<PackedSegmentationBatch, String> {
        Ok(batch)
    }
}

#[derive(Debug, Clone, Copy)]
enum ReplacedProjection {
    Classifier,
    Detector,
    Yolox,
    Yolov3,
    Yolo26Segment,
}

impl ReplacedProjection {
    fn is_class_output(self, path: &str) -> bool {
        match self {
            Self::Classifier => path.starts_with("head.linear."),
            Self::Yolox => path.starts_with("head.cls_preds."),
            Self::Yolov3 => {
                path.starts_with("head.p4.cls_2.") || path.starts_with("head.p5.cls_2.")
            }
            Self::Detector | Self::Yolo26Segment => {
                matches!(detector_layer(path), Some(("cls_out", _)))
                    || (matches!(self, Self::Yolo26Segment)
                        && path.starts_with("head.proto.sem_out."))
            }
        }
    }

    fn is_tower_resize(self, error: &ApplyError) -> bool {
        let ApplyError::ShapeMismatch {
            path,
            expected,
            found,
        } = error
        else {
            return false;
        };
        let Some((layer, param)) = detector_layer(path) else {
            return false;
        };
        if !matches!(self, Self::Detector | Self::Yolo26Segment)
            || !matches!(
                layer,
                "cls_0" | "cls_1" | "cls_pw_0" | "cls_dw_1" | "cls_pw_1"
            )
        {
            return false;
        }
        match (param, expected.as_slice(), found.as_slice()) {
            (param, [_], [_]) => param.starts_with("bn."),
            ("conv.weight", [out, input, kh, kw], [old_out, old_input, old_kh, old_kw]) => {
                let input_matches = if matches!(layer, "cls_1" | "cls_pw_1") {
                    input == out && old_input == old_out
                } else {
                    input == old_input
                };
                out != old_out && input_matches && kh == old_kh && kw == old_kw
            }
            _ => false,
        }
    }
}

fn detector_layer(path: &str) -> Option<(&str, &str)> {
    let head = path.strip_prefix("head.")?;
    let (branch, tensor) = head
        .strip_prefix("detect.")
        .unwrap_or(head)
        .split_once('.')?;
    if !matches!(branch, "p3" | "p4" | "p5" | "o2m_p3" | "o2m_p4" | "o2m_p5") {
        return None;
    }
    tensor.split_once('.')
}

fn initialize_training_model<M: Module>(
    build: impl Fn(usize) -> M,
    class_names: &[String],
    pretrained: Option<(burn_store::BurnpackStore, Vec<String>)>,
    projection: ReplacedProjection,
) -> crate::Result<M> {
    let Some((store, source_names)) = pretrained else {
        return Ok(build(class_names.len()));
    };
    let mut source = build(source_names.len());
    let loaded = crate::load_burnpack_into(&mut source, store)?;
    if source_names.as_slice() == class_names {
        return Ok(source);
    }
    // Omitted auxiliary heads must keep the new model's initialization.
    let stored = source.collect(
        Some(PathFilter::new().with_full_paths(loaded.applied)),
        None,
        false,
    );
    transfer_pretrained(
        build(class_names.len()),
        stored,
        projection,
        &source_names,
        class_names,
    )
}

/// Match capitalization and surrounding whitespace when a name is unambiguous in both tables.
/// If either table has distinct classes like "A" and "a", only exact spelling identifies them.
fn matching_classes(source: &[String], target: &[String]) -> Vec<(usize, usize)> {
    fn by_name(names: &[String]) -> HashMap<String, Vec<usize>> {
        let mut groups = HashMap::<_, Vec<_>>::new();
        for (index, name) in names.iter().enumerate() {
            groups
                .entry(name.trim().to_lowercase())
                .or_default()
                .push(index);
        }
        groups
    }

    let source_groups = by_name(source);
    let mut matches = Vec::new();
    for (name, targets) in by_name(target) {
        let Some(sources) = source_groups.get(&name) else {
            continue;
        };
        if let ([src], [dst]) = (sources.as_slice(), targets.as_slice()) {
            matches.push((*src, *dst));
        } else {
            for dst in targets {
                if let Some(&src) = sources.iter().find(|&&src| source[src] == target[dst]) {
                    matches.push((src, dst));
                }
            }
        }
    }
    matches
}

fn remap_class_output(
    source: &burn_pack::Tensor,
    fresh: burn_pack::Tensor,
    source_count: usize,
    target_count: usize,
    matches: &[(usize, usize)],
) -> crate::Result<burn_pack::Tensor> {
    use burn_store::bridge;

    // Native Linear stores [features, classes]. Conv2d stores [classes, features, 1, 1].
    let (src, dst) = (source.shape.as_slice(), fresh.shape.as_slice());
    let axis = usize::from(source.name == "head.linear.weight");
    if src.get(axis) != Some(&source_count)
        || dst.get(axis) != Some(&target_count)
        || source.dtype != fresh.dtype
    {
        return Err(format!(
            "invalid class projection {}: {src:?} -> {dst:?}",
            source.name
        )
        .into());
    }
    if src[..axis] != dst[..axis] || src[axis + 1..] != dst[axis + 1..] {
        // A detector tower can change width with its class count. Its output bias still transfers.
        if source_count != target_count
            && source.name.ends_with(".cls_out.weight")
            && matches!((src, dst), ([_, _, 1, 1], [_, _, 1, 1]))
        {
            return Ok(fresh);
        }
        return Err(format!(
            "incompatible class projection {}: {src:?} -> {dst:?}",
            source.name
        )
        .into());
    }
    if matches.is_empty() {
        return Ok(fresh);
    }
    let block = dst[axis + 1..].iter().product::<usize>();
    let src_data = bridge::to_data(source)?;
    let mut dst_data = bridge::to_data(&fresh)?;
    let src_rows = src_data
        .as_slice::<f32>()?
        .chunks_exact(source_count * block);
    let dst_rows = dst_data
        .as_mut_slice::<f32>()?
        .chunks_exact_mut(target_count * block);
    for (src_row, dst_row) in src_rows.zip(dst_rows) {
        for &(src, dst) in matches {
            dst_row[dst * block..(dst + 1) * block]
                .copy_from_slice(&src_row[src * block..(src + 1) * block]);
        }
    }
    Ok(bridge::from_data(dst_data, fresh.name, fresh.param_id))
}

fn transfer_pretrained<M: Module>(
    mut target: M,
    mut tensors: Vec<burn_pack::Tensor>,
    projection: ReplacedProjection,
    source_names: &[String],
    target_names: &[String],
) -> crate::Result<M> {
    let matches = matching_classes(source_names, target_names);
    let outputs = PathFilter::new().with_full_paths(
        tensors
            .iter()
            .filter(|t| projection.is_class_output(&t.name))
            .map(|t| t.name.clone()),
    );
    let mut fresh: HashMap<_, _> = target
        .collect(Some(outputs), None, false)
        .into_iter()
        .map(|t| (t.name.clone(), t))
        .collect();
    if fresh.is_empty() {
        return Err("pretrained model has no matching class projection tensors".into());
    }
    for tensor in &mut tensors {
        if let Some(initial) = fresh.remove(&tensor.name) {
            *tensor = remap_class_output(
                tensor,
                initial,
                source_names.len(),
                target_names.len(),
                &matches,
            )?;
        }
    }
    let mut result = target.apply(tensors, None, None, false);

    // Burn leaves shape-mismatched tensors at their target initialization.
    if source_names.len() != target_names.len() {
        result
            .errors
            .retain(|error| !projection.is_tower_resize(error));
    }
    result
        .missing
        .retain(|(path, container)| crate::keep_inference_tensor(path, container));
    if !result.errors.is_empty() || !result.missing.is_empty() || !result.unused.is_empty() {
        return Err(format!(
            "pretrained transfer differed outside the documented class projections:\n{result}"
        )
        .into());
    }
    eprintln!(
        "Matched {} of {} target classes by name.",
        matches.len(),
        target_names.len(),
    );
    Ok(target)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum TrainingInitialization {
    /// Construct the named architecture with freshly initialized parameters.
    Scratch(ModelId),
    /// Initialize from a self-describing Montgomery inference Burnpack.
    Pretrained(PathBuf),
    /// Continue from a full native training checkpoint.
    Resume(PathBuf),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TrainingRequest {
    pub initialization: TrainingInitialization,
    pub data: Option<PathBuf>,
    pub epochs: usize,
    pub learning_rate: Option<f64>,
    pub batch_size: usize,
    pub accumulation: usize,
    pub workers: usize,
    pub prefetch: usize,
    pub image_size: Option<usize>,
    pub point_stride: Option<crate::PointStride>,
    pub train_backbone: Option<crate::models::dinov3::BackboneTuning>,
    pub seed: u64,
    pub run_root: PathBuf,
    pub name: String,
    pub dry_run: bool,
    pub val_confidence: Option<f32>,
    pub val_iou: Option<f32>,
    pub point_radius: Option<f32>,
    pub max_detections: Option<usize>,
    pub validation_enabled: bool,
    pub export_artifacts: bool,
    pub checkpoint_interval: usize,
}

pub fn train(request: TrainingRequest) -> Result<PathBuf, Box<dyn Error + Send + Sync>> {
    run_training(request, false)
}

/// CLI entry point. Omitted flags inherit the checkpoint settings or the fresh-run defaults.
#[doc(hidden)]
pub fn train_with_overrides(
    request: TrainingRequest,
    validation_enabled: Option<bool>,
    checkpoint_interval: Option<usize>,
) -> Result<PathBuf, Box<dyn Error + Send + Sync>> {
    spawn_training(request, false, validation_enabled, checkpoint_interval)
}

/// Runs the bounded optimizer-step workload used by the CLI's isolated auto-batch worker.
///
/// This is public only because the package's binary is a separate crate; it is not a stable API.
#[doc(hidden)]
pub fn probe_batch(request: TrainingRequest) -> Result<PathBuf, Box<dyn Error + Send + Sync>> {
    run_training(request, true)
}

fn run_training(
    request: TrainingRequest,
    probe_only: bool,
) -> Result<PathBuf, Box<dyn Error + Send + Sync>> {
    let validation_enabled = Some(request.validation_enabled);
    let checkpoint_interval = Some(request.checkpoint_interval);
    spawn_training(request, probe_only, validation_enabled, checkpoint_interval)
}

fn spawn_training(
    request: TrainingRequest,
    probe_only: bool,
    validation_enabled: Option<bool>,
    checkpoint_interval: Option<usize>,
) -> Result<PathBuf, Box<dyn Error + Send + Sync>> {
    let worker = std::thread::Builder::new()
        .name("montgomery-training".into())
        .stack_size(64 * 1024 * 1024)
        .spawn(move || train_inner(request, probe_only, validation_enabled, checkpoint_interval))?;
    worker.join().map_err(|_| {
        Box::<dyn Error + Send + Sync>::from("native training worker thread panicked")
    })?
}

pub(crate) fn load_point_body<M: Module>(
    model: &mut M,
    store: burn_store::BurnpackStore,
) -> crate::Result<()> {
    // Transfer only encoder parameters. The new point decoder keeps its initialization.
    let mut store = store
        .with_regex(r"^(body|convnext)\.")
        .with_from_adapter(burn_store::HalfPrecisionAdapter::new())
        .allow_partial(true);
    let result = model.load_from(&mut store)?;
    if result.applied.is_empty()
        || !result.errors.is_empty()
        || result
            .missing
            .iter()
            .any(|(path, _)| path.starts_with("body.") || path.starts_with("convnext."))
    {
        return Err(format!("incomplete detector body transfer: {result}").into());
    }
    Ok(())
}

fn train_inner(
    request: TrainingRequest,
    probe_only: bool,
    validation_enabled: Option<bool>,
    checkpoint_interval: Option<usize>,
) -> Result<PathBuf, Box<dyn Error + Send + Sync>> {
    let resume = match &request.initialization {
        TrainingInitialization::Resume(path) => Some(path),
        TrainingInitialization::Scratch(_) | TrainingInitialization::Pretrained(_) => None,
    };
    if resume.is_some() && request.learning_rate.is_some() {
        return Err("resumed training uses the checkpoint's saved learning rate".into());
    }
    let resume_manifest = resume.map(crate::training::checkpoint::load).transpose()?;
    let (model_id, pretrained, source_stride) = match &request.initialization {
        TrainingInitialization::Scratch(model) => (*model, None, None),
        TrainingInitialization::Pretrained(path) => {
            crate::require_burnpack_path(path)?;
            let metadata = crate::artifact_metadata(path)?;
            let model_id = metadata
                .model_id
                .ok_or("Burnpack artifact is missing montgomery.model metadata")?;
            let names = metadata
                .class_names
                .unwrap_or_else(|| crate::catalog_class_names(model_id));
            (
                model_id,
                Some((burn_store::BurnpackStore::from_file(path), names)),
                metadata.point_stride,
            )
        }
        TrainingInitialization::Resume(_) => (
            resume_manifest
                .as_ref()
                .expect("resume initialization loaded a manifest")
                .config
                .model
                .architecture,
            None,
            None,
        ),
    };
    let dataset_path = resume_manifest
        .as_ref()
        .map(|manifest| manifest.config.data.clone())
        .or_else(|| request.data.clone())
        .ok_or("scratch and pretrained training require --data")?;
    let dataset = DatasetManifest::load(&dataset_path)?;
    let point_variant = if resume.is_none() && dataset.format == DatasetFormat::PointDetect {
        match model_id {
            ModelId::DinoEmbeddings(scale) => Some(ModelId::DinoPoints(scale)),
            ModelId::Yolo26N => Some(ModelId::Yolo26NPoint),
            ModelId::Yolo26S => Some(ModelId::Yolo26SPoint),
            ModelId::Yolo26M => Some(ModelId::Yolo26MPoint),
            ModelId::Yolo26L => Some(ModelId::Yolo26LPoint),
            ModelId::Yolo26X => Some(ModelId::Yolo26XPoint),
            _ => None,
        }
    } else {
        None
    };
    let model_id = point_variant.unwrap_or(model_id);
    if resume.is_some() && request.train_backbone.is_some() {
        return Err("resume restores the checkpoint encoder tuning policy".into());
    }
    if resume.is_some() && request.point_stride.is_some() {
        return Err("resume uses the checkpoint's saved point stride".into());
    }
    let spec = if let Some(manifest) = &resume_manifest {
        if manifest.config.model.class_names != dataset.class_names {
            return Err("resume checkpoint class table differs from the resolved dataset".into());
        }
        manifest.config.model.clone()
    } else {
        let mut spec = ModelSpec::new(
            model_id,
            dataset.class_names.clone(),
            request.image_size.map(|side| [side, side]),
        )?;
        spec.train_backbone = request.train_backbone;
        spec.point_stride = request.point_stride.or(source_stride).or(spec.point_stride);
        spec.validate()?;
        spec
    };
    if spec.task == crate::training::TaskKind::Embeddings {
        return Err("DINOv3 encoder training requires a point-detect dataset".into());
    }
    if matches!(model_id, ModelId::DinoPoints(_)) && resume.is_none() && pretrained.is_none() {
        return Err("DINOv3 point training requires a pretrained encoder or point Burnpack".into());
    }
    if spec.task == crate::training::TaskKind::Semantic {
        return Err(
            "semantic segmentation models are inference-only; native training is not supported"
                .into(),
        );
    }
    if spec.task == crate::training::TaskKind::Depth {
        return Err(
            "depth estimation models are inference-only; native training is not supported".into(),
        );
    }
    validate_dataset_task(spec.task, dataset.format)?;
    let mut config = resume_manifest
        .as_ref()
        .map(|manifest| manifest.config.clone())
        .unwrap_or_else(|| TrainingConfig::yolox(spec, dataset_path, request.run_root));
    if resume_manifest.is_none() {
        config.epochs = request.epochs;
        config.batch_size = request.batch_size;
        config.accumulation = request.accumulation;
        config.workers = request.workers;
        config.prefetch = request.prefetch;
        config.seed = request.seed;
        if matches!(
            crate::training::dispatch::recipe_for(config.model.architecture).loss,
            crate::training::dispatch::LossFamily::YoloxSimOta
        ) {
            config.optimizer = OptimizerKind::Sgd;
            config.schedule = ScheduleKind::YoloxWarmCosine;
            config.initial_lr =
                TrainingConfig::yolox_initial_lr(config.batch_size, config.accumulation);
        } else {
            config.optimizer = OptimizerKind::AdamW;
            config.schedule = ScheduleKind::Cosine;
            config.initial_lr = 1e-3;
        }
        if let Some(rate) = request.learning_rate {
            config.initial_lr = rate;
        }
        config.augmentation.imgsz = config.model.input_size[0];
        if let Some(value) = request.val_confidence {
            config.validation.confidence = value;
        }
        config.validation.point_radius = request.point_radius;
        if let Some(value) = request.val_iou {
            config.validation.iou = value;
        }
        if let Some(value) = request.max_detections {
            config.validation.max_detections = value;
        }
    }
    config.apply_run_overrides(validation_enabled, checkpoint_interval);
    config.validate()?;
    if config.validation_enabled && dataset.val_images.is_empty() {
        return Err(
            "dataset manifest has no validation images; add a validation split or pass --no-val"
                .into(),
        );
    }
    let (device, adapter) = crate::default_wgpu_device();
    // Validation runs the EMA through `valid()`, so its batches skip the autodiff wrapper.
    let validation_device = device.clone();
    let device = device.autodiff();
    device.seed(config.seed);
    eprintln!("Training adapter: {adapter}");
    let epoch = resume_manifest
        .as_ref()
        .map_or(0, |value| value.state.epoch as u64);
    let batch_count = dataset.train_images.len().div_ceil(config.batch_size);
    if batch_count == 0 {
        return Err("training split produces no batches".into());
    }
    let trainer = if let Some((resume, manifest)) = resume.zip(resume_manifest) {
        let mut trainer = Trainer::from_manifest(resume, manifest)?;
        trainer.config = config;
        trainer.scheduler.resume_for_epochs(
            trainer.state.optimizer_step,
            trainer.state.epoch..trainer.config.epochs,
            batch_count.div_ceil(trainer.config.accumulation),
        )?;
        trainer.config.warmup_steps = trainer.scheduler.warmup_steps;
        trainer
    } else {
        config.set_automatic_warmup(batch_count);
        let trainer = Trainer::create(config, &request.name, batch_count)?;
        trainer.run.write_dataset(&dataset)?;
        trainer.run.write_environment(&adapter, &dataset)?;
        trainer
    };
    let config = trainer.config.clone();
    let class_names = &config.model.class_names;
    let model_id = config.model.architecture;

    macro_rules! run {
        ($config:expr) => {{
            let model = initialize_training_model(
                |nc| $config.init_with_classes(nc, &device),
                class_names,
                pretrained,
                ReplacedProjection::Classifier,
            )?;
            run_task(
                model,
                trainer,
                ClassificationBatchSource::new(
                    &config,
                    &dataset,
                    &dataset.train_images,
                    &device,
                    epoch,
                    true,
                )?,
                |epoch| {
                    ClassificationBatchSource::new(
                        &config,
                        &dataset,
                        &dataset.train_images,
                        &device,
                        epoch,
                        true,
                    )
                },
                |model| {
                    validate_classification_loaded(
                        model,
                        ClassificationBatchSource::new(
                            &config,
                            &dataset,
                            &dataset.val_images,
                            &validation_device,
                            0,
                            false,
                        )?,
                        model_id,
                    )
                },
                RunTaskOptions {
                    dry_run: request.dry_run,
                    probe_only,
                    resume,
                    device: &device,
                },
            )
        }};
    }
    macro_rules! run_detect {
        ($build:expr, $projection:expr) => {{
            let model = initialize_training_model($build, class_names, pretrained, $projection)?;
            let loader = VisionSampleLoader::new(
                &dataset,
                &dataset.train_images,
                VisionDatasetSplit::Train,
            )?;
            run_task(
                model,
                trainer,
                DetectionBatchSource::new(
                    &config,
                    &dataset.train_images,
                    &device,
                    epoch,
                    loader.clone(),
                    true,
                )?,
                |epoch| {
                    DetectionBatchSource::new(
                        &config,
                        &dataset.train_images,
                        &device,
                        epoch,
                        loader.clone(),
                        true,
                    )
                },
                |model| {
                    validate_detection_loaded(
                        model,
                        DetectionBatchSource::validation(&config, &dataset, &validation_device, 0)?,
                        model_id,
                        &config.validation,
                    )
                },
                RunTaskOptions {
                    dry_run: request.dry_run,
                    probe_only,
                    resume,
                    device: &device,
                },
            )
        }};
    }
    macro_rules! run_segment {
        ($config:expr, $projection:expr) => {{
            let model = initialize_training_model(
                |nc| $config.init_with_classes(nc, &device),
                class_names,
                pretrained,
                $projection,
            )?;
            let probe_images = if probe_only {
                let loader = VisionSampleLoader::new(
                    &dataset,
                    &dataset.train_images,
                    VisionDatasetSplit::Train,
                )?;
                Some(loader.images_by_target_density(&dataset.train_images)?)
            } else {
                None
            };
            let training_images = probe_images.as_deref().unwrap_or(&dataset.train_images);
            let loader =
                VisionSampleLoader::new(&dataset, training_images, VisionDatasetSplit::Train)?;
            run_task(
                model,
                trainer,
                SegmentationBatchSource::new(
                    &config,
                    training_images,
                    &device,
                    epoch,
                    loader.clone(),
                    true,
                    !probe_only,
                )?,
                |epoch| {
                    SegmentationBatchSource::new(
                        &config,
                        training_images,
                        &device,
                        epoch,
                        loader.clone(),
                        true,
                        !probe_only,
                    )
                },
                |model| {
                    validate_segmentation_loaded(
                        model,
                        SegmentationBatchSource::new(
                            &config,
                            &dataset.val_images,
                            &validation_device,
                            0,
                            VisionSampleLoader::new(
                                &dataset,
                                &dataset.val_images,
                                VisionDatasetSplit::Validation,
                            )?,
                            false,
                            true,
                        )?,
                        model_id,
                        &config.validation,
                    )
                },
                RunTaskOptions {
                    dry_run: request.dry_run,
                    probe_only,
                    resume,
                    device: &device,
                },
            )
        }};
    }
    macro_rules! run_point {
        ($config:expr $(, $policy:expr)?) => {{
            let stride = config.model.point_stride.unwrap_or_default();
            let mut model = $config.init_with_stride(stride, &device)$(.tune($policy))?;
            if let Some((store, _)) = pretrained {
                if point_variant.is_some() || source_stride.unwrap_or_default() != stride {
                    eprintln!(
                        "Transferring the pretrained body and initializing a new stride-{} point head.",
                        stride.pixels()
                    );
                    load_point_body(&mut model, store)?;
                } else {
                    model = crate::load_burnpack(model, store)?;
                }
            }
            let batches =
                |epoch| PointBatchSource::new(&config, &dataset.train_images, &device, epoch);
            run_task(
                model,
                trainer,
                batches(epoch),
                |epoch| Ok(batches(epoch)),
                |model| validate_point_loaded(model, &dataset, &config, &validation_device, None),
                RunTaskOptions {
                    dry_run: request.dry_run,
                    probe_only,
                    resume,
                    device: &device,
                },
            )
        }};
    }
    let run = match model_id {
        ModelId::DinoEmbeddings(_) => {
            return Err("DINOv3 embeddings are inference-only".into());
        }
        ModelId::DinoPoints(scale) => run_point!(
            crate::models::dinov3::DinoPointConfig(scale),
            config.model.train_backbone.unwrap_or_default()
        ),
        ModelId::Yolo26NPoint => run_point!(Yolo26NPointConfig),
        ModelId::Yolo26SPoint => run_point!(Yolo26SPointConfig),
        ModelId::Yolo26MPoint => run_point!(Yolo26MPointConfig),
        ModelId::Yolo26LPoint => run_point!(Yolo26LPointConfig),
        ModelId::Yolo26XPoint => run_point!(Yolo26XPointConfig),
        ModelId::EfficientNet(architecture) => run!(architecture),
        ModelId::Yolo11NCls => run!(Yolo11ClsNConfig),
        ModelId::Yolo11SCls => run!(Yolo11ClsSConfig),
        ModelId::Yolo11MCls => run!(Yolo11ClsMConfig),
        ModelId::Yolo11LCls => run!(Yolo11ClsLConfig),
        ModelId::Yolo11XCls => run!(Yolo11ClsXConfig),
        ModelId::Yolo26NCls => run!(Yolo26ClsNConfig),
        ModelId::Yolo26SCls => run!(Yolo26ClsSConfig),
        ModelId::Yolo26MCls => run!(Yolo26ClsMConfig),
        ModelId::Yolo26LCls => run!(Yolo26ClsLConfig),
        ModelId::Yolo26XCls => run!(Yolo26ClsXConfig),
        ModelId::Yolov8NCls => run!(Yolov8ClsNConfig),
        ModelId::Yolov8SCls => run!(Yolov8ClsSConfig),
        ModelId::Yolov8MCls => run!(Yolov8ClsMConfig),
        ModelId::Yolov8LCls => run!(Yolov8ClsLConfig),
        ModelId::Yolov8XCls => run!(Yolov8ClsXConfig),
        ModelId::YoloxNano
        | ModelId::YoloxTiny
        | ModelId::YoloxS
        | ModelId::YoloxM
        | ModelId::YoloxL
        | ModelId::YoloxX => {
            let build = crate::yolox_constructor(model_id);
            run_detect!(|nc| build(nc, &device), ReplacedProjection::Yolox)
        }
        ModelId::Yolov3TinyU => run_detect!(
            |nc| Yolov3TinyConfig.init_with_classes(nc, &device),
            ReplacedProjection::Yolov3
        ),
        ModelId::Yolov10N => run_detect!(
            |nc| Yolov10NConfig.init_with_classes(nc, &device),
            ReplacedProjection::Detector
        ),
        ModelId::Yolov10S => run_detect!(
            |nc| Yolov10SConfig.init_with_classes(nc, &device),
            ReplacedProjection::Detector
        ),
        ModelId::Yolov10M => run_detect!(
            |nc| Yolov10MConfig.init_with_classes(nc, &device),
            ReplacedProjection::Detector
        ),
        ModelId::Yolov10B => run_detect!(
            |nc| Yolov10BConfig.init_with_classes(nc, &device),
            ReplacedProjection::Detector
        ),
        ModelId::Yolov10L => run_detect!(
            |nc| Yolov10LConfig.init_with_classes(nc, &device),
            ReplacedProjection::Detector
        ),
        ModelId::Yolov10X => run_detect!(
            |nc| Yolov10XConfig.init_with_classes(nc, &device),
            ReplacedProjection::Detector
        ),
        ModelId::Yolo11N => run_detect!(
            |nc| crate::models::yolo11::Yolo11NConfig.init_with_classes(nc, &device),
            ReplacedProjection::Detector
        ),
        ModelId::Yolo11S => run_detect!(
            |nc| crate::models::yolo11::Yolo11SConfig.init_with_classes(nc, &device),
            ReplacedProjection::Detector
        ),
        ModelId::Yolo11M => run_detect!(
            |nc| crate::models::yolo11::Yolo11MConfig.init_with_classes(nc, &device),
            ReplacedProjection::Detector
        ),
        ModelId::Yolo11L => run_detect!(
            |nc| crate::models::yolo11::Yolo11LConfig.init_with_classes(nc, &device),
            ReplacedProjection::Detector
        ),
        ModelId::Yolo11X => run_detect!(
            |nc| crate::models::yolo11::Yolo11XConfig.init_with_classes(nc, &device),
            ReplacedProjection::Detector
        ),
        ModelId::Yolo26N => run_detect!(
            |nc| Yolo26NConfig.init_with_classes(nc, &device),
            ReplacedProjection::Detector
        ),
        ModelId::Yolo26S => run_detect!(
            |nc| Yolo26SConfig.init_with_classes(nc, &device),
            ReplacedProjection::Detector
        ),
        ModelId::Yolo26M => run_detect!(
            |nc| Yolo26MConfig.init_with_classes(nc, &device),
            ReplacedProjection::Detector
        ),
        ModelId::Yolo26L => run_detect!(
            |nc| Yolo26LConfig.init_with_classes(nc, &device),
            ReplacedProjection::Detector
        ),
        ModelId::Yolo26X => run_detect!(
            |nc| Yolo26XConfig.init_with_classes(nc, &device),
            ReplacedProjection::Detector
        ),
        ModelId::Yolov8N => run_detect!(
            |nc| Yolov8NConfig.init_with_classes(nc, &device),
            ReplacedProjection::Detector
        ),
        ModelId::Yolov8S => run_detect!(
            |nc| Yolov8SConfig.init_with_classes(nc, &device),
            ReplacedProjection::Detector
        ),
        ModelId::Yolov8M => run_detect!(
            |nc| Yolov8MConfig.init_with_classes(nc, &device),
            ReplacedProjection::Detector
        ),
        ModelId::Yolov8L => run_detect!(
            |nc| Yolov8LConfig.init_with_classes(nc, &device),
            ReplacedProjection::Detector
        ),
        ModelId::Yolov8X => run_detect!(
            |nc| Yolov8XConfig.init_with_classes(nc, &device),
            ReplacedProjection::Detector
        ),
        ModelId::Yolo12N => run_detect!(
            |nc| Yolo12NConfig.init_with_classes(nc, &device),
            ReplacedProjection::Detector
        ),
        ModelId::Yolo12S => run_detect!(
            |nc| Yolo12SConfig.init_with_classes(nc, &device),
            ReplacedProjection::Detector
        ),
        ModelId::Yolo12M => run_detect!(
            |nc| Yolo12MConfig.init_with_classes(nc, &device),
            ReplacedProjection::Detector
        ),
        ModelId::Yolo12L => run_detect!(
            |nc| Yolo12LConfig.init_with_classes(nc, &device),
            ReplacedProjection::Detector
        ),
        ModelId::Yolo12X => run_detect!(
            |nc| Yolo12XConfig.init_with_classes(nc, &device),
            ReplacedProjection::Detector
        ),
        ModelId::Yolo11NSeg => run_segment!(
            crate::models::yolo11::Yolo11SegNConfig,
            ReplacedProjection::Detector
        ),
        ModelId::Yolo11SSeg => run_segment!(
            crate::models::yolo11::Yolo11SegSConfig,
            ReplacedProjection::Detector
        ),
        ModelId::Yolo11MSeg => run_segment!(
            crate::models::yolo11::Yolo11SegMConfig,
            ReplacedProjection::Detector
        ),
        ModelId::Yolo11LSeg => run_segment!(
            crate::models::yolo11::Yolo11SegLConfig,
            ReplacedProjection::Detector
        ),
        ModelId::Yolo11XSeg => run_segment!(
            crate::models::yolo11::Yolo11SegXConfig,
            ReplacedProjection::Detector
        ),
        ModelId::Yolov8NSeg => run_segment!(Yolov8SegNConfig, ReplacedProjection::Detector),
        ModelId::Yolov8SSeg => run_segment!(Yolov8SegSConfig, ReplacedProjection::Detector),
        ModelId::Yolov8MSeg => run_segment!(Yolov8SegMConfig, ReplacedProjection::Detector),
        ModelId::Yolov8LSeg => run_segment!(Yolov8SegLConfig, ReplacedProjection::Detector),
        ModelId::Yolov8XSeg => run_segment!(Yolov8SegXConfig, ReplacedProjection::Detector),
        ModelId::Yolo26NSeg => run_segment!(
            crate::models::yolo26::Yolo26SegNConfig,
            ReplacedProjection::Yolo26Segment
        ),
        ModelId::Yolo26SSeg => run_segment!(
            crate::models::yolo26::Yolo26SegSConfig,
            ReplacedProjection::Yolo26Segment
        ),
        ModelId::Yolo26MSeg => run_segment!(
            crate::models::yolo26::Yolo26SegMConfig,
            ReplacedProjection::Yolo26Segment
        ),
        ModelId::Yolo26LSeg => run_segment!(
            crate::models::yolo26::Yolo26SegLConfig,
            ReplacedProjection::Yolo26Segment
        ),
        ModelId::Yolo26XSeg => run_segment!(
            crate::models::yolo26::Yolo26SegXConfig,
            ReplacedProjection::Yolo26Segment
        ),
        // Unreachable: train_inner rejects semantic models before dispatch. The arms exist
        // so an accidental removal of that gate fails closed instead of training a wrong loss.
        ModelId::Yolo26NSem
        | ModelId::Yolo26SSem
        | ModelId::Yolo26MSem
        | ModelId::Yolo26LSem
        | ModelId::Yolo26XSem => {
            return Err(
                "semantic segmentation models are inference-only; native training is not supported"
                    .into(),
            );
        }
        // Unreachable for the same reason: depth estimation is inference-only.
        ModelId::Yolo26NDepth
        | ModelId::Yolo26SDepth
        | ModelId::Yolo26MDepth
        | ModelId::Yolo26LDepth
        | ModelId::Yolo26XDepth => {
            return Err(
                "depth estimation models are inference-only; native training is not supported"
                    .into(),
            );
        }
    }?;
    if !request.dry_run && !probe_only && request.export_artifacts {
        export_run_artifacts(&run)?;
    }
    if !request.dry_run && !probe_only {
        write_run_summary(&run)?;
    }
    Ok(run)
}

fn write_run_summary(run: &std::path::Path) -> Result<(), Box<dyn Error + Send + Sync>> {
    let best = crate::training::checkpoint::load(run.join("checkpoints/best"))?;
    let last = crate::training::checkpoint::load(run.join("checkpoints/last"))?;
    let summary = serde_json::json!({
        "format": "montgomery-training-summary-v1",
        "epochs_completed": last.state.epoch,
        "best_epoch": best.state.best_epoch,
        "best_fitness": best.state.best_fitness,
        "results": "results.csv",
        "plot": "results.svg",
        "best_checkpoint": "checkpoints/best",
        "last_checkpoint": "checkpoints/last",
        "best_weights": run.join("exports/best.bpk").exists().then_some("exports/best.bpk"),
        "last_weights": run.join("exports/last.bpk").exists().then_some("exports/last.bpk"),
    });
    std::fs::write(
        run.join("summary.json"),
        serde_json::to_vec_pretty(&summary)?,
    )?;
    Ok(())
}

fn export_run_artifacts(run: &std::path::Path) -> Result<(), Box<dyn Error + Send + Sync>> {
    let exports = run.join("exports");
    let best_manifest = crate::training::checkpoint::load(run.join("checkpoints/best"))?;
    let last_manifest = crate::training::checkpoint::load(run.join("checkpoints/last"))?;
    let shared_ema = best_manifest
        .payloads
        .get("ema.bin")
        .is_some_and(|hash| last_manifest.payloads.get("ema.bin") == Some(hash));
    for name in ["best", "last"] {
        let output = exports.join(format!("{name}.bpk"));
        let temporary = exports.join(format!(".{name}.tmp-{}.bpk", std::process::id()));
        if temporary.exists() {
            std::fs::remove_file(&temporary)?;
        }
        if name == "last" && shared_ema {
            let best = exports.join("best.bpk");
            if std::fs::hard_link(&best, &temporary).is_err() {
                std::fs::copy(best, &temporary)?;
            }
        } else {
            export_inner(run.join("checkpoints").join(name), temporary.clone())?;
        }
        let previous = exports.join(format!(".{name}.bpk.previous-{}", std::process::id()));
        if previous.exists() {
            std::fs::remove_file(&previous)?;
        }
        if output.exists() {
            std::fs::rename(&output, &previous)?;
        }
        if let Err(error) = std::fs::rename(&temporary, &output) {
            if previous.exists() {
                let _ = std::fs::rename(&previous, &output);
            }
            return Err(error.into());
        }
        if previous.exists() {
            std::fs::remove_file(previous)?;
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct RunTaskOptions<'a> {
    dry_run: bool,
    probe_only: bool,
    resume: Option<&'a PathBuf>,
    device: &'a burn::tensor::Device,
}

fn run_task<M, B, F, S, V>(
    model: M,
    trainer: Trainer,
    mut batches: S,
    rebuild_batches: F,
    validator: V,
    options: RunTaskOptions<'_>,
) -> Result<PathBuf, Box<dyn Error + Send + Sync>>
where
    M: TrainableTask + Clone,
    F: FnMut(u64) -> Result<S, Box<dyn Error + Send + Sync>>,
    B: BatchLoss<M>,
    S: PrepareBatch<B>,
    V: FnMut(M) -> Result<ValidationSummary, Box<dyn Error + Send + Sync>>,
{
    if options.dry_run {
        let batch = batches
            .next_batch()?
            .ok_or("dry-run batch source produced no batches")?;
        let output = batch.loss(
            &model,
            crate::training::engine::LossContext::from_state(
                &trainer.state,
                &mut Default::default(),
            ),
        )?;
        let deferred_finite = !output.has_deferred_total()
            || crate::training::loss::common::scalar_value(output.total.clone()).is_finite();
        if !output.finite || !deferred_finite {
            return Err("dry-run loss is non-finite".into());
        }
        let gradients = burn::optim::GradientsParams::from_grads(output.total.backward(), &model);
        if gradients.is_empty() {
            return Err("dry-run produced no gradients".into());
        }
        return Ok(trainer.run.root);
    }
    let gradient_clip = trainer.config.gradient_clip as f32;
    let momentum = trainer.config.momentum;
    let weight_decay = trainer.config.weight_decay as f32;
    match trainer.config.optimizer {
        OptimizerKind::AdamW => {
            let optimizer = (
                crate::training::optimizer::training_adamw(weight_decay, gradient_clip),
                false,
            );
            if options.probe_only {
                probe_task_with_optimizer(
                    model,
                    trainer,
                    batches,
                    rebuild_batches,
                    options,
                    optimizer,
                )
            } else {
                run_task_with_optimizer(
                    model,
                    trainer,
                    batches,
                    rebuild_batches,
                    options,
                    validator,
                    optimizer,
                )
            }
        }
        OptimizerKind::Sgd => {
            let optimizer = (
                SgdConfig::new()
                    .with_momentum(Some(
                        MomentumConfig::new()
                            .with_momentum(momentum)
                            .with_dampening(0.0)
                            .with_nesterov(true),
                    ))
                    .with_gradient_clipping(Some(
                        burn::grad_clipping::GradientClippingConfig::Norm(gradient_clip),
                    ))
                    .init(),
                true,
            );
            if options.probe_only {
                probe_task_with_optimizer(
                    model,
                    trainer,
                    batches,
                    rebuild_batches,
                    options,
                    optimizer,
                )
            } else {
                run_task_with_optimizer(
                    model,
                    trainer,
                    batches,
                    rebuild_batches,
                    options,
                    validator,
                    optimizer,
                )
            }
        }
    }
}

fn probe_task_with_optimizer<M, B, F, S>(
    mut model: M,
    mut trainer: Trainer,
    mut batches: S,
    mut rebuild_batches: F,
    options: RunTaskOptions<'_>,
    optimizer: (burn::optim::ModuleOptimizer, bool),
) -> Result<PathBuf, Box<dyn Error + Send + Sync>>
where
    M: TrainableTask + Clone,
    F: FnMut(u64) -> Result<S, Box<dyn Error + Send + Sync>>,
    B: BatchLoss<M>,
    S: PrepareBatch<B>,
{
    let (mut optimizer, external_weight_decay) = optimizer;
    let mut ema_model = crate::training::ema::init_model(&model);
    let mut ema_state = crate::training::ema::EmaState::new(0.9999)?;
    ema_state.updates = trainer.state.ema_updates;
    if let Some(path) = options.resume {
        model = model.load_record(decode_record(
            std::fs::read(path.join("model.bin"))?,
            options.device,
        )?);
        optimizer = optimizer.load_record(decode_record(
            std::fs::read(path.join("optimizer.bin"))?,
            options.device,
        )?);
        ema_model = ema_model.load_record(decode_record(
            std::fs::read(path.join("ema.bin"))?,
            options.device,
        )?);
    }

    let frozen = model.frozen_parameters().into_iter().collect();
    let mut probe_step = |model, optimizer, trainer: &mut Trainer, batches: &mut S| {
        with_prefetch(
            batches,
            options.device,
            Some(trainer.config.accumulation),
            |source| {
                trainer.train_batches(
                    model,
                    optimizer,
                    source,
                    external_weight_decay,
                    |current, _| {
                        ema_model = crate::training::ema::update_except(
                            ema_model.clone(),
                            current,
                            &mut ema_state,
                            &frozen,
                        )?;
                        Ok(())
                    },
                )
            },
        )
    };
    let (model, optimizer, _) = probe_step(model, optimizer, &mut trainer, &mut batches)?;
    // The second update includes persistent optimizer state in the measured peak.
    let mut next = rebuild_batches(trainer.state.epoch as u64)?;
    let (model, optimizer, _) = probe_step(model, optimizer, &mut trainer, &mut next)?;
    options.device.sync().map_err(|error| error.to_string())?;
    std::hint::black_box((&model, &optimizer, &ema_model));
    Ok(trainer.run.root)
}

fn run_task_with_optimizer<M, B, F, S, V>(
    mut model: M,
    mut trainer: Trainer,
    mut batches: S,
    mut rebuild_batches: F,
    options: RunTaskOptions<'_>,
    mut validator: V,
    optimizer: (burn::optim::ModuleOptimizer, bool),
) -> Result<PathBuf, Box<dyn Error + Send + Sync>>
where
    M: TrainableTask + Clone,
    F: FnMut(u64) -> Result<S, Box<dyn Error + Send + Sync>>,
    B: BatchLoss<M>,
    S: PrepareBatch<B>,
    V: FnMut(M) -> Result<ValidationSummary, Box<dyn Error + Send + Sync>>,
{
    let (mut optimizer, external_weight_decay) = optimizer;
    let profile_training = std::env::var_os("MONTGOMERY_PROFILE_TRAINING").is_some();
    let mut ema_model = crate::training::ema::init_model(&model);
    let mut ema_state = crate::training::ema::EmaState::new(0.9999)?;
    ema_state.updates = trainer.state.ema_updates;
    if let Some(path) = options.resume {
        let model_bytes = std::fs::read(path.join("model.bin"))?;
        let optimizer_bytes = std::fs::read(path.join("optimizer.bin"))?;
        model = model.load_record(decode_record(model_bytes, options.device)?);
        optimizer = optimizer.load_record(decode_record(optimizer_bytes, options.device)?);
        let ema_bytes = std::fs::read(path.join("ema.bin"))?;
        ema_model = ema_model.load_record(decode_record(ema_bytes, options.device)?);
    }
    let frozen = model.frozen_parameters().into_iter().collect();
    let mut pending_checkpoint: Option<PendingCheckpoint> = None;
    while trainer.state.epoch < trainer.config.epochs {
        if matches!(trainer.config.model.architecture, ModelId::EfficientNet(_)) {
            // Restart the dropout/stochastic-depth stream at each resumable epoch boundary.
            let seed = crate::training::data::loader::derived_seed(
                trainer.state.global_seed,
                trainer.state.epoch as u64,
                "dropout",
                0,
                0,
            );
            options
                .device
                .seed(u64::from_le_bytes(seed[..8].try_into().unwrap()));
        }
        let result = with_prefetch(&mut batches, options.device, None, |prefetched| {
            trainer.train_batches(
                model,
                optimizer,
                prefetched,
                external_weight_decay,
                |current, _step| {
                    ema_model = crate::training::ema::update_except(
                        ema_model.clone(),
                        current,
                        &mut ema_state,
                        &frozen,
                    )?;
                    Ok(())
                },
            )
        });
        if let Some(pending) = pending_checkpoint.take() {
            pending.finish()?;
        }
        let result = result?;
        model = result.0;
        optimizer = result.1;
        trainer.state.ema_updates = ema_state.updates;
        let validation_due = trainer.config.validation_enabled
            && (trainer
                .state
                .epoch
                .is_multiple_of(trainer.config.validation_interval)
                || trainer.state.epoch == trainer.config.epochs);
        let validation = if validation_due {
            Some(validator(ema_model.valid())?)
        } else {
            None
        };
        if let Some(summary) = &validation {
            trainer
                .run
                .append_validation(trainer.state.epoch, summary)?;
        }
        let candidate_fitness = validation.as_ref().map(validation_fitness).or_else(|| {
            (!trainer.config.validation_enabled && trainer.state.epoch == trainer.config.epochs)
                .then_some(-f64::from(result.2.mean_loss))
        });
        let improved =
            candidate_fitness.is_some_and(|fitness| trainer.state.observe_fitness(fitness));
        let box_metrics = validation
            .as_ref()
            .and_then(|summary| summary.box_metrics.as_ref());
        let mask_metrics = validation
            .as_ref()
            .and_then(|summary| summary.mask_metrics.as_ref());
        trainer.run.append_results(&ResultsRow {
            epoch: trainer.state.epoch,
            train_loss: result.2.mean_loss,
            train_components: result.2.mean_components.clone(),
            box_precision: box_metrics.map(|metrics| metrics.precision),
            box_recall: box_metrics.map(|metrics| metrics.recall),
            box_map50: box_metrics.map(|metrics| metrics.map_50),
            box_map50_95: box_metrics.map(|metrics| metrics.map_50_95),
            mask_precision: mask_metrics.map(|metrics| metrics.precision),
            mask_recall: mask_metrics.map(|metrics| metrics.recall),
            mask_map50: mask_metrics.map(|metrics| metrics.map_50),
            mask_map50_95: mask_metrics.map(|metrics| metrics.map_50_95),
            top1_accuracy: validation
                .as_ref()
                .and_then(|summary| summary.top1_accuracy),
            top5_accuracy: validation
                .as_ref()
                .and_then(|summary| summary.top5_accuracy),
            val_loss: validation.as_ref().and_then(|summary| summary.mean_loss),
            fitness: candidate_fitness,
            learning_rate: trainer.scheduler.current_lr(),
        })?;
        let stopping = validation.is_some()
            && trainer.config.patience > 0
            && trainer.state.patience_counter >= trainer.config.patience;
        let checkpoint_due = improved
            || stopping
            || trainer.state.epoch == trainer.config.epochs
            || trainer
                .state
                .epoch
                .is_multiple_of(trainer.config.checkpoint_interval);
        if checkpoint_due {
            let checkpoint_started = Instant::now();
            let model_record = model.clone().into_record();
            let ema_record = ema_model.clone().into_record();
            let optimizer_record = optimizer.to_record();
            // `into_record` and `to_record` already read every tensor back to the host. Model,
            // EMA, and optimizer records are independent snapshots, so their Burnpack encoding
            // runs in parallel.
            let (model_bytes, ema_bytes, optimizer_bytes) =
                std::thread::scope(|scope| -> Result<_, Box<dyn Error + Send + Sync>> {
                    let model = scope.spawn(move || encode_record(model_record));
                    let ema = scope.spawn(move || encode_record(ema_record));
                    let optimizer = scope.spawn(move || encode_record(optimizer_record));
                    let model_bytes = model
                        .join()
                        .map_err(|_| "model checkpoint encoder panicked")??;
                    let ema_bytes = ema
                        .join()
                        .map_err(|_| "EMA checkpoint encoder panicked")??;
                    let optimizer_bytes = optimizer
                        .join()
                        .map_err(|_| "optimizer checkpoint encoder panicked")??;
                    Ok((model_bytes, ema_bytes, optimizer_bytes))
                })?;
            let encoded_at = Instant::now();
            let manifest = CheckpointManifest::new(
                trainer.config.clone(),
                trainer.state.clone(),
                trainer.scheduler.clone(),
            );
            let payload_sizes = [model_bytes.len(), ema_bytes.len(), optimizer_bytes.len()];
            pending_checkpoint = Some(spawn_epoch_publication(
                trainer.run.checkpoints.clone(),
                trainer.state.epoch,
                manifest,
                vec![
                    ("model.bin", model_bytes),
                    ("ema.bin", ema_bytes),
                    ("optimizer.bin", optimizer_bytes),
                ],
                improved,
            ));
            if profile_training {
                eprintln!(
                    "checkpoint-profile epoch={} encode_ms={:.3} publication=async model_mb={:.2} ema_mb={:.2} optimizer_mb={:.2}",
                    trainer.state.epoch,
                    encoded_at.duration_since(checkpoint_started).as_secs_f64() * 1_000.0,
                    payload_sizes[0] as f64 / (1024.0 * 1024.0),
                    payload_sizes[1] as f64 / (1024.0 * 1024.0),
                    payload_sizes[2] as f64 / (1024.0 * 1024.0),
                );
            }
        } else if profile_training {
            eprintln!("checkpoint-profile epoch={} skipped", trainer.state.epoch);
        }
        if let Some(validation) = &validation {
            eprintln!(
                "epoch {}: loss {:.6}, fitness {:.6}",
                trainer.state.epoch,
                result.2.mean_loss,
                validation_fitness(validation),
            );
        } else {
            eprintln!(
                "epoch {}: loss {:.6}",
                trainer.state.epoch, result.2.mean_loss
            );
        }
        if stopping {
            eprintln!(
                "early stopping after {} validation epochs without improvement",
                trainer.state.patience_counter
            );
            break;
        }
        if trainer.state.epoch < trainer.config.epochs {
            batches = rebuild_batches(trainer.state.epoch as u64)?;
            if batches.batch_count() == 0 {
                return Err("rebuilt epoch contains no batches".into());
            }
        }
    }
    if let Some(pending) = pending_checkpoint {
        pending.finish()?;
    }
    Ok(trainer.run.root)
}

fn validation_fitness(summary: &ValidationSummary) -> f64 {
    if let Some(m) = &summary.point_metrics {
        return f64::from(m.f1);
    }
    if let Some(top1) = summary.top1_accuracy {
        return f64::from(top1);
    }
    match (&summary.box_metrics, &summary.mask_metrics) {
        (Some(box_metrics), Some(mask_metrics)) => {
            f64::from((box_metrics.map_50_95 + mask_metrics.map_50_95) * 0.5)
        }
        (Some(box_metrics), None) => f64::from(box_metrics.map_50_95),
        _ => summary
            .mean_loss
            .map_or(f64::NEG_INFINITY, |loss| -f64::from(loss)),
    }
}

fn load_classification_image(
    config: &TrainingConfig,
    labels: &crate::dataset::manifest::ClassificationLabels<'_>,
    path: &std::path::Path,
    use_inference_crop: bool,
) -> Result<(ByteImage, u32, ImageMeta), Box<dyn Error + Send + Sync>> {
    let class_id = labels.class_id(path).ok_or_else(|| {
        format!(
            "image has no class folder matching YAML names: {}",
            path.display()
        )
    })?;
    let decoded = image::open(path)?;
    let source_size = [decoded.width(), decoded.height()];
    let rgb = if use_inference_crop {
        crate::data::classify_transform(
            &decoded,
            config.model.input_size[0],
            config.model.architecture,
        )
    } else {
        decoded
    }
    .into_rgb8();
    let image = ByteImage::new(
        rgb.width() as usize,
        rgb.height() as usize,
        3,
        ColorOrder::Rgb,
        rgb.into_raw(),
    )?;
    let metadata = ImageMeta {
        image_id: path.to_string_lossy().into_owned(),
        source_size,
        canvas_size: [
            config.model.input_size[1] as u32,
            config.model.input_size[0] as u32,
        ],
        scale: [1.0, 1.0],
        pad: [0.0, 0.0],
        crowd: Vec::new(),
    };
    Ok((image, class_id as u32, metadata))
}

fn prepare_yolox_validation_sample(
    sample: crate::training::data::VisionSample,
    size: usize,
    slot: &mut [u8],
) -> Result<(FormattedDetectionSample<()>, ImageMeta), Box<dyn Error + Send + Sync>> {
    let crowd = sample.targets.iter().map(|target| target.crowd).collect();
    let mut prepared = crate::data::LetterboxedImage::yolox(&sample.image, size);
    let (scale, pad_x, pad_y) = prepared.letterbox_geometry();
    let rgb = prepared.take_image().into_rgb8();
    ByteImage::new(size, size, 3, ColorOrder::Rgb, rgb.into_raw())?.write_chw(false, slot)?;
    let mut classes = Vec::with_capacity(sample.targets.len());
    let mut boxes = Vec::with_capacity(sample.targets.len());
    for target in sample.targets {
        let xmin = target.bbox.xmin * scale + pad_x;
        let ymin = target.bbox.ymin * scale + pad_y;
        let xmax = target.bbox.xmax * scale + pad_x;
        let ymax = target.bbox.ymax * scale + pad_y;
        classes.push(u32::try_from(target.class_id)?);
        boxes.push([
            (xmin + xmax) * 0.5 / size as f32,
            (ymin + ymax) * 0.5 / size as f32,
            (xmax - xmin) / size as f32,
            (ymax - ymin) / size as f32,
        ]);
    }
    Ok((
        FormattedDetectionSample {
            image_chw_u8: (),
            image_shape: [3, size, size],
            classes,
            boxes_xywh_normalized: boxes,
            masks: None,
            geometry: crate::data::augmentation::GeometryMetadata {
                original_shape: [
                    sample.source_size[1] as usize,
                    sample.source_size[0] as usize,
                ],
                current_shape: [size, size],
                ratio: [scale, scale],
                pad: [pad_x, pad_y],
                reversible: true,
            },
        },
        ImageMeta {
            image_id: sample.image_id,
            source_size: sample.source_size,
            canvas_size: [size as u32; 2],
            scale: [scale, scale],
            pad: [pad_x, pad_y],
            crowd,
        },
    ))
}

pub fn inspect_checkpoint(
    path: PathBuf,
) -> Result<CheckpointManifest, Box<dyn Error + Send + Sync>> {
    Ok(crate::training::checkpoint::load(path)?)
}

#[derive(Debug, Clone, Serialize)]
pub struct ValidationSummary {
    pub model: ModelId,
    pub split: String,
    pub images: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mean_loss: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top1_accuracy: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub top5_accuracy: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub box_metrics: Option<crate::training::metrics::detection::DetectionMetrics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mask_metrics: Option<crate::training::metrics::segmentation::SegmentationMetrics>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub point_metrics: Option<crate::training::metrics::point::PointMetrics>,
}

/// Choose the saved EMA checkpoint or inference artifact for standalone validation.
pub enum ValidationSource {
    Checkpoint(PathBuf),
    Burnpack { model: PathBuf, data: PathBuf },
}

pub fn validate(checkpoint: PathBuf) -> crate::Result<ValidationSummary> {
    validate_with_options(
        ValidationSource::Checkpoint(checkpoint),
        ValidationOptions::default(),
    )
}

/// Validate a native inference Burnpack against the validation split in a dataset manifest.
pub fn validate_burnpack(model: PathBuf, data: PathBuf) -> crate::Result<ValidationSummary> {
    validate_with_options(
        ValidationSource::Burnpack { model, data },
        ValidationOptions::default(),
    )
}

/// Optional settings for standalone validation. Pixel distances refer to the source image.
#[derive(Debug, Default, Clone, Copy)]
pub struct ValidationOptions {
    pub confidence: Option<f32>,
    pub point_radius: Option<f32>,
    pub tiling: Option<crate::PointTiling>,
}

/// Evaluate a checkpoint or Burnpack with the supplied settings.
pub fn validate_with_options(
    source: ValidationSource,
    options: ValidationOptions,
) -> crate::Result<ValidationSummary> {
    let worker = std::thread::Builder::new()
        .name("montgomery-validation".into())
        .stack_size(64 * 1024 * 1024)
        .spawn(move || {
            let (mut config, weights, epoch) = match source {
                ValidationSource::Checkpoint(checkpoint) => {
                    let manifest = crate::training::checkpoint::load(&checkpoint)?;
                    let bytes = std::fs::read(checkpoint.join("ema.bin"))
                        .or_else(|_| std::fs::read(checkpoint.join("model.bin")))?;
                    (
                        manifest.config,
                        ValidationWeights::Checkpoint(bytes),
                        manifest.state.epoch as u64,
                    )
                }
                ValidationSource::Burnpack { model, data } => {
                    let config = burnpack_validation_config(&model, data)?;
                    (config, ValidationWeights::Burnpack(model), 0)
                }
            };
            if let Some(value) = options.confidence {
                config.validation.confidence = value;
            }
            if options.point_radius.is_some() {
                config.validation.point_radius = options.point_radius;
            }
            config.validate_thresholds()?;
            let dataset = DatasetManifest::load(&config.data)?;
            validate_resolved(config, dataset, epoch, weights, options.tiling)
        })?;
    worker.join().map_err(|_| {
        Box::<dyn Error + Send + Sync>::from("native validation worker thread panicked")
    })?
}

enum ValidationWeights {
    Checkpoint(Vec<u8>),
    Burnpack(PathBuf),
}

fn load_validation_model<M>(
    model: M,
    weights: ValidationWeights,
    device: &burn::tensor::Device,
) -> Result<M, Box<dyn Error + Send + Sync>>
where
    M: Module,
{
    match weights {
        ValidationWeights::Checkpoint(bytes) => {
            Ok(model.load_record(decode_record(bytes, device)?))
        }
        ValidationWeights::Burnpack(path) => {
            crate::load_burnpack(model, burn_store::BurnpackStore::from_file(path))
        }
    }
}

fn burnpack_validation_config(
    model: &std::path::Path,
    data: PathBuf,
) -> crate::Result<TrainingConfig> {
    let model_id = ModelId::from_burnpack(model)?;
    let metadata = crate::artifact_metadata(model)?;
    let class_names = metadata
        .class_names
        .unwrap_or_else(|| crate::catalog_class_names(model_id));
    let input_size = metadata
        .input_size
        .unwrap_or_else(|| model_id.default_input_size());
    let mut spec = ModelSpec::new(model_id, class_names, Some([input_size, input_size]))?;
    spec.point_stride = metadata.point_stride.or(spec.point_stride);
    spec.validate()?;
    Ok(TrainingConfig::yolox(spec, data, PathBuf::from("runs")))
}

fn validate_dataset_task(
    task: crate::training::TaskKind,
    format: DatasetFormat,
) -> crate::Result<()> {
    if (task == crate::training::TaskKind::PointDetect) != (format == DatasetFormat::PointDetect) {
        return Err("point models require a point-detect manifest with XY labels".into());
    }
    if (task == crate::training::TaskKind::Classify)
        != (format == DatasetFormat::ClassificationFolders)
    {
        return Err("classification models require classification folders; detector models require YOLO/COCO annotations".into());
    }
    Ok(())
}

fn validate_resolved(
    config: TrainingConfig,
    dataset: crate::training::data::ResolvedDataset,
    epoch: u64,
    weights: ValidationWeights,
    tiling: Option<crate::PointTiling>,
) -> Result<ValidationSummary, Box<dyn Error + Send + Sync>> {
    if tiling.is_some() && config.model.task != crate::training::TaskKind::PointDetect {
        return Err("tiled validation requires a point-detection model".into());
    }
    if dataset.class_names != config.model.class_names {
        return Err("validation dataset class table differs from model metadata".into());
    }
    validate_dataset_task(config.model.task, dataset.format)?;
    if dataset.val_images.is_empty() {
        return Err("dataset manifest has no validation images".into());
    }
    let (device, adapter) = crate::default_wgpu_device();
    eprintln!("Validation adapter: {adapter}");
    let classes = config.model.num_classes;
    if config.model.task == crate::training::TaskKind::PointDetect {
        macro_rules! validate_point {
            ($config:expr) => {{
                let model = load_validation_model(
                    $config
                        .init_with_stride(config.model.point_stride.unwrap_or_default(), &device),
                    weights,
                    &device,
                )?;
                validate_point_loaded(model, &dataset, &config, &device, tiling)
            }};
        }
        return match config.model.architecture {
            ModelId::DinoPoints(scale) => {
                validate_point!(crate::models::dinov3::DinoPointConfig(scale))
            }
            ModelId::Yolo26NPoint => validate_point!(Yolo26NPointConfig),
            ModelId::Yolo26SPoint => validate_point!(Yolo26SPointConfig),
            ModelId::Yolo26MPoint => validate_point!(Yolo26MPointConfig),
            ModelId::Yolo26LPoint => validate_point!(Yolo26LPointConfig),
            ModelId::Yolo26XPoint => validate_point!(Yolo26XPointConfig),
            _ => Err("unsupported point architecture".into()),
        };
    }
    if config.model.task == crate::training::TaskKind::Detect {
        let batches = DetectionBatchSource::validation(&config, &dataset, &device, epoch)?;
        macro_rules! run_detect {
            ($model:expr) => {{
                let model = load_validation_model($model, weights, &device)?;
                validate_detection_loaded(
                    model,
                    batches,
                    config.model.architecture,
                    &config.validation,
                )
            }};
        }
        return match config.model.architecture {
            ModelId::YoloxNano => run_detect!(Yolox::yolox_nano(classes, &device)),
            ModelId::YoloxTiny => run_detect!(Yolox::yolox_tiny(classes, &device)),
            ModelId::YoloxS => run_detect!(Yolox::yolox_s(classes, &device)),
            ModelId::YoloxM => run_detect!(Yolox::yolox_m(classes, &device)),
            ModelId::YoloxL => run_detect!(Yolox::yolox_l(classes, &device)),
            ModelId::YoloxX => run_detect!(Yolox::yolox_x(classes, &device)),
            ModelId::Yolov3TinyU => {
                run_detect!(Yolov3TinyConfig.init_with_classes(classes, &device))
            }
            ModelId::Yolov10N => {
                run_detect!(Yolov10NConfig.init_with_classes(classes, &device))
            }
            ModelId::Yolov10S => {
                run_detect!(Yolov10SConfig.init_with_classes(classes, &device))
            }
            ModelId::Yolov10M => {
                run_detect!(Yolov10MConfig.init_with_classes(classes, &device))
            }
            ModelId::Yolov10B => {
                run_detect!(Yolov10BConfig.init_with_classes(classes, &device))
            }
            ModelId::Yolov10L => {
                run_detect!(Yolov10LConfig.init_with_classes(classes, &device))
            }
            ModelId::Yolov10X => {
                run_detect!(Yolov10XConfig.init_with_classes(classes, &device))
            }
            ModelId::Yolo11N => run_detect!(
                crate::models::yolo11::Yolo11NConfig.init_with_classes(classes, &device)
            ),
            ModelId::Yolo11S => run_detect!(
                crate::models::yolo11::Yolo11SConfig.init_with_classes(classes, &device)
            ),
            ModelId::Yolo11M => run_detect!(
                crate::models::yolo11::Yolo11MConfig.init_with_classes(classes, &device)
            ),
            ModelId::Yolo11L => run_detect!(
                crate::models::yolo11::Yolo11LConfig.init_with_classes(classes, &device)
            ),
            ModelId::Yolo11X => run_detect!(
                crate::models::yolo11::Yolo11XConfig.init_with_classes(classes, &device)
            ),
            ModelId::Yolo26N => run_detect!(Yolo26NConfig.init_with_classes(classes, &device)),
            ModelId::Yolo26S => run_detect!(Yolo26SConfig.init_with_classes(classes, &device)),
            ModelId::Yolo26M => run_detect!(Yolo26MConfig.init_with_classes(classes, &device)),
            ModelId::Yolo26L => run_detect!(Yolo26LConfig.init_with_classes(classes, &device)),
            ModelId::Yolo26X => run_detect!(Yolo26XConfig.init_with_classes(classes, &device)),
            ModelId::Yolov8N => run_detect!(Yolov8NConfig.init_with_classes(classes, &device)),
            ModelId::Yolov8S => run_detect!(Yolov8SConfig.init_with_classes(classes, &device)),
            ModelId::Yolov8M => run_detect!(Yolov8MConfig.init_with_classes(classes, &device)),
            ModelId::Yolov8L => run_detect!(Yolov8LConfig.init_with_classes(classes, &device)),
            ModelId::Yolov8X => run_detect!(Yolov8XConfig.init_with_classes(classes, &device)),
            ModelId::Yolo12N => run_detect!(Yolo12NConfig.init_with_classes(classes, &device)),
            ModelId::Yolo12S => run_detect!(Yolo12SConfig.init_with_classes(classes, &device)),
            ModelId::Yolo12M => run_detect!(Yolo12MConfig.init_with_classes(classes, &device)),
            ModelId::Yolo12L => run_detect!(Yolo12LConfig.init_with_classes(classes, &device)),
            ModelId::Yolo12X => run_detect!(Yolo12XConfig.init_with_classes(classes, &device)),
            _ => Err("model is not a supported detector".into()),
        };
    }
    if config.model.task == crate::training::TaskKind::Segment {
        let batches = SegmentationBatchSource::new(
            &config,
            &dataset.val_images,
            &device,
            epoch,
            VisionSampleLoader::new(
                &dataset,
                &dataset.val_images,
                VisionDatasetSplit::Validation,
            )?,
            false,
            true,
        )?;
        macro_rules! run_segment {
            ($model:expr) => {{
                let model = load_validation_model($model, weights, &device)?;
                validate_segmentation_loaded(
                    model,
                    batches,
                    config.model.architecture,
                    &config.validation,
                )
            }};
        }
        return match config.model.architecture {
            ModelId::Yolo11NSeg => run_segment!(
                crate::models::yolo11::Yolo11SegNConfig.init_with_classes(classes, &device)
            ),
            ModelId::Yolo11SSeg => run_segment!(
                crate::models::yolo11::Yolo11SegSConfig.init_with_classes(classes, &device)
            ),
            ModelId::Yolo11MSeg => run_segment!(
                crate::models::yolo11::Yolo11SegMConfig.init_with_classes(classes, &device)
            ),
            ModelId::Yolo11LSeg => run_segment!(
                crate::models::yolo11::Yolo11SegLConfig.init_with_classes(classes, &device)
            ),
            ModelId::Yolo11XSeg => run_segment!(
                crate::models::yolo11::Yolo11SegXConfig.init_with_classes(classes, &device)
            ),
            ModelId::Yolov8NSeg => {
                run_segment!(Yolov8SegNConfig.init_with_classes(classes, &device))
            }
            ModelId::Yolov8SSeg => {
                run_segment!(Yolov8SegSConfig.init_with_classes(classes, &device))
            }
            ModelId::Yolov8MSeg => {
                run_segment!(Yolov8SegMConfig.init_with_classes(classes, &device))
            }
            ModelId::Yolov8LSeg => {
                run_segment!(Yolov8SegLConfig.init_with_classes(classes, &device))
            }
            ModelId::Yolov8XSeg => {
                run_segment!(Yolov8SegXConfig.init_with_classes(classes, &device))
            }
            ModelId::Yolo26NSeg => run_segment!(
                crate::models::yolo26::Yolo26SegNConfig.init_with_classes(classes, &device)
            ),
            ModelId::Yolo26SSeg => run_segment!(
                crate::models::yolo26::Yolo26SegSConfig.init_with_classes(classes, &device)
            ),
            ModelId::Yolo26MSeg => run_segment!(
                crate::models::yolo26::Yolo26SegMConfig.init_with_classes(classes, &device)
            ),
            ModelId::Yolo26LSeg => run_segment!(
                crate::models::yolo26::Yolo26SegLConfig.init_with_classes(classes, &device)
            ),
            ModelId::Yolo26XSeg => run_segment!(
                crate::models::yolo26::Yolo26SegXConfig.init_with_classes(classes, &device)
            ),
            _ => Err("model is not a supported segmenter".into()),
        };
    }
    if config.model.task != crate::training::TaskKind::Classify {
        return Err("model task is not supported by native validation".into());
    }
    let batches = ClassificationBatchSource::new(
        &config,
        &dataset,
        &dataset.val_images,
        &device,
        epoch,
        false,
    )?;
    macro_rules! run {
        ($config:expr) => {{
            let model = load_validation_model(
                $config.init_with_classes(classes, &device),
                weights,
                &device,
            )?;
            validate_classification_loaded(model, batches, config.model.architecture)
        }};
    }
    match config.model.architecture {
        ModelId::EfficientNet(architecture) => run!(architecture),
        ModelId::Yolo11NCls => run!(Yolo11ClsNConfig),
        ModelId::Yolo11SCls => run!(Yolo11ClsSConfig),
        ModelId::Yolo11MCls => run!(Yolo11ClsMConfig),
        ModelId::Yolo11LCls => run!(Yolo11ClsLConfig),
        ModelId::Yolo11XCls => run!(Yolo11ClsXConfig),
        ModelId::Yolo26NCls => run!(Yolo26ClsNConfig),
        ModelId::Yolo26SCls => run!(Yolo26ClsSConfig),
        ModelId::Yolo26MCls => run!(Yolo26ClsMConfig),
        ModelId::Yolo26LCls => run!(Yolo26ClsLConfig),
        ModelId::Yolo26XCls => run!(Yolo26ClsXConfig),
        ModelId::Yolov8NCls => run!(Yolov8ClsNConfig),
        ModelId::Yolov8SCls => run!(Yolov8ClsSConfig),
        ModelId::Yolov8MCls => run!(Yolov8ClsMConfig),
        ModelId::Yolov8LCls => run!(Yolov8ClsLConfig),
        ModelId::Yolov8XCls => run!(Yolov8ClsXConfig),
        _ => Err("model is not a supported classifier".into()),
    }
}

fn validate_point_loaded(
    model: impl Module + crate::models::point::PointForward,
    dataset: &crate::training::data::ResolvedDataset,
    config: &TrainingConfig,
    device: &Device,
    tiling: Option<crate::PointTiling>,
) -> crate::Result<ValidationSummary> {
    let model = model.valid();
    let mut evaluator = crate::training::metrics::point::PointEvaluator::new(
        config
            .validation
            .point_radius
            .unwrap_or(crate::training::metrics::point::MATCH_RADIUS_PX),
    );
    let infer = |crop: &image::DynamicImage| {
        let (geometry, input) = crate::data::LetterboxedImage::detection_tensor(
            crop,
            config.model.input_size[0],
            device,
        );
        crate::postprocess::points::decode(
            model.forward_points(input),
            &geometry,
            config.validation.confidence,
            config.validation.max_detections,
        )
    };
    for path in &dataset.val_images {
        let image = image::open(path)?;
        let (labels, _) = crate::dataset::read_point_labels(path)?;
        let labels: Vec<_> = labels
            .into_iter()
            .map(|[x, y]| {
                [
                    (x * f64::from(image.width())) as f32,
                    (y * f64::from(image.height())) as f32,
                ]
            })
            .collect();
        let points = match tiling {
            Some(tiles) => crate::postprocess::points::tiled(&image, tiles, infer)?,
            None => infer(&image)?,
        };
        evaluator.update(&points, &labels);
    }
    Ok(ValidationSummary {
        model: config.model.architecture,
        split: "val".into(),
        images: dataset.val_images.len(),
        mean_loss: None,
        top1_accuracy: None,
        top5_accuracy: None,
        box_metrics: None,
        mask_metrics: None,
        point_metrics: Some(evaluator.finish(config.validation.confidence, tiling)),
    })
}

fn validate_classification_loaded<M, S>(
    model: M,
    mut batches: S,
    model_id: ModelId,
) -> Result<ValidationSummary, Box<dyn Error + Send + Sync>>
where
    M: burn::module::Module + ClassificationForward,
    S: EpochBatchSource<ClassificationBatch>,
{
    let mut loss = 0.0_f64;
    let mut top1 = 0;
    let mut top5 = 0;
    let mut count = 0;
    while let Some(batch) = batches
        .next_batch()
        .map_err(Box::<dyn Error + Send + Sync>::from)?
    {
        let [logits_data, classes_data]: [_; 2] = burn::tensor::Transaction::default()
            .register(model.classification_logits(batch.images))
            .register(batch.classes)
            .execute()
            .try_into()
            .expect("registered logits and labels");
        let [batch_size, class_count] = logits_data.shape().dims::<2>();
        let values = logits_data.as_slice::<f32>()?;
        if class_count == 0 {
            return Err("classifier returned zero classes".into());
        }
        let metrics = crate::training::loss::classification::classification_metrics(
            values.chunks_exact(class_count),
            classes_data.as_slice::<i32>()?.iter().copied(),
        )?;
        loss += f64::from(metrics.mean_loss) * batch_size as f64;
        top1 += metrics.top1_correct;
        top5 += metrics.top5_correct;
        count += batch_size;
    }
    Ok(ValidationSummary {
        model: model_id,
        split: "val".into(),
        images: count,
        mean_loss: Some((loss / count as f64) as f32),
        top1_accuracy: Some(top1 as f32 / count as f32),
        top5_accuracy: Some(top5 as f32 / count as f32),
        box_metrics: None,
        point_metrics: None,
        mask_metrics: None,
    })
}

trait ClassificationForward {
    fn classification_logits(&self, images: Tensor<4>) -> Tensor<2>;
}

macro_rules! classification_forward {
    ($($model:ty),+ $(,)?) => {$ (
        impl ClassificationForward for $model {
            fn classification_logits(&self, images: Tensor<4>) -> Tensor<2> {
                self.forward_train(images)
            }
        }
    )+ };
}

classification_forward!(
    crate::models::efficientnetv2::EfficientNet,
    crate::models::yolo11::Yolo11ClsN,
    crate::models::yolo11::Yolo11ClsS,
    crate::models::yolo11::Yolo11ClsM,
    crate::models::yolo11::Yolo11ClsL,
    crate::models::yolo11::Yolo11ClsX,
    crate::models::yolo26::Yolo26ClsN,
    crate::models::yolo26::Yolo26ClsS,
    crate::models::yolo26::Yolo26ClsM,
    crate::models::yolo26::Yolo26ClsL,
    crate::models::yolo26::Yolo26ClsX,
    crate::models::yolov8::Yolov8ClsN,
    crate::models::yolov8::Yolov8ClsS,
    crate::models::yolov8::Yolov8ClsM,
    crate::models::yolov8::Yolov8ClsL,
    crate::models::yolov8::Yolov8ClsX,
);

trait DetectionForward {
    fn validation_detections(
        &self,
        images: Tensor<4>,
        validation: &crate::training::config::ValidationConfig,
    ) -> Vec<Vec<Vec<crate::postprocess::BoundingBox>>>;
}

impl<M: crate::ClassicDetector> DetectionForward for M {
    fn validation_detections(
        &self,
        images: Tensor<4>,
        validation: &crate::training::config::ValidationConfig,
    ) -> Vec<Vec<Vec<crate::postprocess::BoundingBox>>> {
        let (boxes, scores) = self.detect(images);
        crate::postprocess::nms(boxes, scores, validation.iou, validation.confidence)
    }
}

macro_rules! end_to_end_detection_forward {
    ($($model:ty),+ $(,)?) => {$ (
        impl DetectionForward for $model {
            fn validation_detections(
                &self,
                images: Tensor<4>,
                validation: &crate::training::config::ValidationConfig,
            ) -> Vec<Vec<Vec<crate::postprocess::BoundingBox>>> {
                let output = self.forward(images);
                crate::end2end_topk_detections(
                    output.boxes,
                    output.scores,
                    validation.max_detections,
                    validation.confidence,
                )
            }
        }
    )+ };
}

end_to_end_detection_forward!(
    crate::models::yolov10::Yolov10N,
    crate::models::yolov10::Yolov10S,
    crate::models::yolov10::Yolov10M,
    crate::models::yolov10::Yolov10B,
    crate::models::yolov10::Yolov10L,
    crate::models::yolov10::Yolov10X,
    crate::models::yolo26::Yolo26N,
    crate::models::yolo26::Yolo26S,
    crate::models::yolo26::Yolo26M,
    crate::models::yolo26::Yolo26L,
    crate::models::yolo26::Yolo26X,
);

fn validate_detection_loaded<M, S>(
    model: M,
    mut batches: S,
    model_id: ModelId,
    validation: &crate::training::config::ValidationConfig,
) -> Result<ValidationSummary, Box<dyn Error + Send + Sync>>
where
    M: burn::module::Module + DetectionForward,
    S: EpochBatchSource<DetectionBatch>,
{
    let mut boxes = crate::training::metrics::detection::ValidationBoxes::default();
    let mut image_count = 0;
    while let Some(batch) = batches
        .next_batch()
        .map_err(Box::<dyn Error + Send + Sync>::from)?
    {
        let batch_size = batch.images.dims()[0];
        let grouped = model.validation_detections(batch.images, validation);
        if grouped.len() != batch.metadata.len() {
            return Err("detector output batch size differs from validation metadata".into());
        }
        for (image, (per_class, metadata)) in
            grouped.into_iter().zip(batch.metadata.iter()).enumerate()
        {
            let mut image_predictions = per_class
                .into_iter()
                .enumerate()
                .flat_map(|(class_id, boxes)| boxes.into_iter().map(move |bbox| (class_id, bbox)))
                .collect::<Vec<_>>();
            image_predictions.sort_unstable_by(|a, b| b.1.confidence.total_cmp(&a.1.confidence));
            image_predictions.truncate(validation.max_detections);
            let predictions = image_predictions.into_iter().filter_map(|(class, b)| {
                let bbox = source_box(metadata, [b.xmin, b.ymin, b.xmax, b.ymax])?;
                Some((class, b.confidence, bbox))
            });
            let targets = batch.targets[image]
                .iter()
                .enumerate()
                .filter_map(|(index, item)| {
                    let b = item.bbox;
                    let bbox = source_box(metadata, [b.xmin, b.ymin, b.xmax, b.ymax])?;
                    Some((
                        item.class_id,
                        metadata.crowd.get(index).copied().unwrap_or(false),
                        bbox,
                    ))
                });
            boxes.add_image(&metadata.image_id, predictions, targets);
        }
        image_count += batch_size;
    }
    Ok(ValidationSummary {
        model: model_id,
        split: "val".into(),
        images: image_count,
        mean_loss: None,
        top1_accuracy: None,
        top5_accuracy: None,
        box_metrics: Some(boxes.finish()),
        point_metrics: None,
        mask_metrics: None,
    })
}

trait SegmentationForward {
    fn validation_segmentations(
        &self,
        image: Tensor<4>,
        validation: &crate::training::config::ValidationConfig,
    ) -> crate::SegmentationOutputCpu;
}

macro_rules! classic_segmentation_forward {
    ($($model:ty),+ $(,)?) => {$ (
        impl SegmentationForward for $model {
            fn validation_segmentations(
                &self,
                image: Tensor<4>,
                validation: &crate::training::config::ValidationConfig,
            ) -> crate::SegmentationOutputCpu {
                crate::run_classic_segmentations(
                    self,
                    image,
                    validation.iou,
                    validation.confidence,
                )
            }
        }
    )+ };
}

classic_segmentation_forward!(
    crate::models::yolo11::Yolo11SegN,
    crate::models::yolo11::Yolo11SegS,
    crate::models::yolo11::Yolo11SegM,
    crate::models::yolo11::Yolo11SegL,
    crate::models::yolo11::Yolo11SegX,
    crate::models::yolov8::Yolov8SegN,
    crate::models::yolov8::Yolov8SegS,
    crate::models::yolov8::Yolov8SegM,
    crate::models::yolov8::Yolov8SegL,
    crate::models::yolov8::Yolov8SegX,
);

macro_rules! end_to_end_segmentation_forward {
    ($($model:ty),+ $(,)?) => {$ (
        impl SegmentationForward for $model {
            fn validation_segmentations(
                &self,
                image: Tensor<4>,
                validation: &crate::training::config::ValidationConfig,
            ) -> crate::SegmentationOutputCpu {
                crate::run_end_to_end_segmentations(
                    self,
                    image,
                    validation.max_detections,
                    validation.confidence,
                )
            }
        }
    )+ };
}

end_to_end_segmentation_forward!(
    crate::models::yolo26::Yolo26SegN,
    crate::models::yolo26::Yolo26SegS,
    crate::models::yolo26::Yolo26SegM,
    crate::models::yolo26::Yolo26SegL,
    crate::models::yolo26::Yolo26SegX,
);

fn validate_segmentation_loaded<M>(
    model: M,
    mut batches: SegmentationBatchSource<'_>,
    model_id: ModelId,
    validation: &crate::training::config::ValidationConfig,
) -> Result<ValidationSummary, Box<dyn Error + Send + Sync>>
where
    M: Module + SegmentationForward,
{
    let mut boxes = crate::training::metrics::detection::ValidationBoxes::default();
    let mut mask_evaluator =
        crate::training::metrics::segmentation::SegmentationEvaluator::default();
    let mut image_count = 0;
    while let Some((batch, metadata)) = batches.formatted()? {
        let detection = batch.detection.into_device(
            metadata,
            batches.device,
            crate::training::dispatch::PixelRange::Unit,
        )?;
        let [batch_size, _, image_height, image_width] = detection.images.dims();
        let [mask_count, mask_height, mask_width] = batch.mask_shape;
        let offsets = &batch.mask_offsets;
        if offsets.len() != batch_size + 1
            || offsets.first() != Some(&0)
            || offsets.last() != Some(&mask_count)
            || offsets
                .windows(2)
                .zip(&detection.targets)
                .any(|(span, targets)| span[1].checked_sub(span[0]) != Some(targets.len()))
        {
            return Err("segmentation target tensors disagree on batch/object shape".into());
        }
        let output = model.validation_segmentations(detection.images, validation);
        let raster = crate::instance_mask::Raster::new(&output, image_width, image_height);
        for (image, metadata) in detection.metadata.iter().enumerate() {
            let prediction_grid = crate::instance_mask::SourceGrid::for_validation(
                metadata,
                image_width,
                image_height,
            );
            let mut rows: Vec<_> = output.candidates[image].iter().enumerate().collect();
            rows.sort_unstable_by(|(_, a), (_, b)| b.bbox.confidence.total_cmp(&a.bbox.confidence));
            rows.truncate(validation.max_detections);
            let predictions = raster.candidates(&output, image, &rows, |candidate, crop| {
                let b = &candidate.bbox;
                let bbox = source_box(metadata, [b.xmin, b.ymin, b.xmax, b.ymax])?;
                let mask = prediction_grid.project_metric(crop);
                if mask.is_empty() {
                    return None;
                }
                Some((candidate.class_id, b.confidence, bbox, mask))
            });
            let mut image_mask_targets = Vec::new();
            let target_grid =
                crate::instance_mask::SourceGrid::for_validation(metadata, mask_width, mask_height);
            for (target, item) in detection.targets[image].iter().enumerate() {
                let Some(bbox) = source_box(
                    metadata,
                    [
                        item.bbox.xmin,
                        item.bbox.ymin,
                        item.bbox.xmax,
                        item.bbox.ymax,
                    ],
                ) else {
                    continue;
                };
                let mask_start = (offsets[image] + target) * mask_height * mask_width;
                let mask = target_grid.project_target(
                    &batch.masks[mask_start..mask_start + mask_height * mask_width],
                    mask_width,
                );
                let crowd = metadata.crowd.get(target).copied().unwrap_or(false);
                image_mask_targets.push((item.class_id, crowd, bbox, mask));
            }
            mask_evaluator.update_masks(
                predictions.iter().map(|(class, score, _, mask)| {
                    (metadata.image_id.as_str(), *class, *score, mask)
                }),
                image_mask_targets.iter().map(|(class, crowd, _, mask)| {
                    (metadata.image_id.as_str(), *class, *crowd, mask)
                }),
            );
            boxes.add_image(
                &metadata.image_id,
                predictions
                    .into_iter()
                    .map(|(class, score, bbox, _)| (class, score, bbox)),
                image_mask_targets
                    .into_iter()
                    .map(|(class, crowd, bbox, _)| (class, crowd, bbox)),
            );
        }
        image_count += batch_size;
    }
    Ok(ValidationSummary {
        model: model_id,
        split: "val".into(),
        images: image_count,
        mean_loss: None,
        top1_accuracy: None,
        top5_accuracy: None,
        box_metrics: Some(boxes.finish()),
        point_metrics: None,
        mask_metrics: Some(mask_evaluator.finish()),
    })
}

fn source_box(
    metadata: &ImageMeta,
    canvas: [f32; 4],
) -> Option<crate::training::geometry::BoxXyxy> {
    let [width, height] = metadata.source_size.map(|value| value as f32);
    let mapped = [
        ((canvas[0] - metadata.pad[0]) / metadata.scale[0]).clamp(0.0, width),
        ((canvas[1] - metadata.pad[1]) / metadata.scale[1]).clamp(0.0, height),
        ((canvas[2] - metadata.pad[0]) / metadata.scale[0]).clamp(0.0, width),
        ((canvas[3] - metadata.pad[1]) / metadata.scale[1]).clamp(0.0, height),
    ];
    crate::training::geometry::BoxXyxy::new(mapped).ok()
}

#[cfg(feature = "pretrained")]
pub fn export(
    checkpoint: PathBuf,
    output: PathBuf,
) -> Result<PathBuf, Box<dyn Error + Send + Sync>> {
    let worker = std::thread::Builder::new()
        .name("montgomery-training-export".into())
        .stack_size(64 * 1024 * 1024)
        .spawn(move || export_inner(checkpoint, output))?;
    worker.join().map_err(|_| {
        Box::<dyn Error + Send + Sync>::from("native training export worker thread panicked")
    })?
}

#[cfg(feature = "pretrained")]
fn export_inner(
    checkpoint: PathBuf,
    output: PathBuf,
) -> Result<PathBuf, Box<dyn Error + Send + Sync>> {
    let manifest = crate::training::checkpoint::load(&checkpoint)?;
    if output.extension().and_then(|value| value.to_str()) != Some("bpk") {
        return Err("native training artifacts must use the .bpk extension".into());
    }
    let (device, _) = crate::default_wgpu_device();
    let bytes = std::fs::read(checkpoint.join("ema.bin"))
        .or_else(|_| std::fs::read(checkpoint.join("model.bin")))?;
    let classes = manifest.config.model.num_classes;
    macro_rules! save {
        ($config:expr) => {
            save_model!($config.init_with_classes(classes, &device))
        };
        (point $config:expr) => {
            save_model!($config.init_with_stride(
                manifest.config.model.point_stride.unwrap_or_default(),
                &device
            ))
        };
    }
    macro_rules! save_model {
        ($model:expr) => {{
            let model = $model.load_record(decode_record(bytes, &device)?);
            save_training_artifact(&model, &manifest.config.model, &output)?;
            Ok(output)
        }};
    }
    let exported: Result<PathBuf, Box<dyn Error + Send + Sync>> =
        match manifest.config.model.architecture {
            ModelId::YoloxNano => save_model!(Yolox::yolox_nano(classes, &device)),
            ModelId::YoloxTiny => save_model!(Yolox::yolox_tiny(classes, &device)),
            ModelId::YoloxS => save_model!(Yolox::yolox_s(classes, &device)),
            ModelId::YoloxM => save_model!(Yolox::yolox_m(classes, &device)),
            ModelId::YoloxL => save_model!(Yolox::yolox_l(classes, &device)),
            ModelId::YoloxX => save_model!(Yolox::yolox_x(classes, &device)),
            ModelId::Yolov3TinyU => save!(Yolov3TinyConfig),
            ModelId::Yolov10N => save!(Yolov10NConfig),
            ModelId::Yolov10S => save!(Yolov10SConfig),
            ModelId::Yolov10M => save!(Yolov10MConfig),
            ModelId::Yolov10B => save!(Yolov10BConfig),
            ModelId::Yolov10L => save!(Yolov10LConfig),
            ModelId::Yolov10X => save!(Yolov10XConfig),
            ModelId::Yolo11N => save!(crate::models::yolo11::Yolo11NConfig),
            ModelId::Yolo11S => save!(crate::models::yolo11::Yolo11SConfig),
            ModelId::Yolo11M => save!(crate::models::yolo11::Yolo11MConfig),
            ModelId::Yolo11L => save!(crate::models::yolo11::Yolo11LConfig),
            ModelId::Yolo11X => save!(crate::models::yolo11::Yolo11XConfig),
            ModelId::Yolo11NSeg => save!(crate::models::yolo11::Yolo11SegNConfig),
            ModelId::Yolo11SSeg => save!(crate::models::yolo11::Yolo11SegSConfig),
            ModelId::Yolo11MSeg => save!(crate::models::yolo11::Yolo11SegMConfig),
            ModelId::Yolo11LSeg => save!(crate::models::yolo11::Yolo11SegLConfig),
            ModelId::Yolo11XSeg => save!(crate::models::yolo11::Yolo11SegXConfig),
            ModelId::EfficientNet(config) => save!(config),
            ModelId::Yolo11NCls => save!(Yolo11ClsNConfig),
            ModelId::Yolo11SCls => save!(Yolo11ClsSConfig),
            ModelId::Yolo11MCls => save!(Yolo11ClsMConfig),
            ModelId::Yolo11LCls => save!(Yolo11ClsLConfig),
            ModelId::Yolo11XCls => save!(Yolo11ClsXConfig),
            ModelId::Yolov8N => save!(Yolov8NConfig),
            ModelId::Yolov8S => save!(Yolov8SConfig),
            ModelId::Yolov8M => save!(Yolov8MConfig),
            ModelId::Yolov8L => save!(Yolov8LConfig),
            ModelId::Yolov8X => save!(Yolov8XConfig),
            ModelId::Yolov8NSeg => save!(Yolov8SegNConfig),
            ModelId::Yolov8SSeg => save!(Yolov8SegSConfig),
            ModelId::Yolov8MSeg => save!(Yolov8SegMConfig),
            ModelId::Yolov8LSeg => save!(Yolov8SegLConfig),
            ModelId::Yolov8XSeg => save!(Yolov8SegXConfig),
            ModelId::Yolo26NCls => save!(Yolo26ClsNConfig),
            ModelId::Yolo26SCls => save!(Yolo26ClsSConfig),
            ModelId::Yolo26MCls => save!(Yolo26ClsMConfig),
            ModelId::Yolo26LCls => save!(Yolo26ClsLConfig),
            ModelId::Yolo26XCls => save!(Yolo26ClsXConfig),
            ModelId::Yolov8NCls => save!(Yolov8ClsNConfig),
            ModelId::Yolov8SCls => save!(Yolov8ClsSConfig),
            ModelId::Yolov8MCls => save!(Yolov8ClsMConfig),
            ModelId::Yolov8LCls => save!(Yolov8ClsLConfig),
            ModelId::Yolov8XCls => save!(Yolov8ClsXConfig),
            ModelId::Yolo12N => save!(Yolo12NConfig),
            ModelId::Yolo12S => save!(Yolo12SConfig),
            ModelId::Yolo12M => save!(Yolo12MConfig),
            ModelId::Yolo12L => save!(Yolo12LConfig),
            ModelId::Yolo12X => save!(Yolo12XConfig),
            ModelId::DinoEmbeddings(_) => Err("DINOv3 embeddings are inference-only".into()),
            ModelId::DinoPoints(scale) => {
                save!(point crate::models::dinov3::DinoPointConfig(scale))
            }
            ModelId::Yolo26NPoint => save!(point Yolo26NPointConfig),
            ModelId::Yolo26SPoint => save!(point Yolo26SPointConfig),
            ModelId::Yolo26MPoint => save!(point Yolo26MPointConfig),
            ModelId::Yolo26LPoint => save!(point Yolo26LPointConfig),
            ModelId::Yolo26XPoint => save!(point Yolo26XPointConfig),
            ModelId::Yolo26N => save!(Yolo26NConfig),
            ModelId::Yolo26S => save!(Yolo26SConfig),
            ModelId::Yolo26M => save!(Yolo26MConfig),
            ModelId::Yolo26L => save!(Yolo26LConfig),
            ModelId::Yolo26X => save!(Yolo26XConfig),
            ModelId::Yolo26NSeg => save!(crate::models::yolo26::Yolo26SegNConfig),
            ModelId::Yolo26SSeg => save!(crate::models::yolo26::Yolo26SegSConfig),
            ModelId::Yolo26MSeg => save!(crate::models::yolo26::Yolo26SegMConfig),
            ModelId::Yolo26LSeg => save!(crate::models::yolo26::Yolo26SegLConfig),
            ModelId::Yolo26XSeg => save!(crate::models::yolo26::Yolo26SegXConfig),
            // Unreachable: semantic checkpoints can never exist because native training
            // rejects semantic models. Kept explicit so the match fails closed.
            ModelId::Yolo26NSem
            | ModelId::Yolo26SSem
            | ModelId::Yolo26MSem
            | ModelId::Yolo26LSem
            | ModelId::Yolo26XSem => Err(
                "semantic segmentation models are inference-only; native training is not supported"
                    .into(),
            ),
            // Unreachable for the same reason: depth estimation is inference-only.
            ModelId::Yolo26NDepth
            | ModelId::Yolo26SDepth
            | ModelId::Yolo26MDepth
            | ModelId::Yolo26LDepth
            | ModelId::Yolo26XDepth => Err(
                "depth estimation models are inference-only; native training is not supported"
                    .into(),
            ),
        };
    let exported = exported?;
    let predictor = crate::Predictor::from_trained_artifact_on_device(
        manifest.config.model.architecture,
        &exported,
        device.clone(),
        crate::PredictOptions::default(),
    )?;
    // The caller can rename the temporary Burnpack immediately after we return.
    // Wait for deferred device uploads that still read its file-backed tensor data.
    device.sync().map_err(|error| error.to_string())?;
    if predictor.class_names() != manifest.config.model.class_names {
        return Err("public predictor reloaded a different artifact class table".into());
    }
    if predictor.input_size() != manifest.config.model.input_size[0] {
        return Err("public predictor reloaded a different artifact input size".into());
    }
    Ok(exported)
}

#[cfg(feature = "pretrained")]
fn save_training_artifact<M>(
    model: &M,
    spec: &ModelSpec,
    output: &std::path::Path,
) -> Result<(), Box<dyn Error + Send + Sync>>
where
    M: Module,
{
    let task = match spec.task {
        crate::training::TaskKind::Embeddings => "embeddings",
        crate::training::TaskKind::PointDetect => "point-detect",
        crate::training::TaskKind::Detect => "detect",
        crate::training::TaskKind::Segment => "segment",
        crate::training::TaskKind::Semantic => "semantic",
        crate::training::TaskKind::Depth => "depth",
        crate::training::TaskKind::Classify => "classify",
    };
    let mut store = burn_store::BurnpackStore::from_file(output)
        .metadata("montgomery.artifact-format", "montgomery-trained-v1")
        .metadata("montgomery.model", spec.architecture.as_str())
        .metadata("montgomery.task", task)
        .metadata(
            "montgomery.class-names-json",
            serde_json::to_string(&spec.class_names)?,
        )
        .metadata(
            "montgomery.input-size-json",
            serde_json::to_string(&spec.input_size)?,
        )
        .metadata("montgomery.precision", "f16")
        .with_filter(PathFilter::new().with_predicate(crate::keep_inference_tensor))
        .with_to_adapter(burn_store::HalfPrecisionAdapter::new());
    if matches!(spec.architecture, ModelId::DinoPoints(_)) {
        store = store.metadata("montgomery.encoder-license", "DINOv3 License");
    }
    if spec.task == crate::training::TaskKind::PointDetect {
        store = store.metadata(
            "montgomery.point-stride",
            spec.point_stride.unwrap_or_default().pixels().to_string(),
        );
    }
    model.save_into(&mut store)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Module, Debug)]
    struct BurnpackProbeHead {
        o2m_p3: burn::module::Param<Tensor<1>>,
        bn: burn::nn::BatchNorm,
    }

    #[derive(Module, Debug)]
    struct BurnpackProbe {
        head: BurnpackProbeHead,
    }

    #[test]
    fn burnpack_loads_stored_auxiliary_weights_and_requires_inference_state() {
        use burn::module::{Param, RunningState};
        use burn_store::{BurnpackStore, HalfPrecisionAdapter};

        let device = Device::flex();
        let model = |value: f32| {
            let mut bn = burn::nn::BatchNormConfig::new(1).init(&device);
            bn.running_mean = RunningState::new(Tensor::from_floats([value], &device));
            BurnpackProbe {
                head: BurnpackProbeHead {
                    o2m_p3: Param::from_tensor(Tensor::from_floats([value], &device)),
                    bn,
                },
            }
        };
        let load = |filter| {
            let mut store = BurnpackStore::from_bytes(None)
                .with_filter(filter)
                .with_to_adapter(HalfPrecisionAdapter::new());
            model(7.0).save_into(&mut store).unwrap();
            crate::load_burnpack(
                model(0.0),
                BurnpackStore::from_bytes(Some(store.get_bytes().unwrap())),
            )
        };
        let restored = load(PathFilter::all()).unwrap();
        assert_eq!(restored.head.o2m_p3.val().into_scalar::<f32>(), 7.0);
        assert_eq!(
            restored.head.bn.running_mean.value().into_scalar::<f32>(),
            7.0
        );

        let inference =
            load(PathFilter::new().with_predicate(crate::keep_inference_tensor)).unwrap();
        assert_eq!(inference.head.o2m_p3.val().into_scalar::<f32>(), 0.0);
        assert_eq!(
            inference.head.bn.running_mean.value().into_scalar::<f32>(),
            7.0
        );

        let missing =
            load(PathFilter::new().with_predicate(|path, _| path != "head.bn.running_mean"))
                .unwrap_err();
        assert!(
            missing.to_string().contains("head.bn.running_mean"),
            "{missing}"
        );
    }

    #[test]
    fn raw_sample_cache_and_prefetch_are_bounded() {
        let mut cache = BoundedLru::new(4);
        for index in 0..100 {
            cache.insert(index, index);
            assert!(cache.entries.len() <= 4);
        }
        assert_eq!(cache.peak, 4);
        assert_eq!(prefetch_sample_capacity(8, 2), 16);
        assert_eq!(prefetch_sample_capacity(usize::MAX, 2), usize::MAX);
    }

    #[test]
    fn workers_write_into_the_final_batch_in_permutation_order() {
        let indices = [5, 2, 1, 4, 6, 0, 3];
        for workers in [1, 2, 5, 9] {
            let batches = prepare_window(
                std::iter::repeat_n((), workers),
                &indices,
                8,
                3,
                [3, 1, 2],
                |_, position, index, slot| {
                    let image = ByteImage::new(
                        2,
                        1,
                        3,
                        ColorOrder::Bgr,
                        vec![1, 2, index as u8, 4, 5, position as u8],
                    )?;
                    image.write_chw(false, slot)?;
                    Ok((
                        (index, slot.as_ptr() as usize),
                        ImageMeta {
                            image_id: position.to_string(),
                            source_size: [2, 1],
                            canvas_size: [2, 1],
                            scale: [1.; 2],
                            pad: [0.; 2],
                            crowd: Vec::new(),
                        },
                    ))
                },
            )
            .unwrap();
            assert_eq!(batches.len(), 3);
            for (batch_index, batch) in batches.iter().enumerate() {
                let start = 3 * batch_index;
                assert_eq!(
                    batch.samples.len(),
                    indices.len().saturating_sub(start).min(3)
                );
                for (offset, pixels) in batch.pixels.as_chunks::<6>().0.iter().enumerate() {
                    let index = indices[start + offset];
                    let position = 8 + start + offset;
                    assert_eq!(batch.samples[offset], (index, pixels.as_ptr() as usize));
                    assert_eq!(batch.metadata[offset].image_id, position.to_string());
                    assert_eq!(*pixels, [index as u8, position as u8, 2, 5, 1, 4]);
                }
            }
        }
    }

    #[test]
    fn yolox_validation_preserves_rgb_padding_boxes_and_crowd() {
        use crate::training::data::{DetectionTarget, VisionSample};
        use crate::training::geometry::BoxXyxy;
        let image = image::RgbImage::from_raw(2, 1, vec![1, 2, 3, 4, 5, 6]).unwrap();
        let mut pixels = [0; 12];
        let (sample, meta) = prepare_yolox_validation_sample(
            VisionSample {
                image: image.into(),
                targets: vec![DetectionTarget {
                    class_id: 3,
                    bbox: BoxXyxy::new([0., 0., 2., 1.]).unwrap(),
                    segmentation: None,
                    crowd: true,
                    source_annotation_id: None,
                }],
                image_id: "example".into(),
                source_size: [2, 1],
            },
            2,
            &mut pixels,
        )
        .unwrap();
        assert_eq!(pixels, [1, 4, 114, 114, 2, 5, 114, 114, 3, 6, 114, 114]);
        assert_eq!(sample.classes, [3]);
        assert_eq!(sample.boxes_xywh_normalized, [[0.5, 0.25, 1.0, 0.5]]);
        assert_eq!(meta.crowd, [true]);
        assert_eq!(meta.image_id, "example");
        assert_eq!(meta.source_size, [2, 1]);
        assert_eq!(meta.pad, [0.0; 2]);
    }

    #[test]
    fn segmentation_probe_prioritizes_annotation_dense_images() {
        let images = vec![
            "sparse.jpg".into(),
            "dense-b.jpg".into(),
            "dense-a.jpg".into(),
        ];
        let ordered = order_images_by_target_density(&images, &[1, 8, 8]).unwrap();
        assert_eq!(
            ordered,
            vec![
                PathBuf::from("dense-a.jpg"),
                PathBuf::from("dense-b.jpg"),
                PathBuf::from("sparse.jpg")
            ]
        );
        assert!(order_images_by_target_density(&images, &[1]).is_err());
    }

    #[derive(Module, Debug)]
    struct TransferHead {
        linear: burn::nn::Linear,
    }

    #[derive(Module, Debug)]
    struct TransferModel {
        body: burn::nn::Linear,
        head: TransferHead,
    }

    fn transfer_model(classes: usize, device: &Device) -> TransferModel {
        TransferModel {
            body: burn::nn::LinearConfig::new(2, 3).init(device),
            head: TransferHead {
                linear: burn::nn::LinearConfig::new(3, classes).init(device),
            },
        }
    }

    #[test]
    fn classifier_transfer_copies_only_matching_class_columns_and_biases() {
        use burn::module::Param;
        use burn_store::{BurnpackStore, HalfPrecisionAdapter};

        let device = Device::flex();
        let source_names = ["cat", "dog"].map(String::from);
        let mut source = transfer_model(2, &device);
        source.body.weight = Param::from_tensor(Tensor::from_floats(
            [[9., 10., 11.], [-1., 0., 1.]],
            &device,
        ));
        source.head.linear.weight =
            Param::from_tensor(Tensor::from_floats([[1., 2.], [3., 4.], [5., 6.]], &device));
        source.head.linear.bias = Some(Param::from_tensor(Tensor::from_floats([7., 8.], &device)));
        let mut store =
            BurnpackStore::from_bytes(None).with_to_adapter(HalfPrecisionAdapter::new());
        source.save_into(&mut store).unwrap();
        let build = |count| {
            let mut model = transfer_model(count, &device);
            model.head.linear.weight = Param::from_tensor(Tensor::full([3, count], -1., &device));
            model.head.linear.bias = Some(Param::from_tensor(Tensor::full([count], -2., &device)));
            model
        };

        let cases: &[(&[&str], &[f32], &[f32])] = &[
            (&["dog", "cat"], &[2., 1., 4., 3., 6., 5.], &[8., 7.]),
            (&["  DoG", "CAT "], &[2., 1., 4., 3., 6., 5.], &[8., 7.]),
            (
                &["owl", "dog", "bee"],
                &[-1., 2., -1., -1., 4., -1., -1., 6., -1.],
                &[-2., 8., -2.],
            ),
            (&["owl", "bee"], &[-1.; 6], &[-2.; 2]),
        ];
        for &(names, weights, biases) in cases {
            let names: Vec<_> = names.iter().map(|name| String::from(*name)).collect();
            let transferred = initialize_training_model(
                build,
                &names,
                Some((
                    BurnpackStore::from_bytes(Some(store.get_bytes().unwrap())),
                    source_names.to_vec(),
                )),
                ReplacedProjection::Classifier,
            )
            .unwrap();
            let linear = transferred.head.linear;
            assert_eq!(
                linear.weight.val().into_data().as_slice::<f32>().unwrap(),
                weights
            );
            assert_eq!(
                linear
                    .bias
                    .unwrap()
                    .val()
                    .into_data()
                    .as_slice::<f32>()
                    .unwrap(),
                biases
            );
            assert_eq!(
                transferred.body.weight.val().into_data(),
                source.body.weight.val().into_data()
            );
        }
    }

    #[test]
    fn ambiguous_normalized_classes_match_only_by_exact_spelling() {
        let source = ["Cat", "cat", "dog"].map(String::from);
        let target = ["cat", "CAT", "DOG", " Dog "].map(String::from);
        assert_eq!(matching_classes(&source, &target), [(1, 0)]);
    }

    #[derive(Module, Debug)]
    struct TransferDetector {
        head: crate::models::yolo11::head::Yolo11Head,
    }

    #[test]
    fn detector_transfer_copies_matching_filters_and_biases_across_tower_widths() {
        let device = Device::flex();
        let model = |p3, classes| TransferDetector {
            head: crate::models::yolo11::head::Yolo11HeadConfig::new(p3, 8, 16)
                .with_num_classes(classes)
                .init(&device),
        };
        let values = |module: &TransferDetector, path: &str| {
            let tensors = module.collect(Some(PathFilter::new().with_full_path(path)), None, false);
            burn_store::bridge::to_data(&tensors[0])
                .unwrap()
                .as_slice::<f32>()
                .unwrap()
                .to_vec()
        };
        let source_names = ["cat", "dog", "bird", "fox", "elk"].map(String::from);
        let target_names = ["elk", "wolf", "cat"].map(String::from);
        let input = "head.p3.cls_dw_0.conv.weight";
        let tower = "head.p3.cls_pw_0.conv.weight";
        let weight = "head.p3.cls_out.weight";
        let bias = "head.p3.cls_out.bias";
        for p3 in [4, 8] {
            let source = model(p3, source_names.len());
            let target = model(p3, target_names.len());
            let source_bias = values(&source, bias);
            let expected_bias = [source_bias[4], values(&target, bias)[1], source_bias[0]];
            let mut expected_weight = values(&target, weight);
            // At width 8 each filter fits. At width 4 the source tower has five channels.
            if p3 == 8 {
                let source_weight = values(&source, weight);
                expected_weight[..8].copy_from_slice(&source_weight[32..40]);
                expected_weight[16..24].copy_from_slice(&source_weight[..8]);
            }
            let expected_tower = values(if p3 == 8 { &source } else { &target }, tower);
            let transferred = transfer_pretrained(
                target,
                source.collect(None, None, false),
                ReplacedProjection::Detector,
                &source_names,
                &target_names,
            )
            .unwrap();
            assert_eq!(values(&transferred, input), values(&source, input));
            assert_eq!(values(&transferred, tower), expected_tower);
            assert_eq!(values(&transferred, weight), expected_weight);
            assert_eq!(values(&transferred, bias), expected_bias);
        }
        let error = transfer_pretrained(
            model(5, 3),
            model(4, 5).collect(None, None, false),
            ReplacedProjection::Detector,
            &source_names,
            &target_names,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains(input), "{error}");
    }

    #[test]
    fn validation_boxes_map_back_through_composed_geometry() {
        let metadata = ImageMeta {
            image_id: "image".into(),
            source_size: [40, 20],
            canvas_size: [32, 32],
            scale: [0.5, 0.5],
            pad: [6.0, 11.0],
            crowd: Vec::new(),
        };
        let bbox = source_box(&metadata, [6.0, 11.0, 26.0, 21.0]).unwrap();
        assert_eq!(
            [bbox.xmin, bbox.ymin, bbox.xmax, bbox.ymax],
            [0.0, 0.0, 40.0, 20.0]
        );
        assert!(source_box(&metadata, [0.0, 0.0, 5.0, 5.0]).is_none());
    }
}
