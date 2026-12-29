//! Data-free classifier distillation (Yin et al., CVPR 2020, sections 3.2 and 3.3).
use super::*;
use burn::{
    optim::{AdamConfig, GradientsParams, Optimizer},
    tensor::{Distribution, Int, activation::log_softmax},
};

#[cfg(not(target_family = "wasm"))]
mod replay;

#[derive(Debug, Clone, Copy, PartialEq, clap::ValueEnum)]
pub enum Method {
    Noise,
    Inversion,
    #[value(alias = "adaptive-inversion")]
    Adi,
}

#[derive(Debug, clap::Args)]
pub struct Distill {
    /// Frozen classification Burnpack.
    #[arg(long)]
    pub teacher: PathBuf,
    /// Classifier architecture to initialize from scratch.
    #[arg(long)]
    pub student: ModelId,
    /// New inference Burnpack (defaults to the student architecture name).
    #[arg(long)]
    pub output: Option<PathBuf>,
    #[arg(long, value_enum, default_value = "adi")]
    pub method: Method,
    /// Number of synthetic batches and student updates.
    #[arg(long, alias = "steps")]
    pub iterations: usize,
    /// Pixel optimization steps per synthetic batch.
    #[arg(long, default_value_t = 100)]
    pub inversion_steps: usize,
    #[arg(long, default_value_t = 8)]
    pub batch: usize,
    /// Shared square RGB input size (defaults to the student size).
    #[arg(long)]
    pub imgsz: Option<usize>,
    #[arg(long, default_value_t = 0.001)]
    pub learning_rate: f64,
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
}

impl Distill {
    pub fn run(self) -> crate::Result<()> {
        std::thread::Builder::new()
            .stack_size(64 * 1024 * 1024)
            .spawn(move || self.run_inner())?
            .join()
            .map_err(|_| "distillation worker panicked")?
    }

    fn run_inner(self) -> crate::Result<()> {
        let metadata = crate::artifact::ArtifactMetadata::read(&self.teacher)?;
        let id = metadata.model_id;
        if [id, self.student]
            .iter()
            .any(|id| id.task() != crate::ModelTask::Classification)
        {
            return Err("distill requires a classification teacher and student".into());
        }
        let names = metadata.into_class_names();
        let size = self
            .imgsz
            .unwrap_or_else(|| self.student.default_input_size());
        let spec = ModelSpec::new(self.student, names, Some([size; 2]))?;
        let classes = spec.num_classes;
        if classes < 2
            || size < 32
            || self.batch < 2
            || self.iterations == 0
            || (self.method != Method::Noise && self.inversion_steps == 0)
            || !self.learning_rate.is_finite()
            || self.learning_rate <= 0.0
        {
            return Err("distill requires at least two classes, imgsz >= 32, batch >= 2, positive step counts and a finite positive learning rate".into());
        }
        let output = self
            .output
            .clone()
            .unwrap_or_else(|| self.student.artifact_filename().into());
        crate::artifact::require_burnpack_path(&output)?;
        if output.try_exists()? {
            return Err(format!("refusing to overwrite {}", output.display()).into());
        }
        let (device, adapter) = crate::default_wgpu_device();
        eprintln!(
            "{id} -> {} ({classes} classes, {size}px, {adapter})",
            self.student
        );
        #[cfg(not(target_family = "wasm"))]
        if self.method != Method::Noise
            && self.inversion_steps >= 10
            && let Some(private) = crate::dense_graph::private_device()
        {
            return burn_fusion::custom::StreamId::allocate()
                .executes(|| self.train(id, spec, output, private, true));
        }
        self.train(id, spec, output, device, false)
    }

    fn train(
        &self,
        id: ModelId,
        spec: ModelSpec,
        output: PathBuf,
        device: Device,
        replay: bool,
    ) -> crate::Result<()> {
        let classes = spec.num_classes;
        let device = device.autodiff();
        device.seed(self.seed);
        macro_rules! load {
            ($family:ident, Classification, $config:expr) => {{
                let model = $config.init_with_classes(classes, &device);
                let store = burn_store::BurnpackStore::from_file(&self.teacher);
                Box::new(crate::artifact::load_burnpack(model, store)?.freeze())
                    as Box<dyn ClassificationForward>
            }};
            ($family:ident, $task:ident, $cfg:expr) => {
                return Err("model is not a supported classifier".into())
            };
        }
        let teacher = dispatch_model!(id, load);
        macro_rules! train {
            ($family:ident, Classification, $config:expr) => {{
                let model = $config.init_with_classes(classes, &device);
                let student = self.fit(&*teacher, model, &spec, &device, replay)?;
                save_training_artifact(&student.valid(), &spec, &output)
            }};
            ($family:ident, $task:ident, $cfg:expr) => {
                return Err("model is not a supported classifier".into())
            };
        }
        dispatch_model!(self.student, train)?;
        eprintln!("Saved {}", output.display());
        Ok(())
    }

    fn fit<M: Module + ClassificationForward>(
        &self,
        teacher: &dyn ClassificationForward,
        mut student: M,
        spec: &ModelSpec,
        device: &Device,
        mut replay: bool,
    ) -> crate::Result<M> {
        let mut optimizer = AdamConfig::new().init();
        let [h, w] = spec.input_size;
        for i in 1..=self.iterations {
            let noise = Tensor::random(
                [self.batch, 3, h, w],
                Distribution::Normal(0.5, 0.25),
                device,
            )
            .clamp(0., 1.);
            let images = if self.method == Method::Noise {
                noise
            } else {
                // Both networks remain differentiable w.r.t. pixels, with dropout and BN updates off.
                // valid() materializes lazy parameters and syncs running stats. Freezing
                // a plain clone could also freeze the original lazy initializer.
                let frozen = (self.method == Method::Adi).then(|| student.valid().train().freeze());
                let labels = Tensor::random(
                    [self.batch],
                    Distribution::Uniform(0., spec.num_classes as f64),
                    device,
                );
                invert(
                    noise,
                    labels,
                    teacher,
                    frozen.as_ref().map(|m| m as &dyn ClassificationForward),
                    self.inversion_steps,
                    &mut replay,
                )?
            };
            let target = teacher.classification_logits(images.clone()).detach();
            let loss = distillation_loss(target, student.classification_logits(images));
            let value = loss.clone().try_into_scalar::<f32>()?;
            if !value.is_finite() {
                return Err(format!("non-finite distillation loss at step {i}").into());
            }
            let grads = GradientsParams::from_grads(loss.backward(), &student);
            student = optimizer.step(self.learning_rate, student, grads);
            eprintln!("{i}/{} KL {value:.5}", self.iterations);
        }
        Ok(student)
    }
}

fn invert(
    noise: Tensor<4>,
    labels: Tensor<1, Int>,
    teacher: &dyn ClassificationForward,
    student: Option<&dyn ClassificationForward>,
    steps: usize,
    replay: &mut bool,
) -> crate::Result<Tensor<4>> {
    let [batch] = labels.dims();
    let labels = labels.reshape([batch, 1]);
    let gradient = |pixels: Tensor<4>, smooth: bool| {
        let x = pixels.autodiff().require_grad();
        let (logits, features) = crate::models::inversion::with_feature_gradient(|| {
            teacher.classification_logits(x.clone())
        });
        let log_p = log_softmax(logits, 1);
        let ce = -log_p.clone().gather(1, labels.clone()).mean();
        let mut loss = ce;
        if smooth {
            loss = loss + smoothness(x.clone()) * 0.1;
        }
        if let Some(features) = features {
            loss = loss + features;
        }
        if let Some(student) = student {
            // Maximize disagreement only during synthesis (ADI eq. 8, constant omitted).
            let log_q = log_softmax(student.classification_logits(x.clone()), 1);
            loss = loss - js_divergence(log_p, log_q) * 0.2;
        }
        x.grad_remove(&mut loss.backward())
            .expect("tracked inversion input")
    };
    let mut pixels = noise.without_autodiff();
    #[cfg(not(target_family = "wasm"))]
    if *replay {
        if let Some(output) = replay::run(&pixels, steps, &|x| gradient(x, false))? {
            return Ok(output.autodiff());
        }
        *replay = false;
    }
    let adam = AdamConfig::new().build();
    let mut state = None;
    for _ in 0..steps {
        let grad = gradient(pixels.clone(), true);
        (pixels, state) = adam.step(0.01, pixels, grad, state);
        pixels = pixels.clamp(0., 1.);
    }
    Ok(pixels.autodiff())
}

fn smoothness(x: Tensor<4>) -> Tensor<1> {
    let diff = |axis: usize| {
        let n = x.dims()[axis] - 1;
        (x.clone().narrow(axis, 0, n) - x.clone().narrow(axis, 1, n))
            .square()
            .mean()
    };
    diff(2) + diff(3)
}

fn kl(log_p: Tensor<2>, log_q: Tensor<2>) -> Tensor<1> {
    (log_p.clone().exp() * (log_p - log_q)).sum_dim(1).mean()
}

fn js_divergence(p: Tensor<2>, q: Tensor<2>) -> Tensor<1> {
    let m = ((p.clone().exp() + q.clone().exp()) * 0.5)
        .clamp_min(1e-30)
        .log();
    (kl(p, m.clone()) + kl(q, m)) * 0.5
}

fn distillation_loss(teacher: Tensor<2>, student: Tensor<2>) -> Tensor<1> {
    const T: f32 = 3.;
    kl(log_softmax(teacher / T, 1), log_softmax(student / T, 1)) * (T * T)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{
        yolo11::Yolo11ClsNConfig, yolo26::Yolo26ClsNConfig, yolov8::Yolov8ClsNConfig,
    };

    #[test]
    fn disagreement_is_bounded_and_distillation_moves_towards_teacher() {
        let d = Device::flex().autodiff();
        let p = Tensor::from_floats([[1000., -1000.]], &d);
        let q = log_softmax(-p.clone(), 1);
        let p = log_softmax(p, 1);
        let js = js_divergence(p.clone(), q).into_scalar::<f32>();
        assert!((js - std::f32::consts::LN_2).abs() < 1e-6);
        assert!(
            js_divergence(p.clone(), p.clone())
                .into_scalar::<f32>()
                .abs()
                < 1e-6
        );
        let student = Tensor::zeros([1, 2], &d).require_grad();
        let loss = distillation_loss(p, student.clone());
        let grad = student.grad(&loss.backward()).unwrap().into_data();
        let g = grad.as_slice::<f32>().unwrap();
        assert!(g[0] < 0. && g[1] > 0.);
    }

    #[cfg(not(target_family = "wasm"))]
    #[test]
    #[ignore = "requires a Vulkan WGPU device"]
    fn wgpu_replayed_adi_matches_eager_updates() {
        let Some(device) = crate::dense_graph::private_device() else {
            return;
        };
        burn_fusion::custom::StreamId::allocate().executes(|| {
            let d = device.autodiff();
            d.seed(42);
            let teacher = Yolov8ClsNConfig.init_with_classes(3, &d).freeze();
            let student = Yolo26ClsNConfig.init_with_classes(3, &d).freeze();
            let x = Tensor::random([2, 3, 32, 32], Distribution::Default, &d);
            let before = x.to_data();
            let run = |replay: &mut bool| {
                invert(
                    x.clone(),
                    Tensor::from_ints([0, 2], &d),
                    &teacher,
                    Some(&student),
                    10,
                    replay,
                )
                .unwrap()
                .into_data()
            };
            let mut replay = true;
            let actual = run(&mut replay);
            assert!(replay);
            assert_eq!(before, x.to_data());
            let eager = run(&mut false);
            actual.assert_approx_eq::<f32>(&eager, burn::tensor::Tolerance::rel_abs(1e-4, 1e-4));
        });
    }

    #[test]
    fn adi_trains_a_fresh_cross_family_student() {
        let d = Device::flex().autodiff();
        let teacher = Yolov8ClsNConfig.init_with_classes(3, &d).freeze();
        let student = Yolo11ClsNConfig.init_with_classes(3, &d);
        let spec = ModelSpec::new(
            ModelId::Yolo11NCls,
            vec!["z".into(), "x".into(), "y".into()],
            Some([32; 2]),
        )
        .unwrap();
        let request = Distill {
            teacher: PathBuf::new(),
            student: spec.architecture,
            output: None,
            method: Method::Adi,
            iterations: 2,
            inversion_steps: 1,
            batch: 2,
            imgsz: Some(32),
            learning_rate: 0.001,
            seed: 42,
        };
        let trained = request.fit(&teacher, student, &spec, &d, false).unwrap();
        let x = Tensor::zeros([1, 3, 32, 32], &Device::flex());
        assert!(
            trained
                .valid()
                .forward_train(x)
                .into_data()
                .iter::<f32>()
                .all(f32::is_finite)
        );
    }

    #[test]
    fn adi_updates_pixels_without_changing_either_frozen_classifier() {
        let d = Device::flex().autodiff();
        let teacher = Yolov8ClsNConfig.init_with_classes(3, &d).freeze();
        let student = Yolo26ClsNConfig.init_with_classes(3, &d).freeze();
        let x = Tensor::random([2, 3, 32, 32], Distribution::Default, &d);
        let logits = || {
            [
                teacher.forward_train(x.clone()).into_data(),
                student.forward_train(x.clone()).into_data(),
            ]
        };
        let before = logits();
        let images = invert(
            x.clone(),
            Tensor::from_ints([0, 2], &d),
            &teacher,
            Some(&student),
            2,
            &mut false,
        )
        .unwrap();
        assert!(!images.is_require_grad());
        assert_ne!(images.to_data(), x.to_data());
        assert!(
            images
                .into_data()
                .iter::<f32>()
                .all(|v| (0.0..=1.0).contains(&v))
        );
        assert_eq!(logits(), before);
    }
}
