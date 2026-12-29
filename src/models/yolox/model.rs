use burn::{
    module::Module,
    tensor::{Device, Tensor},
};

use super::{
    head::{Head, HeadConfig, RawPredictions},
    pafpn::{Pafpn, PafpnConfig},
};

#[cfg(feature = "pretrained")]
use {
    super::weights,
    burn_pack::Error as BurnpackError,
    burn_store::{
        BurnpackStore, HalfPrecisionAdapter, ModuleSnapshot, PytorchStore, PytorchStoreError,
    },
    std::path::PathBuf,
};

/// [YOLOX](https://paperswithcode.com/method/yolox) object detection architecture.
#[derive(Module, Debug)]
pub struct Yolox {
    backbone: Pafpn,
    head: Head,
}

fold_children!(Yolox => [backbone, head]);

impl Yolox {
    pub fn forward(&self, x: Tensor<4>) -> Tensor<3> {
        let features = self.backbone.forward(x);
        self.head.forward(features)
    }

    /// Raw logits and differentiably decoded boxes for native training.
    pub fn forward_train(&self, x: Tensor<4>) -> RawPredictions {
        let features = self.backbone.forward(x);
        self.head.forward_train(features)
    }

    /// YOLOX-Nano from [`YOLOX: Exceeding YOLO Series in 2021`](https://arxiv.org/abs/2107.08430).
    ///
    /// # Arguments
    ///
    /// * `num_classes`: Number of output classes of the model.
    /// * `device` - Device to create the module on.
    ///
    /// # Returns
    ///
    /// A YOLOX-Nano module.
    pub fn yolox_nano(num_classes: usize, device: &Device) -> Self {
        YoloxConfig::new(0.33, 0.25, num_classes, true).init(device)
    }

    /// YOLOX-Tiny from [`YOLOX: Exceeding YOLO Series in 2021`](https://arxiv.org/abs/2107.08430).
    ///
    /// # Arguments
    ///
    /// * `num_classes`: Number of output classes of the model.
    /// * `device` - Device to create the module on.
    ///
    /// # Returns
    ///
    /// A YOLOX-Tiny module.
    pub fn yolox_tiny(num_classes: usize, device: &Device) -> Self {
        YoloxConfig::new(0.33, 0.375, num_classes, false).init(device)
    }

    /// YOLOX-S from [`YOLOX: Exceeding YOLO Series in 2021`](https://arxiv.org/abs/2107.08430).
    ///
    /// # Arguments
    ///
    /// * `num_classes`: Number of output classes of the model.
    /// * `device` - Device to create the module on.
    ///
    /// # Returns
    ///
    /// A YOLOX-S module.
    pub fn yolox_s(num_classes: usize, device: &Device) -> Self {
        YoloxConfig::new(0.33, 0.50, num_classes, false).init(device)
    }

    /// YOLOX-M from [`YOLOX: Exceeding YOLO Series in 2021`](https://arxiv.org/abs/2107.08430).
    ///
    /// # Arguments
    ///
    /// * `num_classes`: Number of output classes of the model.
    /// * `device` - Device to create the module on.
    ///
    /// # Returns
    ///
    /// A YOLOX-M module.
    pub fn yolox_m(num_classes: usize, device: &Device) -> Self {
        YoloxConfig::new(0.67, 0.75, num_classes, false).init(device)
    }

    /// YOLOX-L from [`YOLOX: Exceeding YOLO Series in 2021`](https://arxiv.org/abs/2107.08430).
    ///
    /// # Arguments
    ///
    /// * `num_classes`: Number of output classes of the model.
    /// * `device` - Device to create the module on.
    ///
    /// # Returns
    ///
    /// A YOLOX-L module.
    pub fn yolox_l(num_classes: usize, device: &Device) -> Self {
        YoloxConfig::new(1., 1., num_classes, false).init(device)
    }

    /// YOLOX-X from [`YOLOX: Exceeding YOLO Series in 2021`](https://arxiv.org/abs/2107.08430).
    ///
    /// # Arguments
    ///
    /// * `num_classes`: Number of output classes of the model.
    /// * `device` - Device to create the module on.
    ///
    /// # Returns
    ///
    /// A YOLOX-X module.
    pub fn yolox_x(num_classes: usize, device: &Device) -> Self {
        YoloxConfig::new(1.33, 1.25, num_classes, false).init(device)
    }

    /// Import a YOLOX PyTorch checkpoint into this Burn model.
    ///
    /// The checkpoint must use the official YOLOX state-dict structure. The model must have been
    /// initialized with the same class count as the checkpoint head.
    #[cfg(feature = "pretrained")]
    pub fn load_pytorch_weights(
        &mut self,
        path: impl Into<PathBuf>,
    ) -> Result<(), PytorchStoreError> {
        let mut store = PytorchStore::from_file(path)
            // State dict contains "model", "amp", "optimizer", "start_epoch"
            .with_top_level_key("model")
            // Map backbone.C3_* -> backbone.c3_*
            .with_key_remapping("backbone\\.C3_(.+)", "backbone.c3_$1")
            // Map backbone.backbone.dark[i].0.* -> backbone.backbone.dark[i].conv.*
            .with_key_remapping("(backbone\\.backbone\\.dark[2-5])\\.0\\.(.+)", "$1.conv.$2")
            // Map backbone.backbone.dark[i].1.* -> backbone.backbone.dark[i].c3.*
            .with_key_remapping("(backbone\\.backbone\\.dark[2-4])\\.1\\.(.+)", "$1.c3.$2")
            // Map backbone.backbone.dark5.1.* -> backbone.backbone.dark5.spp.*
            .with_key_remapping("(backbone\\.backbone\\.dark5)\\.1\\.(.+)", "$1.spp.$2")
            // Map backbone.backbone.dark5.2.* -> backbone.backbone.dark5.c3.*
            .with_key_remapping("(backbone\\.backbone\\.dark5)\\.2\\.(.+)", "$1.c3.$2")
            // Map head.{cls | reg}_convs.x.[i].* -> head.{cls | reg}_convs.x.conv[i].*
            .with_key_remapping(
                "(head\\.(cls|reg)_convs\\.[0-9]+)\\.([0-9]+)\\.(.+)",
                "$1.conv$3.$4",
            );

        self.load_from(&mut store)?;

        Ok(())
    }

    /// Load a montgomery-native, half-precision YOLOX Burnpack artifact.
    #[cfg(feature = "pretrained")]
    pub fn load_burnpack_weights(&mut self, path: impl Into<PathBuf>) -> Result<(), BurnpackError> {
        let mut store =
            BurnpackStore::from_file(path.into()).with_from_adapter(HalfPrecisionAdapter::new());
        self.load_from(&mut store).map(|_| ())
    }

    /// Save an imported official checkpoint as a versioned native artifact.
    #[cfg(feature = "pretrained")]
    pub fn save_burnpack_weights(
        &self,
        path: impl Into<PathBuf>,
        model_id: &str,
    ) -> Result<(), BurnpackError> {
        let mut store = BurnpackStore::from_file(path.into())
            .metadata(
                "montgomery.artifact-format",
                weights::artifact_format(model_id),
            )
            .metadata("montgomery.model", model_id)
            .metadata("montgomery.classes", "coco-80")
            .metadata("montgomery.precision", "f16")
            .metadata("montgomery.source", "yolox-official-v0.1.1rc0")
            .metadata("montgomery.license", "Apache-2.0")
            .with_to_adapter(HalfPrecisionAdapter::new());
        self.save_into(&mut store)
    }
}

/// [YOLOX detector](Yolox) configuration.
pub struct YoloxConfig {
    backbone: PafpnConfig,
    head: HeadConfig,
}

#[cfg(all(test, feature = "pretrained"))]
mod tests {
    use super::*;
    use crate::models::golden::{self, GoldenFixture};

    fn official_checkpoint_path(id: &str) -> PathBuf {
        let checkpoint = weights::official_checkpoint(id).expect("registered YOLOX checkpoint");
        let path = golden::path("checkpoints").join(checkpoint.filename);
        assert!(
            path.exists(),
            "download the official checkpoint from {} to {} (SHA-256 {})",
            checkpoint.url,
            path.display(),
            checkpoint.sha256
        );
        path
    }

    macro_rules! checkpoint_test {
        ($fn_name:ident, $constructor:ident, $id:literal) => {
            /// Import the official Apache-2.0 checkpoint and run a forward.
            #[test]
            #[ignore]
            fn $fn_name() {
                let checkpoint = official_checkpoint_path($id);
                let worker = std::thread::Builder::new()
                    .stack_size(64 * 1024 * 1024)
                    .spawn(move || {
                        let device = Device::flex();
                        let mut model: Yolox = Yolox::$constructor(80, &device);
                        model.load_pytorch_weights(checkpoint).unwrap();
                        let output = model.forward(Tensor::zeros([1, 3, 64, 64], &device));
                        assert_eq!(output.dims(), [1, 84, 85]);
                    })
                    .unwrap();
                worker.join().unwrap();
            }
        };
    }

    macro_rules! golden_test {
        ($fn_name:ident, $constructor:ident, $id:literal) => {
            /// Compare Burn's graph numerics against the official YOLOX PyTorch forward on the
            /// same preprocessed input. Requires tools/export_yolox_fixtures.py output under
            /// .montgomery-local/. Kept ignored because the fixtures derive from the external checkpoint.
            #[test]
            #[ignore]
            fn $fn_name() {
                let fixture = GoldenFixture::load($id);

                let checkpoint = official_checkpoint_path($id);
                let worker = std::thread::Builder::new()
                    .stack_size(64 * 1024 * 1024)
                    .spawn(move || {
                        let device = Device::flex();
                        let mut model: Yolox = Yolox::$constructor(80, &device);
                        model.load_pytorch_weights(checkpoint).unwrap();
                        let input = fixture.input(&device);

                        let dark = model.backbone.backbone().forward(input.clone());
                        fixture.check("backbone_dark3", dark.0);
                        fixture.check("backbone_dark4", dark.1);
                        fixture.check("backbone_dark5", dark.2);

                        let fpn = model.backbone.forward(input.clone());
                        fixture.check("pafpn_p3", fpn.0);
                        fixture.check("pafpn_p4", fpn.1);
                        fixture.check("pafpn_p5", fpn.2);

                        let decoded = model.forward(input);
                        fixture.check("head_decoded", decoded);
                    })
                    .unwrap();
                worker.join().unwrap();
            }
        };
    }

    checkpoint_test!(
        yolox_nano_imports_official_checkpoint_and_runs_forward,
        yolox_nano,
        "yolox-nano"
    );

    checkpoint_test!(
        yolox_tiny_imports_official_checkpoint_and_runs_forward,
        yolox_tiny,
        "yolox-tiny"
    );
    checkpoint_test!(
        yolox_s_imports_official_checkpoint_and_runs_forward,
        yolox_s,
        "yolox-s"
    );
    checkpoint_test!(
        yolox_m_imports_official_checkpoint_and_runs_forward,
        yolox_m,
        "yolox-m"
    );
    checkpoint_test!(
        yolox_l_imports_official_checkpoint_and_runs_forward,
        yolox_l,
        "yolox-l"
    );
    checkpoint_test!(
        yolox_x_imports_official_checkpoint_and_runs_forward,
        yolox_x,
        "yolox-x"
    );

    golden_test!(
        yolox_nano_matches_official_pytorch_outputs,
        yolox_nano,
        "yolox-nano"
    );
    golden_test!(
        yolox_tiny_matches_official_pytorch_outputs,
        yolox_tiny,
        "yolox-tiny"
    );
    golden_test!(yolox_s_matches_official_pytorch_outputs, yolox_s, "yolox-s");
    golden_test!(yolox_m_matches_official_pytorch_outputs, yolox_m, "yolox-m");
    golden_test!(yolox_l_matches_official_pytorch_outputs, yolox_l, "yolox-l");
    golden_test!(yolox_x_matches_official_pytorch_outputs, yolox_x, "yolox-x");
}

impl YoloxConfig {
    /// Create a new instance of the YOLOX detector [config](YoloxConfig).
    pub fn new(depth: f64, width: f64, num_classes: usize, depthwise: bool) -> Self {
        let backbone = PafpnConfig::new(depth, width, depthwise);
        let head = HeadConfig::new(num_classes, width, depthwise);

        Self { backbone, head }
    }

    /// Initialize a new [YOLOX detector](Yolox) module.
    pub fn init(&self, device: &Device) -> Yolox {
        Yolox {
            backbone: self.backbone.init(device),
            head: self.head.init(device),
        }
    }
}
