//! Paired PyTorch and Burn paths for Ultralytics heads. Only imports include training towers.

use crate::{ModelFamily, ModelId, ModelTask};
use itertools::Itertools;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Direction {
    Import,
    #[cfg(feature = "onnx")]
    Export,
}

#[derive(Clone, Copy)]
enum Branch {
    Standard,
    OneToOne,
    OneToMany,
}

struct KeyMap {
    direction: Direction,
    head: usize,
    rules: Vec<(String, String)>,
}

pub(super) fn import_rules(id: ModelId) -> Vec<(String, String)> {
    KeyMap::build(id, Direction::Import)
}

#[cfg(feature = "onnx")]
pub(crate) fn export_rules(id: ModelId) -> Vec<(String, String)> {
    KeyMap::build(id, Direction::Export)
}

impl KeyMap {
    fn build(id: ModelId, direction: Direction) -> Vec<(String, String)> {
        use ModelFamily as Family;
        use ModelTask as Task;

        let family = id.family();
        let task = id.task();
        let head = match (family, task) {
            (Family::Yolov8, Task::Classification) => 9,
            (_, Task::Classification) => 10,
            (_, Task::Semantic | Task::PointDetection) => 17,
            (Family::Yolov3Tiny, _) => 20,
            (Family::Yolo12, _) => 21,
            (Family::Yolov8, _) => 22,
            (Family::Yolov10 | Family::Yolo11 | Family::Yolo26, _) => 23,
            _ => unreachable!("only Ultralytics checkpoints have numeric model layers"),
        };
        let mut map = Self {
            direction,
            head,
            rules: Vec::new(),
        };
        match task {
            Task::Classification => {
                map.conv("conv", "conv");
                map.layer("linear", "linear");
            }
            Task::Semantic => {
                map.conv("classifier.0", "classifier_0");
                map.layer("classifier.1", "classifier_1");
            }
            Task::Depth => map.depth(),
            Task::Detection | Task::Segmentation => {
                let masks = task == Task::Segmentation;
                let dual = matches!(family, Family::Yolov10 | Family::Yolo26);
                if dual {
                    map.branch(family, masks, Branch::OneToOne);
                    if direction == Direction::Import && cfg!(feature = "training") {
                        map.branch(family, masks, Branch::OneToMany);
                        if masks {
                            for (i, name) in ["sem_0", "sem_1", "sem_out"].iter().enumerate() {
                                map.layer(&format!("proto.semseg.{i}"), &format!("proto.{name}"));
                            }
                        }
                    }
                } else {
                    map.branch(family, masks, Branch::Standard);
                }
                if masks {
                    for name in ["proto.cv1", "proto.upsample", "proto.cv2", "proto.cv3"] {
                        map.layer(name, name);
                    }
                    if family == Family::Yolo26 {
                        map.layer("proto.feat_refine.0", "proto.feat_refine_0");
                        map.layer("proto.feat_refine.1", "proto.feat_refine_1");
                        map.layer("proto.feat_fuse", "proto.feat_fuse");
                    }
                }
            }
            // The point decoder already uses native names. Only its backbone is mapped.
            Task::PointDetection => {}
            Task::Embeddings => unreachable!("DINOv3 uses native parameter paths"),
        }
        let body = match direction {
            Direction::Import => {
                let pattern = format!(r"model\.({})\.(.+)", (0..head).join("|"));
                let pattern = if task == Task::PointDetection {
                    format!("^{pattern}$")
                } else {
                    pattern
                };
                (pattern, "body.model_$1.$2".into())
            }
            #[cfg(feature = "onnx")]
            Direction::Export => (r"^body\.model_([0-9]+)\.(.+)$".into(), "model.$1.$2".into()),
        };
        map.rules.push(body);
        map.rules
    }

    fn branch(&mut self, family: ModelFamily, masks: bool, branch: Branch) {
        let (upstream, native) = match branch {
            Branch::Standard => ("", ""),
            Branch::OneToOne => ("one2one_", ""),
            Branch::OneToMany => ("", "o2m_"),
        };
        let detect = if masks { "detect." } else { "" };
        let tiny = family == ModelFamily::Yolov3Tiny;
        let levels: &[_] = if tiny {
            &["p4", "p5"]
        } else {
            &["p3", "p4", "p5"]
        };
        let box_out = if tiny { "box_2" } else { "box_out" };
        let classification: &[_] = match family {
            ModelFamily::Yolov3Tiny => &[("0", "cls_0"), ("1", "cls_1"), ("2", "cls_2")],
            ModelFamily::Yolov8 => &[("0", "cls_0"), ("1", "cls_1"), ("2", "cls_out")],
            _ => &[
                ("0.0", "cls_dw_0"),
                ("0.1", "cls_pw_0"),
                ("1.0", "cls_dw_1"),
                ("1.1", "cls_pw_1"),
                ("2", "cls_out"),
            ],
        };
        for (i, level) in levels.iter().enumerate() {
            for (j, name) in ["box_0", "box_1", box_out].iter().enumerate() {
                self.layer(
                    &format!("{upstream}cv2.{i}.{j}"),
                    &format!("{detect}{native}{level}.{name}"),
                );
            }
            for (path, name) in classification {
                self.layer(
                    &format!("{upstream}cv3.{i}.{path}"),
                    &format!("{detect}{native}{level}.{name}"),
                );
            }
            if masks {
                for (j, name) in ["mask_0", "mask_1", "mask_out"].iter().enumerate() {
                    self.layer(
                        &format!("{upstream}cv4.{i}.{j}"),
                        &format!("{native}{level}_mask.{name}"),
                    );
                }
            }
        }
    }

    fn depth(&mut self) {
        for i in 0..3 {
            self.conv(&format!("proj.{i}"), &format!("proj_{i}"));
        }
        // The released checkpoint carries refine.2 but never executes it.
        for i in 0..2 {
            for j in 0..2 {
                self.conv(&format!("refine.{i}.{j}"), &format!("refine_{i}_{j}"));
            }
        }
        self.conv("head.0", "head_0");
        self.layer("head.1", "head_1");
        self.conv("head.2", "head_2");
        self.layer("head.3", "head_3");
        self.buffer("cal_a");
        self.buffer("cal_b");
    }

    fn conv(&mut self, upstream: &str, native: &str) {
        for part in ["conv", "bn"] {
            self.layer(&format!("{upstream}.{part}"), &format!("{native}.{part}"));
        }
    }

    fn layer(&mut self, upstream: &str, native: &str) {
        self.rule(upstream, native, r"\.(.+)", ".$1");
    }

    fn buffer(&mut self, name: &str) {
        self.rule(name, name, "", "");
    }

    fn rule(&mut self, upstream: &str, native: &str, pattern: &str, replacement: &str) {
        let upstream = format!("model.{}.{upstream}", self.head);
        let native = format!("head.{native}");
        // Import accepts prefixed state keys. Export matches the entire Burn path.
        let (from, to) = match self.direction {
            Direction::Import => (format!("{}{pattern}", upstream.replace('.', r"\.")), native),
            #[cfg(feature = "onnx")]
            Direction::Export => (
                format!("^{}{pattern}$", native.replace('.', r"\.")),
                upstream,
            ),
        };
        self.rules.push((from, format!("{to}{replacement}")));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn_store::KeyRemapper;

    fn translate(rules: Vec<(String, String)>, key: &str) -> String {
        KeyRemapper::from_patterns(rules)
            .unwrap()
            .to_regex_pairs()
            .into_iter()
            .fold(key.to_owned(), |path, (pattern, replacement)| {
                pattern
                    .replace_all(&path, replacement.as_str())
                    .into_owned()
            })
    }

    #[test]
    fn inference_paths_match_upstream_checkpoints() {
        use ModelId::*;
        for (id, pytorch, burn) in [
            (
                Yolov3TinyU,
                "model.20.cv2.0.2.weight",
                "head.p4.box_2.weight",
            ),
            (
                Yolov8N,
                "model.22.cv3.2.0.conv.weight",
                "head.p5.cls_0.conv.weight",
            ),
            (Yolov8NCls, "model.9.linear.bias", "head.linear.bias"),
            (
                Yolov10N,
                "model.23.one2one_cv2.0.2.bias",
                "head.p3.box_out.bias",
            ),
            (
                Yolo11NSeg,
                "model.23.cv3.1.1.0.bn.bias",
                "head.detect.p4.cls_dw_1.bn.bias",
            ),
            (
                Yolo12N,
                "model.21.cv3.0.0.1.conv.weight",
                "head.p3.cls_pw_0.conv.weight",
            ),
            (
                Yolo26NSeg,
                "model.23.one2one_cv4.0.2.bias",
                "head.p3_mask.mask_out.bias",
            ),
            (
                Yolo26NSem,
                "model.17.classifier.1.bias",
                "head.classifier_1.bias",
            ),
            (Yolo26NDepth, "model.23.cal_a", "head.cal_a"),
            (
                Yolo26NPoint,
                "model.16.conv.weight",
                "body.model_16.conv.weight",
            ),
        ] {
            assert_eq!(translate(import_rules(id), pytorch), burn, "{id}");
            #[cfg(feature = "onnx")]
            assert_eq!(translate(export_rules(id), burn), pytorch, "{id}");
        }
    }

    #[test]
    fn only_training_imports_auxiliary_towers() {
        for (pytorch, burn) in [
            ("model.23.cv4.2.2.bias", "head.o2m_p5_mask.mask_out.bias"),
            ("model.23.proto.semseg.2.bias", "head.proto.sem_out.bias"),
        ] {
            let id = ModelId::Yolo26NSeg;
            let expected = if cfg!(feature = "training") {
                burn
            } else {
                pytorch
            };
            assert_eq!(translate(import_rules(id), pytorch), expected);
            #[cfg(feature = "onnx")]
            assert_eq!(translate(export_rules(id), burn), burn);
        }
    }

    #[test]
    fn point_import_requires_an_exact_path() {
        let path = "prefix.model.16.conv.weight";
        assert_eq!(
            translate(import_rules(ModelId::Yolo26N), path),
            "prefix.body.model_16.conv.weight"
        );
        assert_eq!(translate(import_rules(ModelId::Yolo26NPoint), path), path);
    }

    #[test]
    fn depth_import_skips_the_unused_refinement_block() {
        let dead = "model.23.refine.2.0.conv.weight";
        assert_eq!(translate(import_rules(ModelId::Yolo26NDepth), dead), dead);
    }
}
