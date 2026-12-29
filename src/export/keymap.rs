//! Map unfused inference parameters back to upstream checkpoint names.

use super::spec::{ExportFamily, ExportSpec};

pub(crate) fn reverse_rules(spec: ExportSpec) -> Vec<(String, String)> {
    match spec.family {
        ExportFamily::Efficientnetv2 | ExportFamily::Dinov3 => Vec::new(),
        ExportFamily::Yolox => yolox_rules(),
        _ => crate::models::ultralytics::keys::export_rules(spec.model_id),
    }
}

fn yolox_rules() -> Vec<(String, String)> {
    vec![
        ("^backbone\\.c3_(.+)$".into(), "backbone.C3_$1".into()),
        (
            "^(backbone\\.backbone\\.dark[2-5])\\.conv\\.(.+)$".into(),
            "$1.0.$2".into(),
        ),
        (
            "^(backbone\\.backbone\\.dark[2-4])\\.c3\\.(.+)$".into(),
            "$1.1.$2".into(),
        ),
        (
            "^(backbone\\.backbone\\.dark5)\\.spp\\.(.+)$".into(),
            "$1.1.$2".into(),
        ),
        (
            "^(backbone\\.backbone\\.dark5)\\.c3\\.(.+)$".into(),
            "$1.2.$2".into(),
        ),
        (
            "^(head\\.(?:cls|reg)_convs\\.[0-9]+)\\.conv([0-9]+)\\.(.+)$".into(),
            "$1.$2.$3".into(),
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ModelId;

    #[test]
    fn mappings_are_versioned_and_every_family_has_rules() {
        for id in ModelId::ALL {
            let spec = ExportSpec::for_model(id);
            assert!(!spec.key_map_version.is_empty());
            assert_eq!(
                reverse_rules(spec).is_empty(),
                matches!(
                    spec.family,
                    ExportFamily::Efficientnetv2 | ExportFamily::Dinov3
                )
            );
        }
    }
}
