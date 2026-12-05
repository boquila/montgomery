//! OpenCV-style byte-domain HSV augmentation with the post-8.3.78 additive hue LUT.

use super::round_pixel;
use super::sample::{AugSample, AugmentationError, ColorOrder};

pub fn apply(mut sample: AugSample, gains: [f32; 3]) -> Result<AugSample, AugmentationError> {
    if sample.image.channels() != 3 || sample.image.color() != ColorOrder::Bgr {
        return Err(AugmentationError::new(
            "RandomHSV requires a three-channel BGR image",
        ));
    }
    let mut hue = [0u8; 256];
    let mut sat = [0u8; 256];
    let mut val = [0u8; 256];
    for x in 0..256 {
        hue[x] = ((x as f32 + gains[0] * 180.0).rem_euclid(180.0)) as u8;
        sat[x] = (x as f32 * (1.0 + gains[1])).clamp(0.0, 255.0) as u8;
        val[x] = (x as f32 * (1.0 + gains[2])).clamp(0.0, 255.0) as u8;
    }
    sat[0] = 0;
    for px in sample.image.data_mut().as_chunks_mut::<3>().0 {
        let (h, s, v) = bgr_to_hsv(px[0], px[1], px[2]);
        let (b, g, r) = hsv_to_bgr(hue[h as usize], sat[s as usize], val[v as usize]);
        px.copy_from_slice(&[b, g, r]);
    }
    Ok(sample)
}

fn bgr_to_hsv(b: u8, g: u8, r: u8) -> (u8, u8, u8) {
    let v = b.max(g).max(r);
    let b = f32::from(b) / 255.0;
    let g = f32::from(g) / 255.0;
    let r = f32::from(r) / 255.0;
    let max = f32::from(v) / 255.0;
    let min = r.min(g).min(b);
    let d = max - min;
    if d == 0.0 {
        return (0, 0, v);
    }
    let sector = if max == r {
        let offset = (g - b) / d;
        if offset < 0.0 { offset + 6.0 } else { offset }
    } else if max == g {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    let h = round_pixel(30.0 * sector);
    (
        if h == 180 { 0 } else { h },
        round_pixel(255.0 * d / max),
        v,
    )
}
fn hsv_to_bgr(h: u8, s: u8, v: u8) -> (u8, u8, u8) {
    let hue = f32::from(h) / 30.0;
    let saturation = f32::from(s) / 255.0;
    let value = f32::from(v) / 255.0;
    let c = value * saturation;
    let m = value - c;
    let sector = h / 30;
    // The intermediate channel rises and falls once per pair of hue sectors.
    let phase = hue - 2.0 * f32::from(h / 60);
    let x = c * (1.0 - (phase - 1.0).abs());
    let low = round_pixel(m * 255.0);
    let middle = round_pixel((x + m) * 255.0);
    match sector {
        0 => (low, middle, v),
        1 => (low, v, middle),
        2 => (middle, v, low),
        3 => (v, middle, low),
        4 => (v, low, middle),
        _ => (middle, low, v),
    }
}

#[cfg(test)]
mod tests {
    use super::super::{AugSample, ByteImage, GeometryMetadata, Instances, SourceMetadata};
    use super::*;
    #[test]
    fn hue_wraps_at_red_and_preserves_near_gray_colors() {
        assert_eq!(bgr_to_hsv(1, 0, 254), (0, 255, 254));
        assert_eq!(bgr_to_hsv(5, 0, 255), (179, 255, 255));
        assert_eq!(bgr_to_hsv(128, 127, 128), (150, 2, 128));
        assert_eq!(hsv_to_bgr(179, 191, 211), (58, 53, 211));
        assert_eq!(hsv_to_bgr(180, 191, 211), (53, 53, 211));
    }

    #[test]
    fn white_stays_white_under_saturation() {
        let s = AugSample {
            image: ByteImage::new(1, 1, 3, ColorOrder::Bgr, vec![255; 3]).unwrap(),
            classes: vec![],
            instances: Instances::empty(),
            source: SourceMetadata {
                primary_id: "w".into(),
                primary_index: 0,
                mixed_indexes: vec![],
            },
            geometry: GeometryMetadata {
                original_shape: [1, 1],
                current_shape: [1, 1],
                ratio: [1., 1.],
                pad: [0., 0.],
                reversible: true,
            },
        };
        assert_eq!(
            apply(s, [0., 1., 0.]).unwrap().image.data(),
            [255, 255, 255]
        );
    }
}
