use super::*;
use crate::PointStride;

#[test]
fn transformer_ignores_stored_key_bias_during_inference() {
    let device = Device::flex();
    let scale = DinoScale::Small;
    let width = scale.width();
    let mut block = Block::new(scale, &device);
    block.scale1 = Initializer::Ones.init([width], &device);
    let input = Tensor::random(
        [1, PREFIX + 4, width],
        burn::tensor::Distribution::Default,
        &device,
    );
    let rope = Rotary::new(2, 2, Tensor::ones([scale.head_dim() / 4], &device));
    let expected = block.forward(input.clone(), &rope).into_data();
    block.qkv.bias = block.qkv.bias.map(|bias| {
        bias.map(|b| {
            Tensor::cat(
                vec![
                    b.clone().slice_dim(0, 0..width),
                    Tensor::full([width], 4.0, &device),
                    b.slice_dim(0, 2 * width..3 * width),
                ],
                0,
            )
        })
    });
    assert_eq!(block.forward(input, &rope).into_data(), expected);
}

#[test]
fn embeddings_keep_prefix_tokens_out_of_the_rectangular_grid() {
    let device = Device::flex();
    let model = DinoEmbeddings::new(DinoScale::Small, &device);
    let (global, spatial) = model.forward(Tensor::zeros([2, 3, 32, 48], &device));
    assert_eq!(global.dims(), [2, 384]);
    assert_eq!(spatial.dims(), [2, 384, 2, 3]);
    assert!(global.into_data().iter::<f32>().all(f32::is_finite));
}

#[test]
#[ignore = "builds five ViT point decoders"]
fn dinov3_point_grids_for_every_scale_of_output_stride() {
    let device = Device::flex();
    for s in [1, 2, 4, 8, 16] {
        let stride = PointStride::new(s).unwrap();
        let model = DinoPointConfig(DinoScale::Small).init_with_stride(stride, &device);
        let output = model.forward(Tensor::zeros([1, 3, 32, 64], &device));
        assert_eq!(output.stride, stride);
        assert_eq!(
            output.heatmap.dims(),
            [1, 1, 32 / stride.pixels(), 64 / stride.pixels()]
        );
        assert_eq!(
            output.offsets.dims(),
            [1, 2, 32 / stride.pixels(), 64 / stride.pixels()]
        );
    }
}

#[test]
fn catalog_matches_the_released_encoder_tensor_layouts() {
    // Metadata-only traversal allows checking the 7B graph on a CPU worker.
    #[derive(Default)]
    struct Layout {
        tensors: usize,
        elements: u64,
    }
    impl burn::module::ModuleVisitor for Layout {
        fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
            self.tensors += 1;
            self.elements += p.lazy_shape().num_elements() as u64;
        }
    }
    let layouts = [
        (175, 21_600_784),
        (199, 28_697_104),
        (175, 85_668_880),
        (343, 303_153_168),
        (519, 840_632_336),
        (607, 6_716_031_008u64),
        (180, 27_820_128),
        (342, 49_454_688),
        (342, 87_566_464),
        (342, 196_230_336),
    ];
    let device = Device::flex();
    for (scale, (tensors, elements)) in DinoScale::ALL.into_iter().zip(layouts) {
        let model = DinoEmbeddings::new(scale, &device);
        let mut layout = Layout::default();
        model.visit(&mut layout);
        assert_eq!(
            (layout.tensors, layout.elements),
            (tensors, elements),
            "{scale:?}"
        );
    }
}

#[test]
fn convnext_returns_native_stride_32_embeddings() {
    let device = Device::flex();
    let model = DinoEmbeddings::new(DinoScale::ConvNextTiny, &device);
    let (global, grid) = model.forward(Tensor::zeros([1, 3, 32, 64], &device));
    assert_eq!(global.dims(), [1, 768]);
    assert_eq!(grid.dims(), [1, 768, 1, 2]);
}

#[cfg(feature = "training")]
#[test]
fn tuning_policy_controls_encoder_gradients_and_preserves_rotary_periods() {
    use crate::models::point::PointForward;

    let device = Device::flex().autodiff();
    let model = DinoPointConfig(DinoScale::Small).init_with_stride(PointStride::default(), &device);
    // Each ViT-S block owns 14 tensors. Partial tuning also trains two final norm parameters.
    for (policy, frozen) in [
        (BackboneTuning::Frozen, 175),
        (BackboneTuning::Last(2), 145),
        (BackboneTuning::All, 1),
    ] {
        assert_eq!(
            model.clone().tune(policy).frozen_encoder_ids().len(),
            frozen
        );
    }
}

#[cfg(feature = "training")]
#[test]
fn convnext_tuning_keeps_the_embedding_only_norm_frozen() {
    use crate::models::point::PointForward;

    let device = Device::flex().autodiff();
    let model =
        DinoPointConfig(DinoScale::ConvNextTiny).init_with_stride(PointStride::default(), &device);
    // The final stage owns 27 block and four downsampling parameters. The embedding norm
    // is outside the point decoder's computation for every policy.
    for (policy, frozen) in [
        (BackboneTuning::Frozen, 180),
        (BackboneTuning::Last(1), 149),
        (BackboneTuning::Last(4), 2),
        (BackboneTuning::All, 2),
    ] {
        assert_eq!(
            model.clone().tune(policy).frozen_encoder_ids().len(),
            frozen
        );
    }
}
