# Beyond YOLO

Research snapshot, 1 January 2027 · [Montgomery at d390e8d](https://github.com/boquila/montgomery/tree/d390e8de17ebb3abde932a5589ee69341e5b5f4c) · [Currently supported models](../README.md#supported-models)

**I would build EfficientViT-SAM-L0 first.** A user could run YOLOX on the
[dog and bicycle photo](dog_bike_man.jpg), select the dog box and click the bicycle to exclude
it from the mask. The same model could start from a DINOv3 point or a hand-drawn box for an
object no detector recognizes. One port would make several existing models useful for annotation.

**My second pick is BioCLIP 2.** A field team could change its species checklist without training
a classifier. **My longer-term bet is OWLv2** because text queries could supply the boxes for that
first mask workflow. I'd prototype these in that order. If the priority is a compact model
that fits an existing API, I'd start with [EfficientViT-B1](#7-efficientvit-b1).

I ranked [RF-DETR Nano](#8-rf-detr-nano) eighth despite its strong benchmark. It would give
Montgomery a different way to find the same COCO classes. The first three picks change which
objects users can ask about or what they can do with a prediction.

## Ranked proposals

I ranked these by what a user gains over the current catalog, how many workflows benefit, and
how convincingly we can test a native Rust/Burn port. New input types, large working sets and
unclear checkpoint terms count against a candidate. The order is my judgment. The scores below
come from upstream evaluations on different tasks and datasets.

| Rank | Proposal | What a user could do | Main risk |
| ---: | --- | --- | --- |
| 1 | [EfficientViT-SAM-L0](#1-efficientvit-sam-l0) | Correct a mask with a click | Prompt and image coordinates differ |
| 2 | [BioCLIP 2](#2-bioclip-2) | Identify species from a local checklist | A missing species can look like a confident match |
| 3 | [OWLv2 B/16](#3-owlv2-b16) | Find objects by typing short phrases | Attention memory and tokenizer parity |
| 4 | [XFeat](#4-xfeat) | Match landmarks between photos | Subpixel sampling and repetitive textures |
| 5 | [MegaDetector V6 Compact](#5-megadetector-v6-compact) | Find animals before running SpeciesNet | Missed animals and release terms |
| 6 | [RTMPose-m](#6-rtmpose-m) | Locate paws, eyes and joints per mammal | Crop errors propagate to every joint |
| 7 | [EfficientViT-B1](#7-efficientvit-b1) | Label 150 kinds of scene content | Projecting many classes at full resolution |
| 8 | [RF-DETR Nano](#8-rf-detr-nano) | Run a general transformer detector | Small accuracy gain for its footprint |
| 9 | [EoMT-S](#9-eomt-s) | Separate individual animals and label the background | Changes inside DINOv3 and a gated base |
| 10 | [Depth Anything 3 Small](#10-depth-anything-3-small) | Recover scene geometry from overlapping photos | Unknown scale and false camera motion |
| 11 | [TAPNext++](#11-tapnext) | Follow a clicked point through video | Per-stream state and drift |
| 12 | [docTR CRNN](#12-doctr-crnn) | Read cropped specimen codes | Requires a good crop and supported alphabet |

These are inference proposals. I checked source, release metadata and file availability.
I did not download or run the weights. [Checkpoint links and terms](#checkpoint-inventory)
appear below. All experiments are proposed, including the CPU and GPU comparisons.

In the results below, AP means average precision, IoU measures overlap as intersection divided
by union, and pose AUC summarizes the fraction of estimates within an angular error threshold.
Compare scores only when the task, split and inputs match.

## 1. EfficientViT-SAM-L0

**Why this one.** With the same ViTDet box prompts, L0 scored 45.7 COCO mask AP at 34.8M
parameters, close to SAM-H's 46.5. Small-object AP was 28.2 versus 30.8. That gap matters for
distant animals. The paper's click comparison uses XL1, so L0's interactive quality is still
an open question. [Paper, tables 2 and 5](https://arxiv.org/html/2402.05008v1#S4.T2)
· [Released variants](https://huggingface.co/mit-han-lab/efficientvit-sam)

**First port.** Encode one image, cache its 256 × 64 × 64 features (4 MiB in FP32), then
accept boxes and positive or negative clicks. Return candidate `InstanceMask` values and predicted
IoU. Keep the session separate from [`Segmenter`](../src/runtime.rs), which requires a detector,
coefficients and prototypes. The [L0 predictor](https://github.com/mit-han-lab/efficientvit/blob/de7d7733cc0329f391b33f1f459271562ec27bd5/efficientvit/models/efficientvit/sam.py)
resizes the image's long side to 512 but transforms prompts on a separately rounded 1024 canvas.
Upsample logits, remove padding and restore source size before thresholding at zero.

**Deciding test.** Replay [published box prompts](https://huggingface.co/mit-han-lab/efficientvit-sam/tree/main/source_json_file)
and compare embeddings, candidate scores and masks to the reference. Then measure mask IoU after
one, three and five clicks on small and large objects separately. Time the first image and each
subsequent edit. If edits fail to improve small objects, test higher resolution before adding video.
For the annotation decision, have reviewers label comparable images with and without assistance.
Randomize which workflow they use first. I'd adopt L0 if it lowers median time per accepted mask
without reducing agreement with independently drawn masks.

## 2. BioCLIP 2

**Why this one.** [SpeciesNet](EFFICIENTNETV2_PLAN.md) already supplies 2,498 fixed labels.
BioCLIP 2 ViT-L/14 can rank a new list of taxa from text alone. On five balanced
[IDLE-OO camera-trap subsets](https://huggingface.co/datasets/imageomics/IDLE-OO-Camera-Traps),
its mean zero-shot top-1 was 53.9% versus 29.5% for generic CLIP ViT-L/14. Individual subsets
ranged from 42.6% to 68.5%. The study didn't compare SpeciesNet.
[Table 6](https://arxiv.org/html/2505.23883v1#A6.T6) · [BioCLIP 2.5 Huge](https://huggingface.co/imageomics/bioclip-2.5-vith14#results)
raises the mean to 58.7% at the cost of a [3.94 GB checkpoint](https://huggingface.co/imageomics/bioclip-2.5-vith14/tree/main).

**First port.** At conversion, encode each name with multiple templates, normalize the vectors,
average and normalize again. Pack the ordered list, template provenance, text vectors, learned
logit scale and image tower. At runtime use a 224 px bicubic short-edge resize, center crop and
CLIP normalization. Score the normalized image against the list and reuse `predict_classification`.
A thousand 768-dimensional FP32 vectors take 2.93 MiB. Changing names requires repacking.
[OpenCLIP evaluation](https://github.com/Imageomics/bioclip-2/blob/49e1cf50e0341ed41d13353d23cbf963bdb1293a/src/evaluation/classification.py#L134-L195)
· [Input profile](https://huggingface.co/imageomics/bioclip-2/blob/main/open_clip_config.json)

**Deciding test.** Hold out camera sites. Compare top-five sets and logits to OpenCLIP, shuffle
the list, then compare top-1 and per-species recall with SpeciesNet on their shared labels using
the same crops. Include empty frames and species absent from the list. Report confident wrong
answers separately. A softmax over a shortlist only measures preference among those candidates.

## 3. OWLv2 B/16

**Why this one.** Search a folder for “bicycle”, “camera trap” or “fallen tree” and pass reviewed
boxes to the mask session. Google's ST/FT ensemble checkpoint scores 43.9 box AP and 40.5 rare-class
AP on LVIS. The [Scenic results](https://github.com/google-research/scenic/blob/main/scenic/projects/owl_vit/README.md#pretrained-checkpoints)
include LVIS-base fine-tuning and an [evaluation with multiple prompt templates](https://github.com/google-research/scenic/blob/main/scenic/projects/owl_vit/evaluator.py).
Expect different results from a single phrase. I'd consider [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO)
for locating phrases inside longer captions.

**First port.** Accept an ordered prompt list and use its indices as detection class IDs. Test
precomputed text vectors first, then add offline CLIP tokenization and cache the text encoder's
output per checkpoint and list. The [tokenizer](https://huggingface.co/google/owlv2-base-patch16-ensemble/blob/main/tokenizer_config.json)
allows 16 text tokens. Match the [Transformers processor](https://github.com/huggingface/transformers/blob/v4.57.1/src/transformers/models/owlv2/image_processing_owlv2.py)
on square padding, resize and the sigmoid of each patch's strongest query logit. Keep objectness
separate. Map boxes through the padded square and clip to source edges.

**Deciding test.** At 960², materializing 12 × 3,601² FP32 attention scores takes about 594 MiB
for one image. Measure WGPU peak memory before investing in the full text path. Compare token IDs,
boxes and scores with swapped prompts, missing objects and a portrait frame. Track false positives
per image along with recall on locally important categories missing from COCO.

## 4. XFeat

**Why this one.** Match stable landmarks to flag a camera that shifted overnight. This adds
point-to-point correspondence to [DINOv3's image and patch features](DINOV3_PLAN.md). On
MegaDepth-1500, sparse XFeat with 4,096 keypoints and mutual nearest neighbors scored 56.4
relative pose AUC at 10°, ahead of ORB at 27.6 and behind DISK at 65.9.
[Paper, table 1](https://arxiv.org/html/2404.19174v1#S4.T1)
· [Independent reproduction](https://arxiv.org/abs/2608.09519) found differences between the
paper and released graph. Start with the released sparse path and leave semi-dense refinement out.

**First port.** Return source XY, reliability and a normalized 64-value descriptor per keypoint.
The [extractor](https://github.com/verlab/accelerated_features/blob/e92685f57f8318b18725c5c8c0bd28c7fe188d9a/modules/xfeat.py)
rounds both dimensions down to multiples of 32 and uses nearest, bilinear and bicubic sampling
for different outputs. Burn's pinned [grid sampler](https://github.com/tracel-ai/burn/blob/2db22fed16ca38249ae7763d6ac42626e2024e1c/crates/burn-std/src/ops.rs#L546-L551)
exposes nearest and bilinear. Prototype bicubic sampling at selected points and check border
values. Compute similarities in blocks to avoid a 64 MiB all-pairs FP32 matrix at 4,096 points.

**Deciding test.** Compare matches with upstream and measure reprojection error on a known planar
warp. Include unrelated scenes, blank sky and repeated fencing. Require geometrically consistent
matches before reporting camera movement. Compare against ORB on real day/night pairs.

## 5. MegaDetector V6 Compact

**Why this one.** For a wildlife deployment, I'd prioritize `MDV6-apa-rtdetr-c` over a generic
COCO detector. Its three labels are animal, person and vehicle. Send animal crops directly to
`speciesnet-crop`, retaining the original frame and box for review. [Microsoft's table](https://microsoft.github.io/MegaDetector/model_zoo/)
reports 81.1% animal recall and 91.0% mAP at IoU 0.50 for the 20M-parameter variant. It doesn't
specify a reproducible split and recall threshold. Treat those numbers as a reason to test locally.

**First port.** Pin the exact `apa` release. The similarly named `MDV6-rtdetr-c` is a different
variant. [PyTorch-Wildlife](https://github.com/microsoft/Biodiversity/blob/pw_v1.3.0/PytorchWildlife/models/detection/rtdetr_apache/rtdetr_apache_base.py#L38-L101)
uses RT-DETRv2 R18vd, prefers the EMA state when present and stretches to 640². Restore XYXY
with independent horizontal and vertical scales. Check wide frames in both single and batch paths.

**Deciding test.** On held-out sites, compare against the existing detector used for triage.
At the same number of false alerts per 1,000 empty frames, how many animal events does each miss?
Break out night, partial and distant sightings. Then measure correct species per event including
missed detections. Resolve the [weight terms](#checkpoint-inventory) before publishing a pack.

## 6. RTMPose-m

**Why this one.** Follow the pose of each mammal in a group. Montgomery's point detector returns
unlabelled centers. The [AP-10K model](https://github.com/open-mmlab/mmpose/blob/759b39c13fea6ba094afc1fa932f51dc1b11cbf9/configs/animal_2d_keypoint/rtmpose/ap10k/rtmpose_ap10k.md)
returns 17 named landmarks per animal. It scores 72.2 keypoint AP on AP-10K validation with
annotated boxes and flip testing. [ViTPose++](https://github.com/ViTAE-Transformer/ViTPose#animal-datasets-ap10k-apt36k)
reports test-set results, so those numbers can't settle a head-to-head choice.

**First port.** Take user or detector boxes, record the padded affine crop and run
[CSPNeXt and the RTMCC head](https://github.com/open-mmlab/mmpose/blob/759b39c13fea6ba094afc1fa932f51dc1b11cbf9/configs/animal_2d_keypoint/rtmpose/ap10k/rtmpose-m_8xb64-210e_ap10k-256x256.py)
at 256². For each joint, decode separate 512-bin X and Y distributions. Undo the crop and return
source XY, joint name and score grouped by input box. Preserve the checkpoint's left/right mapping
when averaging flipped logits.

**Deciding test.** Compare both axes before decoding on the dog fixture, a mirrored crop and
overlapping animals. Repeat validation with predicted boxes to expose the detector's cost in
accuracy. Time one and eight animals per image. Pose inference scales with the number of crops.

## 7. EfficientViT-B1

**Why this one.** This is the lowest-risk way I see to broaden an existing dense task. Go from
the current 19 Cityscapes street classes to 150 ADE20K classes including grass, river and mountain.
[MIT HAN Lab](https://github.com/mit-han-lab/efficientvit/blob/de7d7733cc0329f391b33f1f459271562ec27bd5/applications/efficientvit_seg/README.md)
reports 42.84 mean IoU with 4.8M parameters versus B2's 45.94 with 15M. B1 also exercises
[attention blocks](https://github.com/mit-han-lab/efficientvit/blob/de7d7733cc0329f391b33f1f459271562ec27bd5/efficientvit/models/efficientvit/backbone.py)
used in the L0 family. The stage configurations differ.

**First port.** Reuse `Dense::predict_map` and `SemanticMask`. Override the Cityscapes
[label default](../src/artifact.rs) and YOLO26 input geometry. The [ADE20K evaluator](https://github.com/mit-han-lab/efficientvit/blob/de7d7733cc0329f391b33f1f459271562ec27bd5/applications/efficientvit_seg/eval_efficientvit_seg_model.py)
sets the short side to 512, rounds the long side up to a multiple of 32 and applies ImageNet
normalization. Ignore annotation zero and map labels 1–150 to IDs 0–149. Use
[bicubic interpolation](https://github.com/mit-han-lab/efficientvit/blob/de7d7733cc0329f391b33f1f459271562ec27bd5/efficientvit/models/utils/network.py#L40-L54)
directly from logits to source size before selecting classes.

**Deciding test.** Check stride-8 logits, boundaries and final IDs on odd-sized portraits and
panoramas. A 1920 × 1080 × 150 FP32 buffer costs 1.16 GiB. Project classes in blocks, retain the
running winner and verify identical IDs including ties against the full-volume reference.

## 8. RF-DETR Nano

**Why this one.** My pick for a general-purpose transformer detector. On all 5,000 COCO val2017
images, [Roboflow](https://github.com/roboflow/rf-detr/blob/d6a8ef5795c74122a479916dceddc9c1ca127558/docs/learn/benchmarks.md#detection)
reports 48.4 box AP for Nano at 384² versus 47.7 for YOLO26-S at 640². That's 0.7 AP for
30.5M versus 9.4M deployed parameters. Their T4 TensorRT FP16 speeds tell us little about WGPU.
If size matters more, the same table gives [D-FINE-N](https://github.com/Peterande/D-FINE/tree/c09540b2475cc6eff45b1e1322bbb28eea19bb26)
42.7 AP at 3.8M.

**First port.** Reuse `Detector`, add square resize with per-axis projection and implement the
[windowed ViT and two-layer deformable decoder](https://huggingface.co/Roboflow/rf-detr-nano/blob/main/config.json).
Compare zero-padded bilinear [sampling](https://github.com/huggingface/transformers/blob/bca8e2bce57fcb10b418a54c37b8585d35449c16/src/transformers/models/rf_detr/modeling_rf_detr.py#L828-L834)
at borders on Flex and WGPU. The [reference processor](https://github.com/huggingface/transformers/blob/bca8e2bce57fcb10b418a54c37b8585d35449c16/src/transformers/models/rf_detr/image_processing_rf_detr.py#L550-L660)
takes the top 300 query/class pairs after sigmoid without NMS. Test its strict score threshold
against [our inclusive comparison](../src/postprocess/scores.rs) and verify sparse COCO IDs
(dog is 18 upstream).

**Deciding test.** Compare the detector against YOLO26-S on the same small-object and crowded
images. Require a clear recall, latency or memory advantage on a target device before adding
larger scales. I'd defer a second general detector if the only gain is architectural variety.

## 9. EoMT-S

**Why this one.** Give every animal its own segment ID while also labeling the surrounding grass
and sky. [EoMT's DINOv3 releases](https://github.com/tue-mps/eomt/blob/aa017c34afbe023de9462b17ae6067b52fef9867/model_zoo/dinov3.md)
report 47.2 panoptic quality on COCO at 640² for Small and 53.1 for Base. Small tests whether
the existing ViT-S/16 implementation can support panoptic outputs.

**First port.** Combine the published delta with the matching DINOv3 base at conversion.
[EoMT](https://github.com/tue-mps/eomt/blob/aa017c34afbe023de9462b17ae6067b52fef9867/models/eomt.py#L145-L185)
inserts [200 queries before the last three blocks](https://github.com/tue-mps/eomt/blob/aa017c34afbe023de9462b17ae6067b52fef9867/configs/dinov3/coco/panoptic/eomt_small_640_2x.yaml).
[Montgomery's rotary code](../src/models/dinov3/mod.rs) skips a fixed five prefix tokens.
It must skip 205 after insertion. Return a segment-ID map, a table of classes and instances,
and an explicit void value.

**Deciding test.** Compare tensors around query insertion, then match segments by class and
overlap since numeric IDs can differ. Check that two dogs stay separate and disconnected grass
regions share an ID. Regression-test the original DINOv3 embeddings and point paths.

## 10. Depth Anything 3 Small

**Why this one.** Recover relative depth, confidence, camera intrinsics and poses from two
overlapping views of a static scene. This could support point clouds. The [paper, table 2](https://arxiv.org/html/2511.10647v1#S7.T2)
reports relative pose AUC at 3° of 30.6 for Small versus 60.1 for Base on DTU. That evaluation
used 22 scans with 49 views each. Two-photo accuracy remains unproven.

**First port.** Start with two ordered images and a separate geometry result. [`DepthMap`](../src/lib.rs)
promises meters, and the [Small checkpoint](https://huggingface.co/depth-anything/DA3-SMALL) predicts
relative depth. Its [DINOv2-based graph](https://huggingface.co/depth-anything/DA3-SMALL/blob/main/config.json)
alternates attention within and across views and adds dense and camera heads. Keep track of
intrinsics through resize. Bound the number of views because global attention grows quadratically.

**Deciding test.** Compare relative pose, depth after scale alignment and reprojection of known
landmarks against upstream. Also test a real tripod zoom with zero translation.
[Independent work](https://arxiv.org/abs/2612.46169) found that focal-length errors can produce
apparent camera motion. A faithful port can still be wrong about the scene.

## 11. TAPNext++

**Why this one.** A user could click a bird's bill and follow that point across frames, including
periods when it's hidden. The [released 256² checkpoint](https://github.com/google-deepmind/tapnet/blob/ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b/tapnet/tapnextpp/README.md)
scores 65.6 average Jaccard and 92.0% occlusion accuracy on TAP-Vid DAVIS
[First](https://github.com/google-deepmind/tapnet/blob/ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b/tapnet/tapvid/README.md),
which starts each query at first visibility. If users only need persistent IDs on detections,
I'd start with [ByteTrack](https://github.com/FoundationVision/ByteTrack) instead.

**First port.** Accept decoded RGB frames in a stream session with start, step and reset.
Preserve point order, source XY and visibility. Follow the [wrapper's coordinate conversion](https://github.com/google-deepmind/tapnet/blob/ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b/tapnet/tapnextpp/votsp2026/model.py)
to time, Y, X. For 64 queries, I estimate 153 MiB just for FP32 state from the
[12 layers](https://github.com/google-deepmind/tapnet/blob/ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b/tapnet/tapnext/tapnext_torch.py)
× 1,088 tokens × 768 channels × [four cached values](https://github.com/google-deepmind/tapnet/blob/ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b/tapnet/tapnext/tapnext_lru_modules.py)
× four bytes. Weights and temporary activations add to that.

**Deciding test.** Check position, visibility logits and state at the first frame and after
occlusion. Replay hundreds of frames, measure drift and peak memory, then reset and verify
the same tracks. I'd wait for a concrete video use case before committing to this API.

## 12. docTR CRNN

**Why this one.** Reading a cropped specimen code would connect an image to a field record.
The [docTR benchmarks](https://github.com/mindee/doctr/blob/5da20de3542a21d06d9a86138281a363f2ce7da7/docs/source/models/recognition.md)
give the 2.1M-parameter MobileNetV3 Small recognizer 87.25% exact word accuracy on FUNSD
and 93.91% on CORD. PARSeq scores 88.53% and 95.56% with 23.8M parameters. Neither benchmark
measures specimen codes or locating text in a full image.

**First port.** Accept one upright word crop, [preserve aspect ratio and pad](https://github.com/mindee/doctr/blob/5da20de3542a21d06d9a86138281a363f2ce7da7/doctr/models/recognition/zoo.py)
to 32 × 128. Use MobileNetV3, bidirectional LSTMs and [greedy CTC decoding](https://github.com/mindee/doctr/blob/5da20de3542a21d06d9a86138281a363f2ce7da7/doctr/models/recognition/crnn/pytorch.py).
Pack the ordered French vocabulary and final blank index. Collapse repeated predictions before
removing blanks. Return the string and word confidence.

**Deciding test.** Compare character logits and exact strings on repeated digits, leading zeros,
hyphens, accents and empty crops. Measure whole-code accuracy on real tags before considering
a separate text detector. One bad digit can associate a photo with the wrong specimen.

## What would change the ranking

- **Video masks.** If the goal is to outline a moving animal through a whole clip, I'd move
  [EdgeTAM](https://github.com/facebookresearch/EdgeTAM#license) ahead of the still-image L0 port.
  Its code and weights carry Apache-2.0 terms. [SAM 3](https://github.com/facebookresearch/sam3)
  also supports concept prompts, but requires checkpoint access and a larger first integration.
- **Text-driven scene maps.** For requests like “show all water pixels”, investigate
  [DINOv3 dino.txt](https://github.com/facebookresearch/dinov3#pretrained-heads---zero-shot-tasks-with-dinotxt)
  ahead of OWLv2. It builds on ViT-L/16 and needs extra vision and language weights to align
  text with patches. Existing DINOv3 embeddings alone can't answer that query.
- **Research-only deployments.** [DEIMv2](https://github.com/Intellindust-AI-Lab/DEIMv2/blob/main/LICENSE.md),
  [Mask2Former](https://github.com/facebookresearch/Mask2Former/blob/main/MODEL_ZOO.md#license)
  and [CoTracker3](https://huggingface.co/facebook/cotracker3) are useful comparators for detection,
  panoptic segmentation and tracking. Their published noncommercial restrictions make me less
  inclined to prioritize them for general distribution.

## Checkpoint inventory

Sizes are rounded decimal downloads from file metadata or HTTP headers. They say little about
runtime memory or final Burnpack size. Links identify the intended checkpoint. License entries
describe upstream declarations. Check the exact release and required notices before distributing
converted weights. Montgomery remains [AGPL-3.0](../LICENSE).

| Candidate | Upstream file | Size | Weight terms and caveats |
| --- | --- | ---: | --- |
| EfficientViT-SAM-L0 | [efficientvit_sam_l0.pt](https://huggingface.co/mit-han-lab/efficientvit-sam/blob/a2f0c5929196a13ef1ffc9338d3f9e482e1e0e68/efficientvit_sam_l0.pt) | 139 MB | Apache-2.0 model card |
| BioCLIP 2 | [open_clip_model.safetensors](https://huggingface.co/imageomics/bioclip-2/blob/2957b322090f9cb17ae72c71981c7218a28d81e0/open_clip_model.safetensors) | 1.71 GB | MIT model card, both towers included |
| OWLv2 B/16 ST/FT ensemble | [model.safetensors](https://huggingface.co/google/owlv2-base-patch16-ensemble/blob/cfd3195ba4ea9592eec887ded089f4c08eff231d/model.safetensors) | 620 MB | [Apache-2.0 for code and checkpoints](https://github.com/google-research/scenic/blob/main/scenic/projects/owl_vit/README.md#license). Also pin vocabulary and merges. |
| XFeat | [xfeat.pt](https://github.com/verlab/accelerated_features/blob/e92685f57f8318b18725c5c8c0bd28c7fe188d9a/weights/xfeat.pt) | 6.25 MB | [Apache-2.0 repository](https://github.com/verlab/accelerated_features/blob/main/LICENSE). [Weight clarification pending](https://github.com/verlab/accelerated_features/issues/123). |
| MegaDetector | [MDV6-apa-rtdetr-c.pth](https://zenodo.org/records/15398270) | 322 MB | [Microsoft](https://microsoft.github.io/MegaDetector/model_zoo/) lists Apache-2.0 for this variant. The multi-model Zenodo record says CC BY 4.0. Reconcile before distribution. |
| RTMPose-m AP-10K | [256², 210 epochs, 7a041aa1](https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-m_simcc-ap10k_pt-aic-coco_210e-256x256-7a041aa1_20230206.pth) | 54.7 MB | [Apache-2.0 code](https://github.com/open-mmlab/mmpose/blob/main/LICENSE). Confirm checkpoint terms separately. |
| EfficientViT-B1 | [efficientvit_seg_b1_ade20k.pt](https://huggingface.co/han-cai/efficientvit-seg/blob/cf3ccaf9cbaf670a2cb283612773546824ca0aa1/efficientvit_seg_b1_ade20k.pt) | 19.3 MB | Apache-2.0 model card |
| RF-DETR Nano | [model.safetensors](https://huggingface.co/Roboflow/rf-detr-nano/blob/9f201577d9415f0378084748d27e68586e6b3600/model.safetensors) | 122 MB | Apache-2.0 for Nano. Terms vary by scale. |
| EoMT-S | [pytorch_model.bin](https://huggingface.co/tue-mps/coco_panoptic_eomt_small_640_dinov3/blob/2dbe1be6eea2b778e8385ddd1d038880c03be6f0/pytorch_model.bin) | 93.5 MB | MIT-tagged delta only. Obtain [ViT-S/16 LVD-1689M](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m) separately under the [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). |
| Depth Anything 3 Small | [model.safetensors](https://huggingface.co/depth-anything/DA3-SMALL/blob/e08cab65ca0ec38e7826075418411ab90cab4da3/model.safetensors) | 137 MB | Apache-2.0 for Small |
| TAPNext++ 256 | [tapnextpp_ckpt.pt](https://storage.googleapis.com/dm-tapnet/tapnextpp/tapnextpp_ckpt.pt) | 2.53 GB | [Apache-2.0 checkpoint](https://github.com/google-deepmind/tapnet/blob/ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b/tapnet/tapnextpp/README.md#license) |
| docTR MobileNetV3 Small | [crnn_mobilenet_v3_small_pt-3b919a02.pt](https://github.com/mindee/doctr/releases/download/v0.3.1/crnn_mobilenet_v3_small_pt-3b919a02.pt) | 8.42 MB | [Apache-2.0 code](https://github.com/mindee/doctr/blob/main/LICENSE). Confirm terms for this release asset. |

## How I would evaluate a port

1. **Establish the reference.** Follow the [bring-up guide](MODEL_BRINGUP.md) for one scale.
   Record the upstream revision, source digest, preprocessing, labels and license. Load the
   trusted checkpoint strictly before writing the graph. Use the locked tools environment and
   store reference data under `.montgomery-local/`. The [converter](../tools/export_checkpoint_state.py)
   needs an explicit SafeTensors reader for several proposals and support for nested state such
   as MegaDetector's `ema.module`.
2. **Prove the riskiest operation first.** Compare a small FP32 example on Flex and WGPU to the
   upstream implementation. Then check preprocessed pixels, intermediate tensors and decoded
   predictions. Repeat after reloading the FP16 `.bpk`. Include a non-square image and an empty
   or absent-target example. For interactive tasks, replay identical user inputs.
3. **Protect existing models.** Append serialized IDs after the existing [`WireModelId`](../src/catalog.rs)
   entries. Inserting a family in the first macro group would shift DINOv3 and EfficientNetV2
   indices. Preserve the current [prediction contracts](../src/lib.rs) and add separate entry
   points for extra inputs such as prompts, image pairs and video state.
4. **Test the user benefit.** Use a fixed held-out set and the relevant baseline above. Record
   dataset split, hardware, precision, input shapes, peak memory, cold start and warm median
   and p95 latency in release builds. Separate preprocessing, model and decoding costs. Report
   first-use and cached performance separately. Decide on more scales, training and ONNX export
   only after the first native pack passes parity and improves the intended workflow.
