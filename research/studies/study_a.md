# research/studies/study_a.md — Study A: Vision

Plan §16.1, §16.6 · Track V (parallel, never blocks Studies B–D or G1–G5) · Milestones M0–M6 ·
Gate G6 · Entry script `research/experiments/study_a.py` · Status: draft

## Question and hypotheses

Can PlanFormer match or exceed Raster2Seq on a shared benchmark under the official protocol, and
what do knowledge distillation and gating contribute? The main scientific contribution of the
project does not depend on the answer; a negative result is reported as such.

- **H-A1:** The PlanFormer variant selected on the validation split reaches an official RoomF1 on
  the CubiCasa5K test split not worse than the reproduced Raster2Seq (EXP-A1) by more than the
  non-inferiority margin; superiority is claimed only if the paired interval excludes 0.
- **H-A2:** Distillation (feature, geometry, semantic) improves PlanFormer over no distillation.
- **H-A3:** Gating improves over ungated distillation.
- **H-A4 (descriptive):** The VLM refinement changes RoomF1; no direction is assumed and it is
  never assumed to be part of the published 88.7.

## Comparators

Raster2Seq original; the official VLM refinement as a separate system variant; Raster2Seq fairly
fine-tuned on own plans (only with cleared rights, OD-04); PlanFormer without KD; feature,
geometry and semantic KD; gating; the full pipeline evaluated separately. Same test images and
output taxonomy, comparable training data and compute budgets (GPU hours recorded), three seeds
per trained variant. Raster2Seq code and checkpoints are research only (ADR-011).

## Data and splits

CubiCasa5K with its official train / val / test split and official preprocessing (licence class
research only, to verify). Synthetic raster dataset `synthetic_v1`, split by building, test
frozen. ResBIM for evaluation only once its licence is checked. Registered real plans: test split
only, reported separately. Selection of the PlanFormer variant and all tuning on validation only.

## Primary metric and thresholds

Official RoomF1 on the CubiCasa5K test split, computed by the official evaluation code of the
pinned Raster2Seq checkout. The reproduced Raster2Seq value is reported next to the published
88.7 and is the comparator; an own metric is never set against the published number.
Non-inferiority margin 1.0 RoomF1 point; superiority if the lower bound of the paired 95 %
interval of the difference is above 0. **Frozen 16 Dec 2026 (OD-06, Study A part)**, before any
PlanFormer test score:

- **Primary:** geometry Room F1 (the published 88.7 is geometry only) of the PlanFormer
  configuration against the reproduced Raster2Seq 88.48 on the same 509 test images.
- **Secondary:** Room Semantic, Corner, Angle, window and door F1 (centre-line GT, the released
  variant alongside), each with its paired interval; none replaces the primary.
- **Selection rule:** among the configurations with three finished seeds, the highest mean val
  Room F1 (the tuned decode) is the finalist; within 0.1 point the higher mean of the five official
  val F1s decides. Only the finalist's three seeds are scored on test, each once.
- **Aggregation:** PlanFormer = mean of its three seeds in every bootstrap replicate.
- **Budget:** GPU hours per run are recorded; no configuration exceeds Raster2Seq's 35 GPU hours
  (seeds counted separately). A 512 px input variant is reported in its own row (val only),
  never selected.
- **Code:** `research/experiments/study_a_rooms.py` (paired grouped bootstrap, 10,000
  replicates over 398 test buildings; a house's floors are resampled together).

**Amendment, 16 Dec 2026, before any PlanFormer test score** (after an independent audit of the
pipeline; the primary metric, comparator, margin and selection rule are unchanged):

- **Claims.** "Outperforms Raster2Seq" only if the primary is superior. "On par" if it is only
  non-inferior. The published 88.7 stays next to the reproduced 88.48; `above_published` records
  whether PlanFormer's own 95 % interval lies above 88.7.
- **Margin rationale.** 1.0 Room F1 point is below the half-width of Raster2Seq's own 95 %
  building interval on this test set (about 1.1), so it is the smallest difference the 509
  images resolve.
- **Finalist enforced in code.**
  - Candidates are `rooms_convnext`, `rooms_dinov3_s` and `rooms_dinov3_b`.
  - `research/experiments/study_a_finalist.py` applies the selection rule to the val results and
    writes `research/studies/study_a_finalist.json`, with the sha256 of each selected run. That
    file is committed before any test run.
  - `planformer_rooms.py --test` refuses every other configuration, every seed outside
    `RUN_SEEDS` and any other weights.
  - `study_a_rooms.py` requires exactly the finalist's `RUN_SEEDS`.
  - Every other configuration, including ablations and the 512 input variant, is reported on val
    only.
- **Clusters.** 14 pairs of test images (24 images) repeat a layout across test buildings (`research/experiments/
  cubicasa_overlap.py`: the ground truth of one test image, submitted as the other's prediction,
  reaches Room F1 ≥ 90). Those buildings form one bootstrap cluster, and the per-run intervals
  in `test.json` resample buildings as well.
- **Secondary analyses**, all from the same single test pass. They are descriptive; the claims
  rest on the primary only.
  1. **Per seed:** F1, the paired interval, and whether each seed alone is non-inferior, plus
     the standard deviation over seeds.
  2. **Unseen layouts:** the same comparison on the 478 test images whose layout does not occur
     in train or val. 31 of 509 do occur: a train or val ground truth, submitted as the
     prediction, reaches Room F1 ≥ 90. Both methods train on the same split, so these images
     help both.
  3. **Inference variants of the same weights:**
     - one view instead of the 8 dihedral views
     - the untuned default decode instead of the val-tuned one

     Their effects are therefore reported like for like, and the `rooms_no_tta` retraining is
     dropped.
  4. **Evaluator options, both methods on the same predictions:** Raster2Seq's overlap filter
     switched on, and room match IoU 0.75 (unofficial).
  5. **Efficiency:** parameters, forward GFLOPs per view, and predict and decode seconds per
     image on the test GPU. Raster2Seq's official eval is timed on the same GPU.
- **Environment.** Colab installs the `uv.lock` versions (torch and torchvision as Colab provides
  them); every run folder keeps `environment.txt` (packages, CUDA, driver). The test hash
  covers the image bytes.

**Amendment, 17 Dec 2026, before any PlanFormer test score and before the finalist** (the
primary metric, comparator, margin, selection rule and seed aggregation are unchanged):

- **Two more candidates**, each one change against `rooms_convnext` with three seeds. The frozen
  rule chooses among all five candidates.
  - `rooms_dinov3_convnext_t`: the same ConvNeXt-T architecture with DINOv3 weights (distilled
    from the DINOv3 ViT-7B on LVD-1689M; `facebook/dinov3-convnext-tiny-pretrain-lvd1689m` at
    `10d30274`, DINOv3 licence).
  - `rooms_convnext_s`: torchvision ConvNeXt-S, ImageNet-1k.
  - Reason: the DINOv3 ViTs feed the decoder from stride 16 only and trail ConvNeXt-T on val
    (ViT-S/16 90.75 against 92.04 Room F1). A DINOv3 encoder with the same four-stage pyramid
    separates pretraining from architecture; ConvNeXt-S tests encoder scale.
  - Disclosed: the val results of the first candidates were known when these were added. No
    test score existed, and the test decides alone.
- **Secondary analysis 6, seed ensemble.**
  - The finalist's three seeds act as one model: their class and map probabilities are averaged
    over seeds and the 8 views, and one decode is tuned on val by the same coordinate search.
  - It is scored on test once, after the seeds (`research/experiments/planformer_rooms_ensemble.py`).
  - It is paired against the reproduced Raster2Seq like the other rows and reported with its
    threefold cost. It never replaces the primary (the mean of seeds).
- **Robustness to print and scan effects, val only.**
  - `rooms_scan`: `rooms_convnext` with line and paper tone, resolution loss, blur, noise and
    JPEG on half of the training images (`ROOM_SCAN_P`, `ROOM_SCAN`).
  - Every finished candidate run and `rooms_scan` are scored on three fixed degraded copies of
    val (`ROOM_DEGRADE`: light, medium, strong; the geometry is unchanged, so the ground truth
    is the clean one): `planformer_rooms.py --degraded`, `val_degraded.json`. Never on test.
- **Run order.** The Colab session trains the candidates first, then the test and the ensemble,
  then the val-only variants, so that a session ending early costs ablations, not the test.

**Protocol facts (checked 16 Dec 2026 against the paper v3, the code at
`d938188027cd4f2bed9f95c883e5cc6d80b507f5` and the checkpoints at
`58e66d2887a581e4c9750a905872901ea92e4318`).**

- **Room F1 88.7 is geometry only.** Raster2Seq's room-type-aware "Room Semantic" F1 is 63.8, and
  its window and door F1 is 77.8 (RoomFormer: 63.0 and 78.5).
  - Published test P/R/F1: Room 89.3 / 88.0 / 88.7, Corner 61.0 / 57.8 / 59.4, Angle 38.4 / 36.4 / 37.4.
  - Room Semantic and window and door F1 are reported as secondary metrics next to the primary
    one, never instead of it.
- **Scoring frame.** Everything is scored on the 256 × 256 resized and padded frame
  (`ResizeAndPad`), with the classes Outdoor, Kitchen, Living Room, Bed Room, Bath, Entry,
  Storage, Garage, Undefined, Window and Door.
  - A room counts when its mask IoU is > 0.5. Matching is greedy: each GT room takes its best
    prediction.
  - A corner counts within 10 px; an angle counts within 5° at a matched corner.
  - Precision and recall are averaged per scene, and F1 is computed from those averages.
- **Data.** The official preprocessing (`data_preprocess/cubicasa5k/run.sh`) defines the test
  images; both methods read the same exported files (`research/datasets/cubicasa5k.py`).
- **PlanFormer's input.** It sees the same 256 × 256 image as Raster2Seq; it may upsample
  internally. A variant that reads a 512 rendering of the same crop is reported separately, as
  Raster2Seq's own 512 variant is.
- **PlanFormer rooms.** They come from the dense room stage: room-type, boundary, corner and
  opening maps, decoded into polygons and averaged over the 8 flips and rotations.
  - Decoding parameters are tuned on val only.
  - The query decoder (PF-20 to PF-26) remains the route for lines and annotations.
- **Compute.** Raster2Seq's own training takes about 35 GPU hours (two stages on one A6000).
  PlanFormer's budget per run is recorded next to it.

## Secondary metrics

Polygon IoU, corner precision / recall, angle error, wall and opening precision / recall, missed
and invented objects, inference time on the same hardware. Metric (metre) errors only where a
common metric input and ground truth exist (synthetic, EXP-A7); Raster2Seq alone gives no absolute
dimension guarantee. PlanFormer alone is evaluated separately from solver and auditor.

## Exclusion rules

Images dropped by the official preprocessing are dropped for every method, and the list is
published. A failed inference is an empty prediction (counts against the method), never an
exclusion. No image is excluded after the test split is frozen.

## Statistics

RoomF1 is dataset-level: the paired interval resamples test buildings (a house with several
floors is one unit) and recomputes RoomF1 for both methods in each replicate, 10,000 replicates.
Trained variants: mean and range over three seeds; the comparison uses the pre-registered seed
aggregation (mean of seeds). Shared rules: [README](README.md).

## Reporting

Main table with reproduced and published Raster2Seq values, every variant with its compute
budget and licence, paired intervals, failure cases with images, inference times. Synthetic,
public and real results in separate tables. If PlanFormer does not beat Raster2Seq, this is
reported plainly.

## Experiments

- **EXP-A1** Raster2Seq original on CubiCasa5K under the official protocol: pinned checkout and checkpoint, official preprocessing and evaluation, reproduced RoomF1 against the published 88.7.
- **EXP-A2** Raster2Seq with the official VLM refinement as a separate variant, pinned CLI version and fixed refinement budget, same test images as EXP-A1.
- **EXP-A3** Raster2Seq fine-tuned on own synthetic plans with the PlanFormer compute budget, only after written clearance (OD-04).
- **EXP-A4** PlanFormer without KD on CubiCasa5K and `synthetic_v1`, three seeds.
- **EXP-A5** PlanFormer with feature, geometry and semantic KD, each alone and combined, three seeds.
- **EXP-A6** PlanFormer with KD gating, three seeds.
- **EXP-A7** Full pipeline (PlanFormer, solver, auditor) on `synthetic_v1` with metric errors against ground truth, reported apart from vision-only results.
- **EXP-A8** Out-of-distribution check on ResBIM (if licensed) and registered real plans, reported separately.

## Tasks

- [x] **STA-01** `M0` Pin the Raster2Seq checkout, checkpoint hash, preprocessing and evaluation code and record them here · 16 Dec 2026: Protocol facts above
- [ ] **STA-02** `M1` Confirm the licence classes of CubiCasa5K and ResBIM in research/datasets/registry.py before first use
- [ ] **STA-03** `M2` Run EXP-A1 on validation, then test; report the reproduction gap to 88.7 before any comparison
- [x] **STA-04** `M2` Freeze this protocol: primary metric, margin, variant-selection rule, compute budget per variant (OD-06) · 16 Dec 2026: frozen for the room stage on CubiCasa5K (above); KD variants (EXP-A5, EXP-A6) keep the same rule
- [ ] **STA-05** `M2` Pin the VLM refinement version and budget in research/baselines/raster2seq.py before EXP-A2
- [ ] **STA-06** `M3` Run EXP-A2 and EXP-A4 to EXP-A6 from frozen configurations as far as sound; freeze the runs
- [ ] **STA-07** `M3` Select the PlanFormer variant on validation by the frozen rule, then evaluate it once on test
- [ ] **STA-08** `M3` Study A table with paired intervals and failure cases (G6), including a negative result if it occurs
- [ ] **STA-09** `M4` Paper inputs from frozen Study A runs only
- [ ] **STA-10** `M5` EXP-A3 if clearance exists (OD-04) and EXP-A8 on ResBIM and real plans
- [ ] **STA-11** `M6` Final benchmark comparisons on extended data and EXP-A7 full pipeline
