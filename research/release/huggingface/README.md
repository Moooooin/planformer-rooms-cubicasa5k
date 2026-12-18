# research/release/huggingface — Hub release of the PlanFormer room stage

Study A · Track V · research only (CubiCasa5K is CC BY-NC-SA 4.0)

## Purpose

Turn one finished, tested room run into a self-contained Hugging Face model folder: weights,
configuration, standalone inference code, model card, licence and citation. The export only
writes a local folder. Creating the Hub repository and uploading it is the owner's step, after
reviewing the folder.

## Files

| file | content |
|---|---|
| [export.py](export.py) | Checks the run, writes the folder, runs the equivalence check |
| [planformer_rooms.py](planformer_rooms.py) | Standalone inference copied into the release (no trajanos import) |

## Encoders

Every pretrained `ROOM_BACKBONE` of the room stage exports without code changes. The
standalone RoomNet has trajanos' parameter names, so the registered weights load strictly, and
`model.safetensors` holds the whole fine-tuned encoder: nothing is downloaded at load time.

| `ROOM_BACKBONE` | experiment | initial weights | licence of the initial weights | code at runtime | extra `config.json` settings |
|---|---|---|---|---|---|
| `convnext_tiny` | `rooms_convnext` | torchvision `ConvNeXt_Tiny_Weights.IMAGENET1K_V1` | BSD 3-Clause (ImageNet-1k) | torchvision | none |
| `convnext_small` | `rooms_convnext_s` | torchvision `ConvNeXt_Small_Weights.IMAGENET1K_V1` | BSD 3-Clause (ImageNet-1k) | torchvision | none |
| `dinov3_convnext_tiny` | `rooms_dinov3_convnext_t` | `DINOV3_CONVNEXT_HUB` (pinned revision, gated) | DINOv3 License | transformers `DINOv3ConvNextModel`, its 4 stages | `DINOV3_CONVNEXT_HUB` |
| `dinov3_vits16`, `dinov3_vitb16` | `rooms_dinov3_s`, `rooms_dinov3_b` | `DINOV3_HUB` (pinned revision, gated) | DINOv3 License | transformers `DINOv3ViTModel` | `EMBED_DIM`, `BACKBONE_TAPS`, `DINOV3_ARCH`, `DINOV3_HUB`, `PATCH` |

All weights are released under CC BY-NC-SA 4.0 because CubiCasa5K is. The card's licence
section and `LICENSE` add the notice of the encoder's initial weights. For a DINOv3 encoder,
the card names the DINOv3 License next to CC BY-NC-SA 4.0, sets `base_model` to the Hub
repository and lists the pinned revision, and `requirements.txt` adds transformers. The export
refuses a run whose extra settings, including the pinned revision, differ from the current
ones (TU-REL-06).

## Export

Prerequisites, all from the frozen Study A pipeline:

1. Each seed of the finalist is finished and tested once:
   [planformer_rooms.py](../../experiments/planformer_rooms.py) `--test` wrote `test.json` next
   to `result.json`, `decode.json` and `settings.json`, and the registered weights are in
   `MODEL_DIR`.
2. `data/runs/study_a/rooms_compare.json` from
   [study_a_rooms.py](../../experiments/study_a_rooms.py) over exactly those seeds.
3. `data/runs/study_a/cubicasa_overlap.json` from
   [cubicasa_overlap.py](../../experiments/cubicasa_overlap.py).
4. The CubiCasa5K val split under `ROOM_DATASET_DIR` (the equivalence check decodes its first
   `EQUIVALENCE_IMAGES` images).

Run it with the finalist's experiment (see [Encoders](#encoders)), so trajanos rebuilds the
same RoomNet, and pass the seed whose weights are released plus all seed folders:

```bash
R=data/colab-downloads/runs/planformer_rooms
TRAJANOS_PRODUCT_MODE=0 TRAJANOS_EXPERIMENT=rooms_dinov3_convnext_t \
    uv run python -m research.release.huggingface.export $R/rooms_dinov3_convnext_t-s42 \
    --all-seeds $R/rooms_dinov3_convnext_t-s42 $R/rooms_dinov3_convnext_t-s43 \
    $R/rooms_dinov3_convnext_t-s44 --repo marklpd/planformer-rooms-cubicasa5k
```

This is the Study A release: the finalist's seed 42, the first of the pre-set seeds.

It writes `data/release/huggingface/<version>/` with `model.safetensors`, `config.json`,
`planformer_rooms.py`, `README.md` (the model card), `LICENSE`, `CITATION.cff`,
`requirements.txt` and `eval/metrics.json`.

The export refuses, and writes nothing or leaves only `<version>.partial` for review, when:

- `rooms_compare.json` or `cubicasa_overlap.json` is missing: a card without the frozen
  comparison is not released;
- a run file is missing, or `settings.json`, `result.json`, `decode.json` and `test.json`
  disagree on the version, decode settings or TTA;
- the run is not in the comparison, `--all-seeds` is not exactly the compared runs, or the
  comparison's per-seed values differ from the seeds' `test.json`;
- the registered weights do not match the sha256 of `result.json`;
- the run's model settings, with the encoder's extra settings, differ from the current ones
  (wrong `TRAJANOS_EXPERIMENT`);
- `planformer_rooms.py` imports anything beyond torch, torchvision, numpy, opencv-python, scipy
  and safetensors (transformers and huggingface_hub only inside functions);
- a text file holds a local path;
- the standalone code and trajanos (`rooms.predict` + `rooms.decode_all` with the registered
  weights) differ in a single map value or polygon on the val images.

Every number in the card comes from `test.json`, `result.json`, `decode.json`,
`settings.json`, `metrics.jsonl`, `rooms_compare.json` or `cubicasa_overlap.json`
(TU-REL-05).

## Review before publishing

- Read `README.md` in full: the results table, the decision wording and the per-seed spread
  against `rooms_compare.json`; the card renders on the Hub from its front matter.
- Licences: CubiCasa5K is CC BY-NC-SA 4.0 (Zenodo 2613548, recorded in the
  [licence register](../../../docs/data/licence-register.md)), so the card and `LICENSE` carry
  it. For a DINOv3 finalist (ViT or ConvNeXt-T), also check the DINOv3 licence link, the Hub
  repository and the pinned revision in `LICENSE` and the card (OD-05). For a ConvNeXt-S
  finalist, check the torchvision BSD 3-Clause notice.
- `--repo` (your Hub account and model name), `AUTHOR` and `DATASET_ID` at the top of
  [export.py](export.py).
- Optionally, run the folder in a clean environment:
  `pip install -r requirements.txt`, then `from planformer_rooms import load, predict_polygons`
  inside the folder.

## Publish (owner only)

```bash
hf auth login
V=rooms_dinov3_convnext_t-s42-20261217T193919
hf upload marklpd/planformer-rooms-cubicasa5k data/release/huggingface/$V . \
    --private --commit-message "PlanFormer rooms $V"
```

The paper's reproducibility statement links this repository, so make it public before the
arXiv submission.

`--private` creates the repository as private if it does not exist. Check the page (card,
model-index, files), then switch the visibility to public in the repository settings.
