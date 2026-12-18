# Room Polygons from Dense Maps: PlanFormer rooms on CubiCasa5K

Code, protocol history and paper sources of *Room Polygons from Dense Maps: A Pre-registered
Comparison with Raster2Seq on CubiCasa5K* (Mark-Daniel Leupold).

The room stage of PlanFormer turns a raster floor plan into typed room polygons and window and
door segments. A DINOv3 ConvNeXt-T encoder and a UNet decoder predict dense room-type,
boundary, window, door and corner maps. The maps are averaged over the eight dihedral views of
the input, and a deterministic decode turns them into polygons. On the 509 CubiCasa5K test images,
scored with Raster2Seq's official evaluator, the mean of the finalist's three seeds reaches a Room
F1 of 92.69 against 88.48 for the reproduced Raster2Seq: a paired difference of +4.20 points, with
a 95 % building-cluster interval from +3.22 to +5.17. Timed end to end on the same GPU, decoding
included, it is 17.4 times faster at batch 1.

- Weights, standalone inference code and model card:
  [huggingface.co/marklpd/planformer-rooms-cubicasa5k](https://huggingface.co/marklpd/planformer-rooms-cubicasa5k)
- Paper sources: [research/papers/planformer-arxiv](research/papers/planformer-arxiv)
- Pre-registered protocol: [research/studies/study_a.md](research/studies/study_a.md), finalist
  record: [research/studies/study_a_finalist.json](research/studies/study_a_finalist.json)

## Protocol history

The protocol was committed before any PlanFormer test score, and each change to it is a commit:

| commit | date | content |
|---|---|---|
| [`8744988`](https://github.com/Moooooin/planformer-rooms-cubicasa5k/commit/874498837499cfeffce5be6d3244ce31f42d35b3) | 16 Dec 2026 | Protocol frozen: primary metric, comparator, margin, selection rule |
| [`08346c4`](https://github.com/Moooooin/planformer-rooms-cubicasa5k/commit/08346c4e077d4c8d5c3c1f80adaf6603e80645f0) | 16 Dec 2026 | First amendment: claim tiers, finalist enforced in code, layout overlap, secondary analyses |
| [`8cc58ce`](https://github.com/Moooooin/planformer-rooms-cubicasa5k/commit/8cc58ced4c8771b258a5b81ad0df156b85bae7b9) | 17 Dec 2026 | Second amendment: two candidate encoders, seed ensemble, print-and-scan robustness |
| [`c5d1cef`](https://github.com/Moooooin/planformer-rooms-cubicasa5k/commit/c5d1cef02e15c214493a4a315d89495bd05bd140) | 18 Dec 2026 | Finalist chosen on validation, with the SHA-256 of every selected weight file |

This repository is a filtered copy of the development repository of the wider project: it keeps
the files the study needs (research code, the modules of the `trajanos` package they import,
tests, notebooks and the paper) with their full history and the original commit dates, under
one author identity. Commit hashes therefore differ from the development repository. The copy is
built by [research/release/github/mirror.py](research/release/github/mirror.py) from the path
list next to it; the same tool version and paths give the same hashes.

## Setup

Python 3.13 and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --frozen --extra ml --extra geo --extra train --extra dev
export TRAJANOS_PRODUCT_MODE=0  # Research mode: CubiCasa5K and Raster2Seq are non-commercial
```

The DINOv3 encoder is gated on the Hugging Face Hub: accept its licence on
[facebook/dinov3-convnext-tiny-pretrain-lvd1689m](https://huggingface.co/facebook/dinov3-convnext-tiny-pretrain-lvd1689m)
and provide a token in `HF_TOKEN`. Data, weights and run outputs go to `data/` (never in git).

## Reproduce Study A

Each step is one entry point; the paper's Reproducibility Statement lists what each one writes.

```bash
# 1. Raster2Seq: official checkout at the pinned commit, our patches, its own venv, checkpoint
bash research/baselines/setup_raster2seq.sh

# 2. CubiCasa5K (Zenodo record 2613548, cubicasa5k.zip unzipped to data/raw/cubicasa5k/):
#    Raster2Seq's official preprocessing, then the export through its test-mode loader
uv run python -m research.datasets.cubicasa5k --raw data/raw/cubicasa5k/cubicasa5k \
    --out data/datasets/cubicasa5k_r2s --workers 8

# 3. Reproduce Raster2Seq on the test split (official evaluation script; GPU recommended)
uv run python -m research.baselines.raster2seq --device cuda

# 4. Train, tune and validate each candidate and seed (Colab: research/colab/planformer_rooms.ipynb)
TRAJANOS_EXPERIMENT=rooms_dinov3_convnext_t TRAJANOS_SEED=42 \
    uv run python -m research.experiments.planformer_rooms

# 5. Apply the frozen selection rule to the finished runs, then score each finalist seed once
uv run python -m research.experiments.study_a_finalist data/models/planformer
TRAJANOS_EXPERIMENT=rooms_dinov3_convnext_t TRAJANOS_SEED=42 \
    uv run python -m research.experiments.planformer_rooms --test

# 6. Layout audit, the paired comparison and the speed benchmark
uv run python -m research.experiments.cubicasa_overlap
uv run python -m research.experiments.study_a_rooms data/models/planformer/rooms_dinov3_convnext_t-s4{2,3,4}
uv run python -m research.benchmarks.speed data/models/planformer/rooms_dinov3_convnext_t-s4{2,3,4}

# 7. Tables, figures and the paper (pdfLaTeX and BibTeX)
cd research/papers/planformer-arxiv && make tables && make final
```

Tests: `uv run pytest tests/unit/models/test_planformer_rooms.py tests/unit/research`.

## Licence

The code in this repository is licensed under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (see [LICENSE](LICENSE)),
like the released weights and the CubiCasa5K data they are trained on: non-commercial use with
attribution, adaptations under the same licence. Raster2Seq (its code and checkpoint) and
CubiCasa5K are not included; the setup scripts fetch them from their sources under their own
licences. The DINOv3 weights are subject to the DINOv3 License.

## Citation

See [CITATION.cff](CITATION.cff). Please also cite CubiCasa5K (Kalervo et al., 2019) and
Raster2Seq (Phung et al., 2026).
