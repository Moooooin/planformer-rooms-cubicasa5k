# research/papers/planformer-arxiv — PlanFormer room stage on CubiCasa5K (arXiv)

Study A (room stage) · English · LaTeX (`article`, two columns, pdflatex, BibTeX with natbib) ·
Target about 8 pages plus references

## Purpose

A standalone arXiv paper on the PlanFormer room stage and its pre-registered comparison with the
reproduced Raster2Seq on CubiCasa5K. It reports the evaluation of
[study_a.md](../../studies/study_a.md) (frozen 16 Dec 2026, amended the same day before any
test score) as it stands and does not redefine it.

## Build

```sh
make tables   # generated/ and figures/ from the result files (runs make_tables.py from the repo root)
make pdf      # draft: build/main.pdf, missing values marked in red, their count under the author
make final    # final: fails while any \pending{...} is left
make arxiv    # final build + build/arxiv.tar.gz (sources, generated/, figures/, main.bbl)
make watch    # rebuild on every save
make pages    # page count of build/main.pdf (needs pdfinfo: brew install poppler)
make clean
```

Without make, from the repo root:

```sh
uv run --no-sync python research/papers/planformer-arxiv/make_tables.py
```

`make_tables.py` takes `--runs` (folder of the room run folders, default
`data/models/planformer`) and `--figures` (output of `research/figures/rooms.py`, default
`data/figures/rooms`), for result files synced from Colab or Drive.

**No TeX is installed on this machine right now.** Either install MacTeX
(`brew install --cask mactex-no-gui`, then open a new shell) or upload this folder to Overleaf:
compiler pdfLaTeX, leave out `.latexmkrc` (its `build/` output directory is for local builds),
and for the final check uncomment `\def\PaperFinal{}` at the top of `main.tex`.

## Data flow

```text
research/datasets/cubicasa5k.py ─► data/datasets/cubicasa5k_r2s (official preprocessing, export)
research/baselines/raster2seq.py ─► data/runs/raster2seq/eval_test_all_cpu/reproduction.json
                                   (on Colab also eval_test_all_cuda/: timing on the test GPU)
research/experiments/cubicasa_overlap.py ─► data/runs/study_a/cubicasa_overlap.json
research/experiments/planformer_rooms.py ─► run folders <experiment>-s<seed>/
                                   settings.json, metrics.jsonl, decode.json, result.json (val)
research/experiments/study_a_finalist.py ─► research/studies/study_a_finalist.json (committed)
planformer_rooms.py --test (finalist seeds only, once) ─► test.json, predictions_test*.json
research/experiments/study_a_rooms.py ─► data/runs/study_a/rooms_compare.json
research/figures/rooms.py ─► data/figures/rooms/*.pdf

all of the above ─► make_tables.py ─► generated/numbers.tex, generated/tab_*.tex, figures/*.pdf
main.tex + preamble.tex + claims.tex + sections/ + generated/ + figures/ ─► latexmk ─► build/main.pdf
```

| `make_tables.py` reads | for |
|---|---|
| `data/runs/study_a/rooms_compare.json` | test comparison, decision, seeds, unseen layouts, evaluator checks, inference variants, efficiency |
| `research/studies/study_a_finalist.json` | finalist, its val means, which run folders are its seeds |
| run folders: `result.json`, `decode.json`, `metrics.jsonl`, `test.json` | val table (candidates and variants), decode table, training hours, released window and door F1 |
| `data/runs/study_a/cubicasa_overlap.json` | seen and repeated layouts |
| `data/runs/raster2seq/eval_test_all_{cpu,cuda}/reproduction.json` | reproduced Raster2Seq numbers; its evaluation time on the test GPU |
| `data/figures/rooms/` | `study_a_test`, `study_a_differences`, `study_a_examples`, `<finalist seed 42>/val_curves` |

Paths and constants (margin, replicates, candidates, metric names, published Raster2Seq values)
are imported from the scripts that define them. Only the published numbers of HEAT, PolyRoom,
FRI-Net and RoomFormer (Raster2Seq v3, Table 1) and Raster2Seq's 35 GPU hours are constants in
`make_tables.py`.

| `make_tables.py` writes | content |
|---|---|
| `generated/numbers.tex` | one `\newcommand\res<Name>` per value, used in the text as `\res{Name}` |
| `generated/tab_main.tex` | five official F1s: Raster2Seq published and reproduced, PlanFormer, paired difference |
| `generated/tab_published.tex` | HEAT, PolyRoom, FRI-Net, RoomFormer and Raster2Seq as published, the two scored methods |
| `generated/tab_seeds.tex` | per seed, mean and SD |
| `generated/tab_robust.tex` | unseen layouts, overlap filter, IoU 0.75, one view, untuned decode |
| `generated/tab_efficiency.tex` | parameters, GFLOPs, prediction and decode time, training time |
| `generated/tab_val.tex` | validation only: candidates and single-setting variants |
| `generated/tab_decode.tex` | decode defaults, val grid, tuned values of the finalist seeds |
| `figures/*.pdf` | copies of the `research/figures/rooms.py` PDFs |

Never edit `generated/` or `figures/` by hand; rerun `make tables`.

## Writing rules

1. **No result typed by hand.** Every number of our runs comes from `generated/` via
   `\res{Name}` or `\gentable`. Typed numbers are limited to published values, dataset counts,
   protocol constants and settings from the code.
2. **Missing input → `\pending{...}`.** `make_tables.py` writes a red `\pending{what}` for every
   value or table cell whose input file does not exist yet; `\res` does the same for an unknown
   name and `\genfigure` / `\gentable` show a framed placeholder. The draft counts them under the
   author; `make final` stops at the first one.
3. **Result-dependent sentences exist once per outcome.** The claim sentences of the abstract,
   introduction and conclusion are in `claims.tex`, written for the three outcomes of the frozen
   decision (superior: "outperforms"; non-inferior only: "matches within 1.0 point"; neither:
   the gap). `make_tables.py` sets `\resDecisionCode` from `rooms_compare.json`, and
   `\ClaimSelect` prints the matching variant. Every other sentence that depends on a result
   (decision, secondary metrics, unseen layouts, ablations) is generated text from
   `make_tables.py`; the hand-written text around it holds for any outcome.
4. **Test once, val for everything else.** Ablations and the 512 px variant appear on validation
   only (`tab_val`), as the protocol requires.
5. **Style.** Mark's writing style in a scientific register: flat, precise, calibrated claims,
   no dashes as punctuation, parentheses for glosses.

## Before submission

- `make tables` on the frozen results, then `make final` passes (no `\pending` left).
- Resolve every `check:` comment in `refs.bib`, `main.tex` (author, affiliation) and
  `sections/10-reproducibility.tex` (code availability).
- `make pages`; the figures are drawn 10 in wide with 13 pt text, so check their legibility at
  the widths set in `sections/05-results.tex` and `sections/07-analysis.tex`.
