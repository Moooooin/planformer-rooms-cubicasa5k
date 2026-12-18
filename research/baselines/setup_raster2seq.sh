#!/usr/bin/env bash
# Official Raster2Seq checkout, our patches, its own venv and the pinned checkpoint (idempotent).
# Usage: bash research/baselines/setup_raster2seq.sh   (macOS: CPU/MPS torch, Colab: CUDA torch)
# R2S_EVAL_ONLY=1: checkout and patches only, all that the official evaluator needs
# (research/benchmarks/floorplan_eval.py); the venv and checkpoint serve the reproduction only
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
R2S_DIR="${R2S_DIR:-$REPO/data/vendor/raster2seq}"  # Same path as research/baselines/raster2seq.py
R2S_URL="https://github.com/Cornell-VAILab/Raster2Seq"
R2S_COMMIT="d938188027cd4f2bed9f95c883e5cc6d80b507f5"
HF_REPO="haopt/Raster2Seq"
HF_REVISION="58e66d2887a581e4c9750a905872901ea92e4318"
CHECKPOINT="cubicasa5k"  # Hugging Face subfolder: checkpoint.pth (1.45 GB) + config.json
PYTHON_VERSION="3.13"
PATCHES="$REPO/research/baselines/raster2seq_patches.md"  # Every diff block there is applied
# Relaxed pins of requirements.txt (py3.10 / torch 2.3.1 upstream) + preprocessing + orjson for us.
# torch and torchvision pinned to the versions of the frozen CPU reproduction (88.48): newer torch
# releases lack torch.jit.script, which the model code uses at import (seen on Colab, 17 Dec 2026)
PACKAGES="torch==2.15.0 torchvision==0.29.2 numpy scipy opencv-python-headless matplotlib imageio
pillow fvcore iopath cloudpickle omegaconf timm shapely huggingface_hub pycocotools descartes
webcolors plotly scikit-image svgpathtools plyfile tqdm orjson"

# Checkout at the pinned commit (kept when present)
if [ ! -f "$R2S_DIR/eval.py" ]; then
    git clone --quiet "$R2S_URL" "$R2S_DIR"
    git -C "$R2S_DIR" checkout --quiet "$R2S_COMMIT"
fi

# Patches, applied once (a reverse dry run succeeds -> already applied)
DIFF="$R2S_DIR/.trajanos_patches.diff"
awk '/^```diff$/ {on = 1; next} /^```$/ {on = 0} on' "$PATCHES" > "$DIFF"
if patch -d "$R2S_DIR" -p1 -R --dry-run --force --silent < "$DIFF" > /dev/null 2>&1; then
    echo "patches already applied"
else
    patch -d "$R2S_DIR" -p1 --forward --silent < "$DIFF"
    echo "patches applied"
fi
if [ "${R2S_EVAL_ONLY:-0}" = "1" ]; then
    echo "raster2seq evaluator ready (checkout and patches; no venv or checkpoint)"
    exit 0
fi

# Separate venv, so the project lock stays clean; the repo goes on its path for raster2seq.py
command -v uv > /dev/null || pip install --quiet uv
[ -x "$R2S_DIR/.venv/bin/python" ] || uv venv --quiet --python "$PYTHON_VERSION" "$R2S_DIR/.venv"
PY="$R2S_DIR/.venv/bin/python"
uv pip install --quiet --python "$PY" $PACKAGES
SITE="$("$PY" -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")"
printf '%s\n%s\n' "$REPO" "$REPO/src" > "$SITE/trajanos.pth"

# Checkpoint at the pinned revision into checkpoints/ (skips files already there)
"$PY" - "$HF_REPO" "$HF_REVISION" "$CHECKPOINT" "$R2S_DIR/checkpoints" << 'EOF'
import sys

from huggingface_hub import snapshot_download

repo, revision, checkpoint, out = sys.argv[1:]
patterns = [f"{checkpoint}/*", "LICENSE*", "README.md"]
print(snapshot_download(repo, revision=revision, allow_patterns=patterns, local_dir=out))
EOF

# Check: patched model code imports without the compiled ops
# (MPLBACKEND=Agg: a notebook kernel exports its inline backend, which this venv does not have)
(cd "$R2S_DIR" && MPLBACKEND=Agg "$PY" -c "import models.ops.modules, engine; print('raster2seq ready')" \
    2>&1 | tail -n 1)
