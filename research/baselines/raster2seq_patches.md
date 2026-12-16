# Raster2Seq patches

Patches to the official Raster2Seq code (github.com/Cornell-VAILab/Raster2Seq at commit
`d938188027cd4f2bed9f95c883e5cc6d80b507f5`, checked out in `data/vendor/raster2seq/`) so its
evaluation runs in the separate Python 3.13 venv with current packages, on CPU, MPS and CUDA,
without compiling the CUDA extensions. `setup_raster2seq.sh` applies every `diff` block below, in
order and once (`patch -p1` in the checkout). None changes a metric, a threshold, the model or
the data; the only numerical difference is patch 2 off CUDA (float rounding of one op, see there).

Settings that need no patch are passed as arguments: `--device cpu|mps|cuda` and
`--checkpoint <local file>` (the pinned Hugging Face revision instead of `hf:cubicasa5k`, which
resolves to the newest revision).

## 1. Matplotlib 3.9 removed `matplotlib.cm.get_cmap`

File: `util/plot_utils.py`. Why: the import fails with matplotlib >= 3.9 (no Python 3.13 wheels
exist for the pinned 3.6.2). `matplotlib.pyplot.get_cmap` is the same function. Plots only.

```diff
--- a/util/plot_utils.py
+++ b/util/plot_utils.py
@@ -10,7 +10,7 @@
 import numpy as np
 from descartes.patch import PolygonPatch
 from imageio import imsave
-from matplotlib.cm import get_cmap
+from matplotlib.pyplot import get_cmap
 from matplotlib.colors import to_hex
 from PIL import ImageColor
 from plotly.colors import qualitative
```

## 2. Pure-PyTorch multi-scale deformable attention without the compiled op

Files: `models/ops/functions/ms_deform_attn_func.py`, `models/ops/modules/ms_deform_attn.py`.
Why: the CUDA extension `MultiScaleDeformableAttention` (Deformable DETR) needs a CUDA build and
exists for CUDA tensors only. Deformable DETR ships `ms_deform_attn_core_pytorch` as its reference
implementation (the official `models/ops/test.py` checks the CUDA op against it); it computes the
same bilinear sampling with `F.grid_sample`. It is used on CPU and MPS, and on CUDA when the
extension is not built; with the extension built, CUDA runs the original op. Numerics: identical
formula, float32 rounding differs from the CUDA kernel at the 1e-6 level, which can in rare cases
flip an argmax of the greedy decoder. `diff_ras` is imported only by the training losses (inside
`try/except ImportError` in `models/losses.py`) and needs no patch for evaluation.

```diff
--- a/models/ops/functions/ms_deform_attn_func.py
+++ b/models/ops/functions/ms_deform_attn_func.py
@@ -15,7 +15,10 @@
 from torch.autograd import Function
 from torch.autograd.function import once_differentiable
 
-import MultiScaleDeformableAttention as MSDA
+try:
+    import MultiScaleDeformableAttention as MSDA
+except ImportError:  # trajanos patch: no compiled op -> pure-PyTorch path in MSDeformAttn
+    MSDA = None
 
 
 class MSDeformAttnFunction(Function):
--- a/models/ops/modules/ms_deform_attn.py
+++ b/models/ops/modules/ms_deform_attn.py
@@ -19,6 +19,7 @@
 from torch.nn.init import xavier_uniform_, constant_
 
 from ..functions import MSDeformAttnFunction
+from ..functions.ms_deform_attn_func import MSDA, ms_deform_attn_core_pytorch
 
 
 def _is_power_of_2(n):
@@ -121,7 +122,10 @@
         else:
             offset_normalizer = torch.stack([input_spatial_shapes[..., 1], input_spatial_shapes[..., 0]], -1)
             sampling_locations = sampling_offsets / offset_normalizer[None, None, None, :, None, :]
-        output = MSDeformAttnFunction.apply(
-            value, input_spatial_shapes, input_level_start_index, sampling_locations, attention_weights, self.im2col_step)
+        if MSDA is None or not value.is_cuda:  # trajanos patch: CPU, MPS or no compiled op
+            output = ms_deform_attn_core_pytorch(value, input_spatial_shapes, sampling_locations, attention_weights)
+        else:
+            output = MSDeformAttnFunction.apply(
+                value, input_spatial_shapes, input_level_start_index, sampling_locations, attention_weights, self.im2col_step)
         output = self.output_proj(output)
         return output
\ No newline at end of file
```

## 3. `torch.load` defaults to `weights_only=True` since torch 2.6

File: `eval.py`. Why: the checkpoint also holds the training `args` (an `argparse.Namespace`),
which the safe loader refuses. The file is the pinned Hugging Face revision; the loaded tensors
are the same.

```diff
--- a/eval.py
+++ b/eval.py
@@ -219,7 +219,7 @@
     output_dir = Path(args.output_dir)
 
     args.checkpoint = resolve_checkpoint_path(args.checkpoint)
-    checkpoint = torch.load(args.checkpoint, map_location="cpu")
+    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)  # trajanos patch: torch >= 2.6
     if args.ema4eval:
         ckpt_state_dict = copy.deepcopy(checkpoint["ema"])
     else:
```

## 4. `--save_pred` writes room polygons in the order the evaluator saw them

File: `engine.py`. Why: in `evaluate_floor`, after scoring, `room_polys` is re-sorted for the
plots by `sort_polygons_by_matching` (matched rooms first), but `room_types` is not, so the saved
`jsons/<id>.json` paired polygons with the wrong room classes whenever the order changed. The
saved file now holds `scene_outputs["room_polys"]`, the exact list passed to
`Evaluator_RPlan.evaluate_scene` with its `room_types`. Scores (`results.txt`, `result_jsons/`)
are computed before this line and do not change; re-scoring the saved predictions now reproduces
them (`research/benchmarks/floorplan_eval.py`).

```diff
--- a/engine.py
+++ b/engine.py
@@ -792,7 +792,7 @@
                 # Save room_polys as JSON
                 json_path = os.path.join(output_dir, "jsons", "{}.json".format(str(scene_ids[i]).zfill(5)))
                 os.makedirs(os.path.dirname(json_path), exist_ok=True)
-                polys_list = [poly.astype(float).tolist() for poly in room_polys]
+                polys_list = [poly.astype(float).tolist() for poly in scene_outputs["room_polys"]]  # trajanos patch: evaluator order
                 if semantic_rich:
                     polys_list += [window_door.astype(float).tolist() for window_door in window_doors]
                     types_list = room_types + window_doors_types
```
