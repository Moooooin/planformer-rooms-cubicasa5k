# CubiCasa5K preprocessing patches

Changes needed to run the official Raster2Seq CubiCasa5K preprocessing
(`data_preprocess/cubicasa5k/run.sh` of github.com/Cornell-VAILab/Raster2Seq at commit
`d938188027cd4f2bed9f95c883e5cc6d80b507f5`, checked out in `data/vendor/raster2seq/`) in the
separate Python 3.13 venv with current packages. `python -m research.datasets.cubicasa5k`
applies every `diff` block below once (`patch -p1` in the checkout, skipped when a reverse dry
run shows it is already applied). None changes geometry, classes, image pixels or the split.
The evaluation patches of the baseline (`research/baselines/raster2seq_patches.md`, applied by
`research/baselines/setup_raster2seq.sh`) are separate; the preprocessing does not need them.

## Runtime shims (no file change)

`run_official` in `cubicasa5k.py` runs each script as `cd data_preprocess/cubicasa5k && python
<script>` does, through `runpy.run_path(..., run_name="__main__")`, with four shims:

- **Fork pool.** Both scripts define their `Pool` worker function under `if __name__ ==
  "__main__"`, which only works with the `fork` start method (Linux default; macOS defaults to
  `spawn`). The pool is created from the `fork` context.
- **Worker count.** `Pool(16)` is hard-coded; the shim passes `--workers` instead (Colab has
  fewer cores). Image ids and file names depend on the plan index, not on the worker, so the
  output is the same for any count.
- **`matplotlib.cm.get_cmap`** (removed in matplotlib 3.9) is set to `matplotlib.pyplot.get_cmap`,
  the same function; `create_coco_cc5k.py` uses it for the debug figures of the first 100 plans per
  split only (`*_aux/`).
- **No crop figures** (without `--keep-aux`): `floorplan_extraction.py` draws two figures per
  source image and crop into `<split>_aux/` (58 GB) through `plot_semantic_rich_floorplan_opencv`;
  that function is replaced by a no-op before the script imports it. Figures only: annotations,
  crops and the exported dataset are byte-identical with and without it.

Package versions differ from `requirements.txt` (numpy 1.26.4, shapely 1.8.2, scikit-image
0.19.0, opencv unpinned; none has Python 3.13 wheels): the venv has numpy 2.5, shapely 2.2,
scikit-image 0.26 and opencv 5.1. The published counts (5,267 / 503 / 511 after preprocessing)
are the check that these versions reproduce the authors' dataset.

## 1. A 1x1 matrix assigned to an array element (numpy 2.5)

File: `data_preprocess/cubicasa5k/svg_utils.py`, `get_icon`. Why: `new_x, new_y, _ =
np.round(vv)` unpacks a 3x1 `np.matrix` into 1x1 matrices; assigning one to `X[i]` raises
`ValueError: setting an array element with a sequence` in numpy 2.5 (deprecated since numpy
1.25). `.item()` is the same single value, so icon (door, window) polygons are unchanged.

```diff
--- a/data_preprocess/cubicasa5k/svg_utils.py
+++ b/data_preprocess/cubicasa5k/svg_utils.py
@@ -80,15 +80,15 @@
             v = np.matrix([[X[i]], [Y[i]], [1]])
             vv = np.matmul(M, v)
             new_x, new_y, _ = np.round(np.matmul(M_p, vv))
-            X[i] = new_x
-            Y[i] = new_y
+            X[i] = new_x.item()  # trajanos patch: numpy 2.5, 1x1 matrix -> scalar
+            Y[i] = new_y.item()
     else:
         for i in range(len(X)):
             v = np.matrix([[X[i]], [Y[i]], [1]])
             vv = np.matmul(M, v)
             new_x, new_y, _ = np.round(vv)
-            X[i] = new_x
-            Y[i] = new_y
+            X[i] = new_x.item()  # trajanos patch: numpy 2.5, 1x1 matrix -> scalar
+            Y[i] = new_y.item()
 
     rr, cc = polygon(Y, X)
 
```

## 2. Wall ids above 255 in a uint8 array (numpy 2)

File: `data_preprocess/cubicasa5k/house.py`, `House.__init__`. Why: `self.wall_ids` is `uint8`
and plans with more than 255 walls assign `wall_id = 256`; numpy 2 raises `OverflowError`
(NEP 50), numpy 1.26 warned and wrapped to `wall_id % 256`. The patch keeps that wrap.
`wall_ids` is never read anywhere in the checkout, so no output depends on it.

```diff
--- a/data_preprocess/cubicasa5k/house.py
+++ b/data_preprocess/cubicasa5k/house.py
@@ -425,7 +425,7 @@
                     wall.rr, wall.cc = self._clip_outside(wall.rr, wall.cc)
                     self.wall_objs.append(wall)
                     self.walls[wall.rr, wall.cc] = room_list["Wall"]
-                    self.wall_ids[wall.rr, wall.cc] = wall_id
+                    self.wall_ids[wall.rr, wall.cc] = wall_id % 256  # trajanos patch: numpy 2 (uint8 wrap)
                     self.wall_ends.append(wall.end_points)
 
                     Y, X = self._clip_outside(wall.Y, wall.X)
@@ -439,7 +439,7 @@
                     wall.rr, wall.cc = self._clip_outside(wall.rr, wall.cc)
                     self.wall_objs.append(wall)
                     self.walls[wall.rr, wall.cc] = room_list["Railing"]
-                    self.wall_ids[wall.rr, wall.cc] = wall_id
+                    self.wall_ids[wall.rr, wall.cc] = wall_id % 256  # trajanos patch: numpy 2 (uint8 wrap)
                     self.wall_ends.append(wall.end_points)
 
                     Y, X = self._clip_outside(wall.Y, wall.X)
```
