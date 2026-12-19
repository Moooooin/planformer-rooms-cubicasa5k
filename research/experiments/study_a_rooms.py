"""Study A rooms: the finalist's tested seeds against the reproduced Raster2Seq, by building."""

import argparse
import json
from pathlib import Path

import numpy as np
import orjson

from research.baselines.raster2seq import RUN_DIR as R2S_RUNS
from research.baselines.raster2seq import require_research_mode, to_eval_format
from research.benchmarks.floorplan_eval import score
from research.experiments.planformer_rooms import (
    CI,
    F1_EPS,
    FINALIST,
    NAMES,
    OFFICIAL,
    WD_CENTRE_LINES,
    buildings,
)
from trajanos.config import DATA_DIR
from trajanos.core.errors import InvalidInput
from trajanos.models.planformer.config import ROOM_DATASET_DIR, RUN_SEEDS

# Frozen protocol (research/studies/study_a.md, OD-06 and its amendment): geometry Room F1 on the
# 509 test images, PlanFormer as the mean of the finalist's seeds; non-inferior when the lower
# bound of the paired 95 % interval of the difference is above -MARGIN, superior above 0
PRIMARY = "room_f1"
MARGIN = 1.0  # Room F1 points (below the half-width of Raster2Seq's own interval, about 1.1)
PUBLISHED = 88.7  # Raster2Seq's published Room F1 (paper v3, Table 10)
BOOT_N = 10_000  # Replicates; each resamples test buildings (all floors of a house together)
BOOT_SEED = 0
R2S_EVAL = R2S_RUNS / "eval_test_all_cpu"  # reproduce_cubicasa() output: jsons/ per image
R2S_ROOM_F1 = 88.48472389116412  # The frozen comparator (study_a.md): the reproduction in R2S_EVAL
R2S_CUDA = R2S_RUNS / "eval_test_all_cuda"  # Same official evaluation on a GPU: sensitivity row
OUT = DATA_DIR / "runs" / "study_a" / "rooms_compare.json"
OVERLAP = DATA_DIR / "runs" / "study_a" / "cubicasa_overlap.json"  # cubicasa_overlap.py output
# Robustness of the primary to the evaluator's options (both methods, same predictions):
# Raster2Seq's overlap filter switched on, and a stricter room match (unofficial)
CHECKS = {"overlap_filter": {"overlap_filter": True}, "room_iou_0.75": {"iou_thres": 0.75}}


def per_image(predictions, records, **options):
    """Per-image official precision and recall as fractions [I, M, 2], in record order."""
    by_id = {int(p["image_id"]): p for p in predictions}
    missing = [r["image_id"] for r in records if int(r["image_id"]) not in by_id]
    if missing:
        raise InvalidInput(f"{len(missing)} test images without a prediction, e.g. {missing[:5]}")
    scores = (score([by_id[int(r["image_id"])]], {"images": [r]}, WD_CENTRE_LINES, **options)
              for r in records)
    return np.array([[[s[f"{n}_precision"], s[f"{n}_recall"]] for n in NAMES]
                     for s in scores]) / 100


def f1(pr, weights):
    """Official F1s (percent) of weighted image means: pr [I, M, 2], weights [R, I] -> [R, M]."""
    means = np.tensordot(weights / weights.sum(axis=1, keepdims=True), pr, axes=1)
    return 100 * 2 * means[..., 0] * means[..., 1] / (means.sum(axis=-1) + F1_EPS)


def clusters(records, pairs):
    """Bootstrap cluster per record: its building, merged with buildings sharing a layout."""
    group = buildings(records)
    parent = list(range(group.max() + 1))

    def root(i):
        """Union-find root of cluster i."""
        while parent[i] != i:
            i = parent[i]
        return i

    index = {r["image_id"]: i for i, r in enumerate(records)}
    for a, b in pairs:  # Test images of one layout in two buildings: one cluster
        parent[root(group[index[a]])] = root(group[index[b]])
    _, merged = np.unique([root(g) for g in group], return_inverse=True)
    return merged


def cluster_weights(group, generator):
    """Bootstrap weights [BOOT_N, I] of the images: each replicate resamples their clusters."""
    _, group = np.unique(group, return_inverse=True)  # Clusters present in this image set
    count = group.max() + 1
    draws = generator.multinomial(count, np.full(count, 1 / count), size=BOOT_N)  # [R, B]
    return draws[:, group].astype(float)  # [R, I]


def paired(pr_pf, pr_r2s, group, generator):
    """Per official metric: both point values, seed spread and paired cluster-bootstrap CIs."""
    weights = cluster_weights(group, generator)
    ones = np.ones((1, len(group)))
    boot_r2s = f1(pr_r2s, weights)
    boot_pf = np.mean([f1(pr, weights) for pr in pr_pf], axis=0)  # Mean of seeds per replicate
    full_r2s = f1(pr_r2s, ones)[0]
    per_seed = np.array([f1(pr, ones)[0] for pr in pr_pf])  # [S, M]
    metrics = {}
    for m, k in enumerate(OFFICIAL):
        point = float(per_seed[:, m].mean())
        metrics[k] = {
            "planformer": point,
            "seed_range": [float(per_seed[:, m].min()), float(per_seed[:, m].max())],
            "seed_sd": float(per_seed[:, m].std(ddof=1)) if len(pr_pf) > 1 else 0.0,
            "planformer_ci95": np.percentile(boot_pf[:, m], CI).tolist(),
            "raster2seq": float(full_r2s[m]),
            "raster2seq_ci95": np.percentile(boot_r2s[:, m], CI).tolist(),
            "difference": point - float(full_r2s[m]),
            "difference_ci95": np.percentile(boot_pf[:, m] - boot_r2s[:, m], CI).tolist(),
        }
    return metrics


def decision(metrics):
    """Non-inferior and superior flags of the primary metric."""
    low = metrics[PRIMARY]["difference_ci95"][0]
    return {"non_inferior": bool(low > -MARGIN), "superior": bool(low > 0)}


def r2s_predictions(folder):
    """Raster2Seq test predictions of an official run folder (predictions.json, else jsons/)."""
    if (folder / "predictions.json").is_file():
        return orjson.loads((folder / "predictions.json").read_bytes())
    return [to_eval_format(json.loads(file.read_text()), int(file.stem))
            for file in sorted((folder / "jsons").glob("*.json"))]


def load_runs(run_dirs):
    """Test predictions per seed, checked against the committed finalist and its RUN_SEEDS."""
    runs = []
    for run_dir in map(Path, run_dirs):
        test = json.loads((run_dir / "test.json").read_text())
        predictions = orjson.loads((run_dir / "predictions_test.json").read_bytes())
        runs.append((run_dir.name, test, predictions))
    if any(len({t[key] for _, t, _ in runs}) != 1 for key in ("experiment", "test_hash")):
        raise InvalidInput("runs differ in experiment or test split: compare one configuration")
    if len({t["seed"] for _, t, _ in runs}) != len(runs):
        raise InvalidInput("a seed is given twice")
    finalist = json.loads(FINALIST.read_text()) if FINALIST.is_file() else {}
    if (runs[0][1]["experiment"] != finalist.get("experiment")
            or sorted(t["seed"] for _, t, _ in runs) != sorted(RUN_SEEDS)):
        raise InvalidInput(f"compare exactly the seeds {RUN_SEEDS} of the finalist in {FINALIST}")
    return runs


def load_ensemble(folder, run_dirs, experiment):
    """Ensemble test.json and predictions of the finalist's seeds (planformer_rooms_ensemble.py)."""
    test = json.loads((folder / "test.json").read_text())
    members = sorted(m["sha256"] for m in test["members"])
    seeds = sorted(json.loads((Path(d) / "result.json").read_text())["sha256"] for d in run_dirs)
    if test["experiment"] != experiment or members != seeds:
        raise InvalidInput(f"{folder}: the ensemble is not made of the compared seeds")
    return test, orjson.loads((folder / "predictions_test.json").read_bytes())


def compare(run_dirs, r2s_dir=R2S_EVAL, generator=None, overlap=OVERLAP, cuda=None,
            ensemble=None):
    """Point values, paired intervals of PlanFormer - Raster2Seq, the frozen decision, checks."""
    require_research_mode()
    generator = generator or np.random.default_rng(BOOT_SEED)
    cuda = R2S_CUDA if cuda is None else cuda
    records = json.loads((ROOM_DATASET_DIR / "test" / "annotations.json").read_text())["images"]
    runs = load_runs(run_dirs)
    seen = json.loads(overlap.read_text())

    # Per-image scores of both methods; each must reproduce its split-level numbers exactly
    r2s = r2s_predictions(r2s_dir)
    reproduction = json.loads((r2s_dir / "reproduction.json").read_text())
    if abs(reproduction["room_f1"] - R2S_ROOM_F1) > 1e-9:
        raise InvalidInput(f"{r2s_dir} reproduced Room F1 {reproduction['room_f1']}; the frozen "
                           f"comparator is the reproduction with {R2S_ROOM_F1} (study_a.md)")
    pr_r2s = per_image(r2s, records)
    pr_pf = [per_image(predictions, records) for _, _, predictions in runs]
    ones = np.ones((1, len(records)))
    if abs(f1(pr_r2s, ones)[0][0] - reproduction["room_f1"]) > 1e-6:
        raise InvalidInput(f"Raster2Seq per-image scores give {f1(pr_r2s, ones)[0][0]}, "
                           f"reproduction.json {reproduction['room_f1']}")
    for (name, test, _), pr in zip(runs, pr_pf, strict=True):
        full = f1(pr, ones)[0]
        if any(abs(full[m] - test["metrics"][k]) > 1e-6 for m, k in enumerate(OFFICIAL)):
            raise InvalidInput(f"{name}: per-image scores do not reproduce test.json")

    # Primary analysis: all test images, clusters = buildings merged where layouts repeat
    group = clusters(records, seen["test_pairs"])
    metrics = paired(pr_pf, pr_r2s, group, generator)
    seeds = {name: paired([pr], pr_r2s, group, generator)
             for (name, _, _), pr in zip(runs, pr_pf, strict=True)}

    # Secondary: layouts unseen in train and val; evaluator options; the same Raster2Seq
    # evaluation on a GPU (when present); inference variants of the same weights, each paired
    keep = np.array([r["image_id"] not in set(seen["seen"]) for r in records])
    unseen = paired([pr[keep] for pr in pr_pf], pr_r2s[keep], group[keep], generator)
    checks = {}
    for check, options in CHECKS.items():
        pf = [per_image(predictions, records, **options) for _, _, predictions in runs]
        checks[check] = paired(pf, per_image(r2s, records, **options), group,
                               generator)[PRIMARY]
    if (cuda / "reproduction.json").is_file():
        checks["raster2seq_cuda"] = paired(pr_pf, per_image(r2s_predictions(cuda), records),
                                           group, generator)[PRIMARY]
    variants = {k: float(np.mean([t["variants"][k][PRIMARY] for _, t, _ in runs]))
                for k in runs[0][1]["variants"]}
    variants_paired = {}
    for k in runs[0][1]["variants"]:
        pr = [per_image(orjson.loads((Path(d) / f"predictions_test_{k}.json").read_bytes()),
                        records) for d in run_dirs]
        variants_paired[k] = paired(pr, pr_r2s, group, generator)[PRIMARY]
        if abs(variants_paired[k]["planformer"] - variants[k]) > 1e-6:
            raise InvalidInput(f"{k}: per-image scores do not reproduce the variant in test.json")

    # Pre-registered ensemble of the seeds (amendment of 17 Dec 2026): one prediction set, paired
    # on every official metric; descriptive, never the primary
    experiment = runs[0][1]["experiment"]
    ensemble = Path(run_dirs[0]).parent / f"{experiment}-ensemble" if ensemble is None else ensemble
    ensembled = None
    if (Path(ensemble) / "test.json").is_file():
        test, predictions = load_ensemble(Path(ensemble), run_dirs, experiment)
        pr = per_image(predictions, records)
        full = f1(pr, ones)[0]
        if any(abs(full[m] - test["metrics"][k]) > 1e-6 for m, k in enumerate(OFFICIAL)):
            raise InvalidInput("ensemble: per-image scores do not reproduce its test.json")
        both = paired([pr], pr_r2s, group, generator)
        ensembled = {"metrics": both, **decision(both), "efficiency": test["efficiency"],
                     "unseen": paired([pr[keep]], pr_r2s[keep], group[keep], generator)[PRIMARY],
                     "decode": test["decode"], "folder": str(Path(ensemble).resolve())}
    return {
        "experiment": runs[0][1]["experiment"], "runs": [name for name, _, _ in runs],
        "run_dirs": [str(Path(d).resolve()) for d in run_dirs],
        "metrics": metrics, "primary": PRIMARY, "margin": MARGIN, **decision(metrics),
        "published": PUBLISHED,
        "above_published": bool(metrics[PRIMARY]["planformer_ci95"][0] > PUBLISHED),
        "seeds": {name: {"metrics": m, **decision(m)} for name, m in seeds.items()},
        "unseen": {"metrics": unseen, "images": int(keep.sum()), **decision(unseen)},
        "checks": checks, "variants_room_f1": variants, "variants": variants_paired,
        "efficiency": [t["efficiency"] for _, t, _ in runs], "ensemble": ensembled,
        "images": len(records), "clusters": int(group.max() + 1),
        "buildings": int(buildings(records).max() + 1), "replicates": BOOT_N,
        "wd_centre_lines": WD_CENTRE_LINES, "raster2seq_eval": str(r2s_dir),
    }


def main():
    """Compare the finalist's tested seeds with the reproduced Raster2Seq; write OUT and print."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="PlanFormer room run folders with test.json")
    parser.add_argument("--r2s", type=Path, default=R2S_EVAL, help="Raster2Seq eval folder")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    result = compare(args.runs, args.r2s)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))

    # Table: every official F1 with intervals, then the decisions on the primary metric
    print(f"{result['experiment']}: {len(result['runs'])} seeds, {result['images']} images, "
          f"{result['clusters']} clusters, {BOOT_N} paired replicates")
    for k, row in result["metrics"].items():
        a, b = row["difference_ci95"]
        print(f"  {k:15} PlanFormer {row['planformer']:5.1f} (sd {row['seed_sd']:.2f})  "
              f"Raster2Seq {row['raster2seq']:5.1f}  difference {row['difference']:+5.2f} "
              f"[{a:+5.2f}, {b:+5.2f}]")
    for label, part in (("all images", result), ("unseen layouts", result["unseen"]),
                        *((f"seed {n}", s) for n, s in result["seeds"].items())):
        verdict = ("superior" if part["superior"] else "non-inferior" if part["non_inferior"]
                   else "not shown non-inferior")
        print(f"{PRIMARY} ({label}): {verdict} (margin {MARGIN})")
    if result["ensemble"]:
        row = result["ensemble"]["metrics"][PRIMARY]
        a, b = row["difference_ci95"]
        print(f"{PRIMARY} (ensemble of the seeds, descriptive): {row['planformer']:5.2f}, "
              f"difference {row['difference']:+5.2f} [{a:+5.2f}, {b:+5.2f}]")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
