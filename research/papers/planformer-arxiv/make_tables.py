"""Write generated/ (result macros, tables) and figures/ of the arXiv paper from Study A results."""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # Repo root: research.* as with -m

from research.baselines.raster2seq import PUBLISHED as R2S_PUBLISHED
from research.baselines.raster2seq import RUN_DIR as R2S_RUNS
from research.benchmarks import published
from research.benchmarks.speed import R2S_PREDICTIONS as SPEED_PREDICTIONS
from research.benchmarks.speed import length_fit, raw_file
from research.experiments.planformer_rooms import FINALIST, OFFICIAL
from research.experiments.study_a_area import OUT as AREA_OUT
from research.experiments.study_a_finalist import CANDIDATES, TIE
from research.experiments.study_a_rooms import (
    BOOT_N,
    MARGIN,
    OUT,
    OVERLAP,
    PRIMARY,
    PUBLISHED,
    R2S_EVAL,
    decision,
)
from trajanos.config import MODEL_DIR
from trajanos.models.planformer.config import ROOM_DECODE, ROOM_DEGRADE, ROOM_TUNE, RUN_SEEDS

# Paths (relative result paths of the scripts resolve from the repo root)
PAPER_DIR = Path(__file__).resolve().parent
REPO = PAPER_DIR.parents[2]
GENERATED = PAPER_DIR / "generated"
FIGURES = PAPER_DIR / "figures"
COMPARE = REPO / OUT  # study_a_rooms.py: the finalist's tested seeds against Raster2Seq
OVERLAP_FILE = REPO / OVERLAP  # cubicasa_overlap.py: test layouts seen in train or val
AREA_FILE = REPO / AREA_OUT  # study_a_area.py: room-area errors (exploratory, after the test)
SELF_SCORE_FILE = REPO / "data" / "runs" / "study_a" / "evaluator_ceiling.json"  # Ground truth
# scored as its own prediction (research/experiments/evaluator_ceiling.py), no model involved
R2S_CPU = REPO / R2S_EVAL / "reproduction.json"  # raster2seq.py: reproduction on the local CPU
R2S_GPU = REPO / R2S_RUNS / "eval_test_all_cuda" / "reproduction.json"  # Same, on a CUDA GPU
SPEED_FILE = REPO / "data" / "runs" / "study_a" / "speed.json"  # research/benchmarks/speed.py:
# both methods end to end on one GPU in one session, batch 1 and batched
R2S_SPEED_FILE = raw_file(SPEED_FILE)  # Raster2Seq's per-image times in test order
R2S_PREDICTIONS = REPO / SPEED_PREDICTIONS  # Its test predictions in test order: output lengths
RUNS = REPO / MODEL_DIR / "planformer"  # Room run folders <experiment>-s<seed> (RUN_DIR default)
COLAB_RUNS = REPO / "data" / "colab-downloads" / "runs" / "planformer_rooms"
FIGURE_SOURCE = REPO / "data" / "figures" / "rooms"  # research/figures/rooms.py --out default

# Published CubiCasa5K test F1 of earlier methods (research/benchmarks/published.py, Raster2Seq
# arXiv 2602.09016 v3, Table 1) in OFFICIAL order (None: not reported), with their refs.bib keys
CITE = {"HEAT": "chen2022heat", "PolyRoom": "liu2024polyroom", "FRI-Net": "xu2024frinet",
        "RoomFormer": "yue2023roomformer"}
BASELINES = {name: (key, tuple(published.table()[name][k] for k in OFFICIAL))
             for name, key in CITE.items()}
# Raster2Seq cost as published (arXiv 2602.09016 v3): CubiCasa5K training 19.4 h pretraining +
# 16 h semantic fine-tuning on one A6000 (Table 7); sampling time per image at batch 1 on one
# A6000 (Table 14). Its parameter count is not published: the reproduction counts it
R2S_TRAIN_HOURS = 35.4
R2S_SAMPLING_S = 0.52
R2S_GPU_NAME = "A6000"

# Names of the official metrics: macro stems, table heads, prose
STEMS = {"room_f1": "Room", "corner_f1": "Corner", "angle_f1": "Angle", "room_sem_f1": "Sem",
         "window_door_f1": "Wd"}
HEADS = {"room_f1": "Room", "corner_f1": "Corner", "angle_f1": "Angle",
         "room_sem_f1": "Room sem.", "window_door_f1": "W\\&D"}
PROSE = {"room_f1": "Room F1", "corner_f1": "Corner F1", "angle_f1": "Angle F1",
         "room_sem_f1": "Room semantic F1", "window_door_f1": "window and door F1"}

# Validation table: the finalist candidates, then variants changing one setting of REFERENCE
REFERENCE = "rooms_convnext"
VARIANTS = ("rooms_no_boundary", "rooms_512", "rooms_convnext_b8", "rooms_scan")
LABELS = {
    "rooms_convnext": "ConvNeXt-T", "rooms_dinov3_s": "DINOv3 ViT-S/16",
    "rooms_dinov3_b": "DINOv3 ViT-B/16", "rooms_dinov3_convnext_t": "DINOv3 ConvNeXt-T",
    "rooms_convnext_s": "ConvNeXt-S", "rooms_no_boundary": "ConvNeXt-T, no boundary map",
    "rooms_512": "ConvNeXt-T, 512 px rendering", "rooms_convnext_b8": "ConvNeXt-T, batch 8",
    "rooms_scan": "ConvNeXt-T, print and scan effects",
}
CHANGES = {"rooms_dinov3_s": "with the DINOv3 ViT-S/16 encoder",
           "rooms_dinov3_b": "with the DINOv3 ViT-B/16 encoder",
           "rooms_dinov3_convnext_t": "with the DINOv3 weights of ConvNeXt-T",
           "rooms_convnext_s": "with ConvNeXt-S",
           "rooms_no_boundary": "without the boundary map",
           "rooms_512": "with the 512 px rendering as input", "rooms_convnext_b8": "at batch 8",
           "rooms_scan": "with print and scan effects in training"}
DEGRADED = (*CANDIDATES, "rooms_scan")  # Rows of the degraded-val table (val_degraded.json)
FIGURE_NAMES = ("study_a_test", "study_a_differences", "study_a_examples",
                "val_degraded_examples", "study_a_speed")  # + val_curves

# What a pending marker names when an input is missing
NO_TEST = "test (study\\_a\\_rooms.py)"
NO_REPRO = "Raster2Seq reproduction (raster2seq.py)"
NO_OVERLAP = "layout overlap (cubicasa\\_overlap.py)"
NO_FINALIST = "finalist (study\\_a\\_finalist.py)"
NO_GPU = "Raster2Seq reproduction on a GPU (raster2seq.py)"
NO_SPEED = "speed of both methods on one GPU (speed.py)"
NO_LENGTHS = "Raster2Seq times and test predictions of equal length"
NO_AREA = "room areas (study\\_a\\_area.py)"


def read(path):
    """JSON content of path, or None while the file does not exist."""
    return json.loads(path.read_text()) if path.is_file() else None


def tex(text):
    """Text with the LaTeX specials of run, file and GPU names escaped."""
    for char in ("&", "%", "#", "_"):
        text = text.replace(char, f"\\{char}")
    return text


def pending(what):
    """Red draft marker (preamble.tex); the final build stops on it."""
    return f"\\pending{{{what}}}"


def score(x):
    """F1 or point value, one decimal."""
    return f"{x:.1f}"


def precise(x):
    """F1 or point value with two decimals (values in the text)."""
    return f"{x:.2f}"


def signed(x):
    """Signed difference in math mode, two decimals."""
    return f"${x:+.2f}$"


def span(pair, fmt=score):
    """95 % interval as [low, high]."""
    return f"[{fmt(pair[0])}, {fmt(pair[1])}]"


def word(flags):
    """Short verdict of decision() flags."""
    if flags["superior"]:
        return "superior"
    return "non-inferior" if flags["non_inferior"] else "not shown"


def rule_sentence(flags, subject):
    """The frozen rule applied to subject, as one generated sentence."""
    if flags["superior"]:
        return (f"By the frozen rule, PlanFormer is superior {subject} (lower bound of the "
                f"paired interval above 0).")
    if flags["non_inferior"]:
        return (f"By the frozen rule, PlanFormer is non-inferior {subject} (lower bound above "
                f"${-MARGIN:.1f}$) but not superior.")
    return (f"By the frozen rule, non-inferiority is not shown {subject} (lower bound at or "
            f"below ${-MARGIN:.1f}$).")


def listing(items):
    """English list: a; a and b; a, b and c."""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def secondary_sentence(metrics):
    """Where the paired interval of each secondary metric lies, as one generated sentence."""
    sides = {"lies above zero": [], "includes zero": [], "lies below zero": []}
    for k in OFFICIAL:
        if k == PRIMARY:
            continue
        low, high = metrics[k]["difference_ci95"]
        if low > 0:
            sides["lies above zero"].append(PROSE[k])
        elif high < 0:
            sides["lies below zero"].append(PROSE[k])
        else:
            sides["includes zero"].append(PROSE[k])
    parts = [f"{side} for {listing(names)}" for side, names in sides.items() if names]
    return f"The paired interval of the difference {listing(parts)}."


def ablation_sentence(val):
    """Mean val Room F1 of each finished variant minus REFERENCE, as one generated sentence."""
    base = val.get(REFERENCE)
    found = [e for e in CHANGES if val.get(e)]
    if not base or not found:
        return pending("validation summaries")
    reference = mean(base.values(), "val", PRIMARY)
    changes = [f"{signed(mean(val[e].values(), 'val', PRIMARY) - reference)} points {CHANGES[e]}"
               for e in found]
    return (f"Relative to {LABELS[REFERENCE]} at batch 16, mean validation Room F1 changes by "
            f"{listing(changes)}.")


def reproduced(repro, k):
    """Reproduced Raster2Seq F1 of an official metric (window and door: centre-line GT)."""
    if k == "window_door_f1":
        return repro["window_door_centre_lines"][2]
    return repro["metrics"][k.removesuffix("_f1")]["ours"][2]


def finished(experiment, roots):
    """Per finished seed of experiment: val F1s, tuned decode, decode gain, training hours."""
    out = {}
    for seed in RUN_SEEDS:
        folders = [root / f"{experiment}-s{seed}" for root in roots]
        folder = next((f for f in folders if (f / "result.json").is_file()), None)
        if folder is None:
            continue
        result = read(folder / "result.json")
        tuning = read(folder / "decode.json")
        log = folder / "metrics.jsonl"
        epochs = (
            [json.loads(line) for line in log.read_text().splitlines()] if log.is_file() else []
        )
        out[seed] = {
            "val": result["val"], "decode": result["decode"],
            "degraded": read(folder / "val_degraded.json"),
            "gain": tuning["objective"] - tuning["history"][0]["value"] if tuning else None,
            "hours": sum(e["minutes"] for e in epochs) / 60 if epochs else None,
            "gpu": trained_on(folder),
        }
    return out


def trained_on(folder):
    """Short name of the GPU that trained a run (environment.txt: "gpu" line, else nvidia-smi)."""
    environment = folder / "environment.txt"
    if not environment.is_file():
        return None
    lines = environment.read_text().splitlines()
    named = [line.removeprefix("gpu ") for line in lines[:3] if line.startswith("gpu ")]
    found = named or re.findall(r"NVIDIA [A-Z0-9][\w-]*", "\n".join(lines[:40]))  # smi table
    return short_gpu(found[0]) if found else "unknown GPU"


def short_gpu(name):
    """GPU model of an nvidia-smi name, e.g. "NVIDIA A100-SXM4-40GB" -> "A100"."""
    return name.removeprefix("NVIDIA ").split("-")[0]


def hours_by_gpu(rows):
    """Mean training hours per seed on each GPU the seeds ran on, e.g. "0.8 h (A100)"."""
    rows = list(rows)
    if not rows or any(r["hours"] is None or r["gpu"] is None for r in rows):
        return pending("training logs")
    return ", ".join(f"{score(mean([r for r in rows if r['gpu'] == gpu], 'hours'))} h ({gpu})"
                     for gpu in sorted({r["gpu"] for r in rows}))


def decode_gain(rows):
    """Mean decode gain with a tuning record for every included seed."""
    rows = list(rows)
    return (signed(mean(rows, "gain")) if rows and all(r["gain"] is not None for r in rows)
            else pending("decode logs"))


def short_cpu(name):
    """'Intel(R) Xeon(R) CPU @ 2.20GHz' -> 'Intel Xeon at 2.20 GHz'."""
    name = re.sub(r"\((R|TM)\)|\bCPU\b", "", name).replace("@", "at")
    return " ".join(re.sub(r"(\d)GHz", r"\1 GHz", name).split())


def speed_summary(speed):
    """Same-GPU timings (speed.json): PlanFormer as the mean of its seeds, highest throughputs."""
    runs = list(speed["planformer"]["runs"].values())
    r2s = speed["raster2seq"]
    pf_views = mean(runs, "batch1_views", "mean_ms")
    pf_batch = runs[0]["batched"]["batch"]

    # Throughput: images per second of each measured setting (batch 1: one image after another)
    pf_rates = {1: 1000 / pf_views, pf_batch: mean(runs, "batched", "images_per_s")}
    rs_rates = {1: 1000 / r2s["batch1"]["mean_ms"]}
    rs_rates |= {int(size): row["images_per_s"] for size, row in r2s["batched"].items()}
    pf_best, rs_best = max(pf_rates, key=pf_rates.get), max(rs_rates, key=rs_rates.get)
    return {
        "gpu": short_gpu(speed["hardware"]["gpu"]), "cpu": speed["hardware"]["cpu"],
        "cpus": speed["hardware"]["cpus"], "images": speed["images"], "warmup": speed["warmup"],
        "pf_views": pf_views, "pf_views_median": mean(runs, "batch1_views", "median_ms"),
        "pf_network": float(np.mean([r["batch1_views"]["network"]["mean_ms"] for r in runs])),
        "pf_one_view": mean(runs, "batch1_one_view", "mean_ms"),
        "pf_rate": pf_rates[pf_best], "pf_rate_batch": pf_best, "pf_batch": pf_batch,
        "pf_workers": runs[0]["batched"]["workers"],
        "rs_latency": r2s["batch1"]["mean_ms"], "rs_median": r2s["batch1"]["median_ms"],
        "rs_rate": rs_rates[rs_best], "rs_rate_batch": rs_best, "rs_batches": sorted(rs_rates),
        "rs_measure_time": (r2s["measure_time_ms"] or {}).get("mean"),
        "latency_factor": (max(r2s["batch1"]["mean_ms"], pf_views)
                           / min(r2s["batch1"]["mean_ms"], pf_views)),
        "rate_factor": (max(pf_rates[pf_best], rs_rates[rs_best])
                        / min(pf_rates[pf_best], rs_rates[rs_best])),
    }


def mean(rows, key, metric=None):
    """Mean of row[key] (or of its metric entry) over rows (seeds)."""
    return float(np.mean([row[key] if metric is None else row[key][metric] for row in rows]))


def layout_groups(pairs):
    """Distinct images and groups (connected components) of the repeated test-layout pairs."""
    parent = {i: i for pair in pairs for i in pair}

    def root(i):
        """Union-find root of image i."""
        while parent[i] != i:
            i = parent[i]
        return i

    for a, b in pairs:
        parent[root(a)] = root(b)
    return len(parent), len({root(i) for i in parent})


def numbers(compare, overlap, finalist, repro, r2s_gpu, val, released, self_scores=None,
            speed=None, lengths=None, area=None):
    """Macro name (letters only, prefixed res in TeX) -> TeX value or pending marker."""
    m = {}

    missing_self_scores = pending("ground-truth self-scores (evaluator\\_ceiling.py)")
    test_self_scores = self_scores["test"] if self_scores else None
    for k, s in STEMS.items():
        m[f"Self{s}"] = (precise(test_self_scores["f1"][k]) if test_self_scores
                        else missing_self_scores)
    m["SelfRepeated"] = (
        score(100 * test_self_scores["repeated_vertices"] / test_self_scores["vertices"])
        if test_self_scores else missing_self_scores
    )

    # Protocol constants (study_a_rooms.py, study_a_finalist.py)
    m["Margin"] = f"{MARGIN:.1f}"
    m["Replicates"] = f"{BOOT_N:,}"
    m["Published"] = score(PUBLISHED)
    m["Tie"] = f"{TIE:.1f}"
    m["Seeds"] = str(len(RUN_SEEDS))

    # Raster2Seq: published and reproduced (official code and checkpoint, our scorer)
    for k, s in STEMS.items():
        m[f"Pub{s}"] = score(R2S_PUBLISHED[k.removesuffix("_f1")][2])
        m[f"Repro{s}"] = precise(reproduced(repro, k)) if repro else pending(NO_REPRO)
    released_r2s = repro["metrics"]["window_door"]["ours"][2] if repro else None
    m["ReproWdReleased"] = precise(released_r2s) if repro else pending(NO_REPRO)
    m["ReproMaxDiff"] = f"{repro['max_abs_diff']:.1f}" if repro else pending(NO_REPRO)
    m["ReproGap"] = (precise(PUBLISHED - repro["room_f1"]) if repro else pending(NO_REPRO))
    m["ReproImages"] = str(repro["images"]) if repro else pending(NO_REPRO)
    m["ReproGpuRoom"] = precise(r2s_gpu["room_f1"]) if r2s_gpu else pending(NO_GPU)
    m["ReproGpuName"] = tex(r2s_gpu.get("gpu") or "CUDA GPU") if r2s_gpu else pending(NO_GPU)
    m["ReproDeviceDelta"] = (signed(r2s_gpu["room_f1"] - repro["room_f1"]) if r2s_gpu and repro
                             else pending(NO_GPU))
    counted = r2s_gpu is not None and "parameters" in r2s_gpu
    m["RsParams"] = score(r2s_gpu["parameters"] / 1e6) if counted else pending(NO_GPU)
    m["RsSamplingMs"] = f"{1000 * R2S_SAMPLING_S:.0f}"
    m["RsGpu"] = R2S_GPU_NAME
    m["RsTrainHours"] = score(R2S_TRAIN_HOURS)

    # Layout overlap of the test split with train and val
    if overlap:
        repeated, groups = layout_groups(overlap["test_pairs"])
        closest = [r["closest"][0] for r in overlap["rows"] if r["seen"]]
    m["TestImages"] = str(overlap["images"]) if overlap else pending(NO_OVERLAP)
    m["SeenImages"] = str(len(overlap["seen"])) if overlap else pending(NO_OVERLAP)
    m["UnseenImages"] = str(overlap["unseen"]) if overlap else pending(NO_OVERLAP)
    m["SeenPercent"] = (score(100 * len(overlap["seen"]) / overlap["images"]) if overlap
                        else pending(NO_OVERLAP))
    m["SeenTrain"] = str(closest.count("train")) if overlap else pending(NO_OVERLAP)
    m["SeenVal"] = str(closest.count("val")) if overlap else pending(NO_OVERLAP)
    m["LeakFone"] = f"{overlap['leak_f1']:.0f}" if overlap else pending(NO_OVERLAP)
    m["LookupCandidates"] = str(overlap["candidates"]) if overlap else pending(NO_OVERLAP)
    m["RepeatPairs"] = str(len(overlap["test_pairs"])) if overlap else pending(NO_OVERLAP)
    m["RepeatImages"] = str(repeated) if overlap else pending(NO_OVERLAP)
    m["RepeatGroups"] = str(groups) if overlap else pending(NO_OVERLAP)

    # Finalist, chosen on val before any test run
    name = finalist["experiment"] if finalist else None
    m["Finalist"] = f"\\texttt{{{tex(name)}}}" if finalist else pending(NO_FINALIST)
    m["FinalistLabel"] = LABELS[name] if finalist else pending(NO_FINALIST)
    m["FinalistRoom"] = (precise(finalist["val"][name]["room_f1"]) if finalist
                         else pending(NO_FINALIST))
    m["FinalistMean"] = (precise(finalist["val"][name]["official_mean"]) if finalist
                         else pending(NO_FINALIST))
    m["FinalistDate"] = finalist["decided_at"][:10] if finalist else pending(NO_FINALIST)
    own = val.get(name, {}) if finalist else {}
    m["DecodeGain"] = decode_gain(own.values())
    m["TrainHours"] = hours_by_gpu(own.values())
    timed = (r for runs in val.values() for r in runs.values()
             if r["hours"] is not None and r["gpu"] is not None)
    longest = max(timed, key=lambda r: r["hours"], default=None)
    m["TrainHoursMax"] = (f"{score(longest['hours'])} h ({longest['gpu']})" if longest
                          else pending("val runs"))
    m["AblationSentence"] = ablation_sentence(val)
    m["Candidates"] = str(len(CANDIDATES))
    names = {"ink": "line tone", "paper": "paper tone", "scale": "resolution factor",
             "blur": "blur $\\sigma$ (px)", "noise": "noise $\\sigma$", "jpeg": "JPEG quality"}
    m["DegradeLevels"] = "; ".join(
        f"{level}: " + ", ".join(f"{names[k]} {v:g}" for k, v in effects.items())
        for level, effects in ROOM_DEGRADE.items())

    # Print and scan effects on val (val_degraded.json): Room F1 drop of the finalist's seeds and
    # of the scan-trained variant at each ROOM_DEGRADE level
    for prefix, rows in (("Deg", own), ("ScanDeg", val.get("rooms_scan", {}))):
        for level in ROOM_DEGRADE:
            drop = degraded_drop(rows, level)
            m[f"{prefix}{level.title()}"] = (signed(drop) if drop is not None
                                             else pending("degraded val (--degraded)"))

    # Candidates losing the least and the most at the strongest level (all seeds degraded)
    strongest = tuple(ROOM_DEGRADE)[-1]
    drops = {e: degraded_drop(val.get(e, {}), strongest) for e in CANDIDATES
             if len(val.get(e, {})) == len(RUN_SEEDS)
             and all(r.get("degraded") for r in val[e].values())}
    complete = len(drops) == len(CANDIDATES)
    least = max(drops, key=drops.get) if complete else None  # Drops are negative
    most = min(drops, key=drops.get) if complete else None
    no_deg = pending("degraded val of every candidate seed")
    m["DegLeastLabel"] = LABELS[least] if complete else no_deg
    m["DegLeastStrong"] = signed(drops[least]) if complete else no_deg
    m["DegMostLabel"] = LABELS[most] if complete else no_deg
    m["DegMostStrong"] = signed(drops[most]) if complete else no_deg

    # Test: the finalist's seeds against the reproduced Raster2Seq, paired by building cluster
    for k, s in STEMS.items():
        row = compare["metrics"][k] if compare else None
        m[f"Pf{s}"] = precise(row["planformer"]) if row else pending(NO_TEST)
        m[f"Pf{s}Low"] = precise(row["planformer_ci95"][0]) if row else pending(NO_TEST)
        m[f"Pf{s}High"] = precise(row["planformer_ci95"][1]) if row else pending(NO_TEST)
        m[f"Pf{s}Sd"] = precise(row["seed_sd"]) if row else pending(NO_TEST)
        m[f"Rs{s}Low"] = precise(row["raster2seq_ci95"][0]) if row else pending(NO_TEST)
        m[f"Rs{s}High"] = precise(row["raster2seq_ci95"][1]) if row else pending(NO_TEST)
        m[f"Diff{s}"] = signed(row["difference"]) if row else pending(NO_TEST)
        m[f"Diff{s}Low"] = signed(row["difference_ci95"][0]) if row else pending(NO_TEST)
        m[f"Diff{s}High"] = signed(row["difference_ci95"][1]) if row else pending(NO_TEST)
    room = compare["metrics"][PRIMARY] if compare else None
    m["PfWdReleased"] = (precise(float(np.mean(released))) if released
                         else pending("released W\\&D of the test runs (test.json)"))

    # The frozen decision: 2 superior, 1 non-inferior only, 0 neither, 9 pending (claims.tex)
    m["DecisionCode"] = "9"
    if compare and compare["superior"]:
        m["DecisionCode"] = "2"
    elif compare and compare["non_inferior"]:
        m["DecisionCode"] = "1"
    elif compare:
        m["DecisionCode"] = "0"
    m["DecisionSentence"] = (rule_sentence(compare, "on the primary metric") if compare
                             else pending(NO_TEST))
    m["DecisionWord"] = word(compare) if compare else pending(NO_TEST)
    if compare:
        low, high = room["planformer_ci95"]
        side = "lies above" if compare["above_published"] else "does not lie entirely above"
        m["AbovePublishedSentence"] = (f"PlanFormer's own 95\\,\\% interval ({precise(low)} to "
                                       f"{precise(high)}) {side} the published {score(PUBLISHED)}.")
    else:
        m["AbovePublishedSentence"] = pending(NO_TEST)
    m["SecondarySentence"] = (secondary_sentence(compare["metrics"]) if compare
                              else pending(NO_TEST))
    m["Clusters"] = str(compare["clusters"]) if compare else pending(NO_TEST)
    m["Buildings"] = str(compare["buildings"]) if compare else pending(NO_TEST)

    # Secondary analyses of the same test pass
    seeds = list(compare["seeds"].values()) if compare else []
    m["SeedsNonInferior"] = str(sum(s["non_inferior"] for s in seeds)) if compare else pending(
        NO_TEST)
    m["SeedsSuperior"] = str(sum(s["superior"] for s in seeds)) if compare else pending(NO_TEST)
    unseen = compare["unseen"] if compare else None
    m["UnseenTested"] = str(unseen["images"]) if compare else pending(NO_TEST)
    m["UnseenPf"] = precise(unseen["metrics"][PRIMARY]["planformer"]) if compare else pending(
        NO_TEST)
    m["UnseenRs"] = precise(unseen["metrics"][PRIMARY]["raster2seq"]) if compare else pending(
        NO_TEST)
    m["UnseenDiff"] = signed(unseen["metrics"][PRIMARY]["difference"]) if compare else pending(
        NO_TEST)
    m["UnseenDiffLow"] = (signed(unseen["metrics"][PRIMARY]["difference_ci95"][0]) if compare
                          else pending(NO_TEST))
    m["UnseenDiffHigh"] = (signed(unseen["metrics"][PRIMARY]["difference_ci95"][1]) if compare
                           else pending(NO_TEST))
    overlap_row = compare["checks"]["overlap_filter"] if compare else None
    m["OverlapPfDelta"] = (signed(overlap_row["planformer"] - room["planformer"]) if compare
                           else pending(NO_TEST))
    m["OverlapRsDelta"] = (signed(overlap_row["raster2seq"] - room["raster2seq"]) if compare
                           else pending(NO_TEST))
    variants = compare["variants_room_f1"] if compare else {}
    pf_room = room["planformer"] if compare else None
    m["NoTta"] = precise(variants["no_tta"]) if compare else pending(NO_TEST)
    m["NoTtaDelta"] = signed(variants["no_tta"] - pf_room) if compare else pending(NO_TEST)
    m["DefaultDecode"] = precise(variants["default_decode"]) if compare else pending(NO_TEST)
    m["DefaultDecodeDelta"] = (signed(variants["default_decode"] - pf_room) if compare
                               else pending(NO_TEST))

    # Seed ensemble (pre-registered, descriptive): one decode over the mean probabilities
    ens = (compare or {}).get("ensemble")
    m["EnsembleAvailable"] = "1" if ens else "0"
    no_ens = pending("ensemble (planformer\\_rooms\\_ensemble.py)")
    for k, s in STEMS.items():
        row = ens["metrics"][k] if ens else None
        m[f"Ens{s}"] = precise(row["planformer"]) if ens else no_ens
        m[f"Ens{s}Delta"] = (signed(row["planformer"] - compare["metrics"][k]["planformer"])
                             if ens else no_ens)
    ens_room = ens["metrics"][PRIMARY] if ens else None
    m["EnsDiff"] = signed(ens_room["difference"]) if ens else no_ens
    m["EnsDiffLow"] = signed(ens_room["difference_ci95"][0]) if ens else no_ens
    m["EnsDiffHigh"] = signed(ens_room["difference_ci95"][1]) if ens else no_ens
    m["EnsParams"] = score(ens["efficiency"]["parameters"] / 1e6) if ens else no_ens
    m["EnsGflopsTta"] = score(8 * ens["efficiency"]["gflops_per_view"]) if ens else no_ens

    # Efficiency on the test GPU (mean over the tested seeds)
    cost = compare["efficiency"] if compare else []
    m["Params"] = score(cost[0]["parameters"] / 1e6) if cost else pending(NO_TEST)
    m["Gflops"] = score(cost[0]["gflops_per_view"]) if cost else pending(NO_TEST)
    m["GflopsTta"] = score(8 * cost[0]["gflops_per_view"]) if cost else pending(NO_TEST)

    # Speed of both methods end to end on one GPU (speed.py), PlanFormer with eight views
    sp = speed_summary(speed) if speed else None
    no_speed = pending(NO_SPEED)
    m["SpeedGpu"] = sp["gpu"] if sp else no_speed
    m["SpeedCpu"] = tex(short_cpu(sp["cpu"] or "unknown CPU")) if sp else no_speed
    m["SpeedCpus"] = str(sp["cpus"]) if sp else no_speed
    m["SpeedImages"] = str(sp["images"]) if sp else no_speed
    m["SpeedWarmup"] = str(sp["warmup"]) if sp else no_speed
    m["PfLatency"] = score(sp["pf_views"]) if sp else no_speed
    m["PfLatencyMedian"] = score(sp["pf_views_median"]) if sp else no_speed
    m["PfLatencyNetwork"] = score(sp["pf_network"]) if sp else no_speed
    m["PfLatencyOneView"] = score(sp["pf_one_view"]) if sp else no_speed
    m["RsLatency"] = score(sp["rs_latency"]) if sp else no_speed
    m["RsLatencyMedian"] = score(sp["rs_median"]) if sp else no_speed
    m["LatencyFactor"] = score(sp["latency_factor"]) if sp else no_speed
    m["LatencyWord"] = ("faster" if sp["pf_views"] < sp["rs_latency"] else "slower") if sp \
        else no_speed
    m["PfThroughput"] = score(sp["pf_rate"]) if sp else no_speed
    m["PfThroughputBatch"] = str(sp["pf_rate_batch"]) if sp else no_speed
    m["PfBatch"] = str(sp["pf_batch"]) if sp else no_speed
    m["PfWorkers"] = str(sp["pf_workers"]) if sp else no_speed
    m["RsThroughput"] = score(sp["rs_rate"]) if sp else no_speed
    m["RsThroughputBatch"] = str(sp["rs_rate_batch"]) if sp else no_speed
    m["RsBatches"] = (", ".join(map(str, sp["rs_batches"][:-1])) + f" and {sp['rs_batches'][-1]}"
                      if sp else no_speed)
    m["ThroughputFactor"] = score(sp["rate_factor"]) if sp else no_speed
    m["ThroughputWord"] = ("higher" if sp["pf_rate"] > sp["rs_rate"] else "lower") if sp \
        else no_speed
    m["RsMeasureTime"] = (f"{sp['rs_measure_time']:.0f}" if sp and sp["rs_measure_time"]
                          else no_speed)

    # Raster2Seq's time per image against its output length (the protocol times test image 0)
    no_fit = pending(NO_LENGTHS)
    m["RsLengthR"] = precise(lengths["r"]) if lengths else no_fit
    m["RsMsPerItem"] = score(lengths["ms_per_item"]) if lengths else no_fit
    m["RsProtocolLength"] = str(lengths["protocol"]) if lengths else no_fit
    m["RsMedianLength"] = f"{lengths['median']:.0f}" if lengths else no_fit
    m["RsProtocolShare"] = f"{100 * lengths['share_shorter']:.0f}" if lengths else no_fit

    # Room areas (study_a_area.py): exploratory, computed after the test pass; PlanFormer as the
    # mean of the seeds, percent of rooms or plans, paired differences in percentage points
    no_area = pending(NO_AREA)
    stems = {"Found": "found", "Median": "median_error", "RoomsThree": "rooms_within_target",
             "PlansUnion": "plans_union_within_target", "PlansAll": "plans_all_within_target"}
    for stem, k in stems.items():
        m[f"AreaPf{stem}"] = score(100 * area["planformer"][k]["mean"]) if area else no_area
        m[f"AreaRs{stem}"] = score(100 * area["raster2seq"][k]) if area else no_area
    m["AreaGtRooms"] = f"{area['raster2seq']['gt_rooms']:,.0f}" if area else no_area
    for stem, k in (("Rooms", "rooms_within_target"), ("Median", "median_error")):
        row = area["paired"][k] if area else None
        m[f"AreaDiff{stem}"] = signed(100 * row["difference"]) if area else no_area
        m[f"AreaDiff{stem}Low"] = signed(100 * row["difference_ci95"][0]) if area else no_area
        m[f"AreaDiff{stem}High"] = signed(100 * row["difference_ci95"][1]) if area else no_area
    floor = area["resolution_floor"]["0.5"] if area else None
    m["AreaFloorHalf"] = score(100 * floor["over_target"]) if area else no_area
    m["AreaFloorHalfMedian"] = score(100 * floor["median_change"]) if area else no_area
    return m


def main_table(compare, repro, released):
    """Per official metric: Raster2Seq published and reproduced, PlanFormer, the difference."""
    lines = ["\\begin{tabular}{@{}lcccc@{}}", "\\toprule",
             "Metric & Raster2Seq, published & Raster2Seq, reproduced & PlanFormer, "
             f"{len(RUN_SEEDS)} seeds & Difference \\\\",
             "\\midrule"]
    for k in OFFICIAL:
        row = compare["metrics"][k] if compare else None
        published = score(R2S_PUBLISHED[k.removesuffix("_f1")][2])
        ours = score(reproduced(repro, k)) if repro else pending("reproduction")
        ours += f" {span(row['raster2seq_ci95'])}" if row else ""
        pf = f"{score(row['planformer'])} {span(row['planformer_ci95'])}" if row else pending(
            "test")
        diff = (f"{signed(row['difference'])} {span(row['difference_ci95'], signed)}" if row
                else pending("test"))
        bold = "\\textbf{" + HEADS[k] + "}" if k == PRIMARY else HEADS[k]
        lines.append(f"{bold} & {published} & {ours} & {pf} & {diff} \\\\")

    # Window and door against the released rectangle GT (no interval, no published value)
    r2s = repro["metrics"]["window_door"]["ours"][2] if repro else None
    pf = float(np.mean(released)) if released else None
    lines += ["\\midrule",
              f"W\\&D, released GT & -- & {score(r2s) if repro else pending('reproduction')} & "
              f"{score(pf) if released else pending('test')} & "
              f"{signed(pf - r2s) if released and repro else pending('test')} \\\\",
              "\\bottomrule", "\\end{tabular}"]
    return lines


def published_table(compare, repro):
    """Published CubiCasa5K test F1 of earlier methods next to the reproduction and PlanFormer."""
    lines = ["\\begin{tabular}{@{}lccccc@{}}", "\\toprule",
             "Method & " + " & ".join(HEADS[k] for k in OFFICIAL) + " \\\\", "\\midrule"]
    for method, (key, values) in BASELINES.items():
        cells = ["--" if v is None else score(v) for v in values]
        lines.append(f"{method}~\\cite{{{key}}} & " + " & ".join(cells) + " \\\\")
    cells = [score(R2S_PUBLISHED[k.removesuffix("_f1")][2]) for k in OFFICIAL]
    lines.append("Raster2Seq~\\cite{phung2026raster2seq} & " + " & ".join(cells) + " \\\\")
    lines.append("\\midrule")
    cells = [score(reproduced(repro, k)) if repro else pending("reproduction") for k in OFFICIAL]
    lines.append("Raster2Seq, reproduced & " + " & ".join(cells) + " \\\\")
    cells = [score(compare["metrics"][k]["planformer"]) if compare else pending("test")
             for k in OFFICIAL]
    lines += ["PlanFormer (ours) & " + " & ".join(cells) + " \\\\", "\\bottomrule",
              "\\end{tabular}"]
    return lines


def seeds_table(compare):
    """Per tested seed: the five F1s, its paired Room F1 difference and verdict; mean and SD."""
    heads = " & ".join(HEADS[k] for k in OFFICIAL)
    lines = ["\\begin{tabular}{@{}lcccccc@{\\hspace{6pt}}l@{}}", "\\toprule",
             f"Seed & {heads} & $\\Delta$ Room [95\\,\\% CI] & Verdict \\\\", "\\midrule"]
    if compare is None:
        return lines + [f"\\multicolumn{{8}}{{c}}{{{pending('test')}}} \\\\", "\\bottomrule",
                        "\\end{tabular}"]
    for name, seed in sorted(compare["seeds"].items()):
        cells = [score(seed["metrics"][k]["planformer"]) for k in OFFICIAL]
        room = seed["metrics"][PRIMARY]
        lines.append(f"{name.rsplit('-s', 1)[1]} & " + " & ".join(cells)
                     + f" & {signed(room['difference'])} {span(room['difference_ci95'], signed)}"
                     + f" & {word(seed)} \\\\")
    metrics = compare["metrics"]
    room = metrics[PRIMARY]
    lines += ["\\midrule",
              "Mean & " + " & ".join(score(metrics[k]["planformer"]) for k in OFFICIAL)
              + f" & {signed(room['difference'])} {span(room['difference_ci95'], signed)}"
              + f" & {word(compare)} \\\\",
              "SD & " + " & ".join(precise(metrics[k]["seed_sd"]) for k in OFFICIAL)
              + " & & \\\\", "\\bottomrule", "\\end{tabular}"]
    return lines


def robust_table(compare):
    """Primary metric under the pre-registered secondary analyses of the same test pass."""
    lines = ["\\begin{tabular}{@{}lrccc@{\\hspace{5pt}}l@{}}", "\\toprule",
             "Analysis & Images & PF & R2S & Difference [95\\,\\% CI] & Verdict \\\\",
             "\\midrule"]
    labels = ("All images (primary)", "Unflagged by layout audit", "Overlap filter on",
              "Room IoU 0.75", "Raster2Seq run on a GPU", "One view (no TTA)", "Untuned decode",
              "Ensemble of the seeds")
    if compare is None:
        rows = [f"{label} & \\multicolumn{{5}}{{c}}{{{pending('test')}}} \\\\" for label in labels]
        return lines + rows + ["\\bottomrule", "\\end{tabular}"]

    # Every row paired by building cluster against Raster2Seq on the same test images
    n = compare["images"]
    rows = {"All images (primary)": (compare["metrics"][PRIMARY], n),
            "Unflagged by layout audit": (compare["unseen"]["metrics"][PRIMARY],
                                         compare["unseen"]["images"]),
            "Overlap filter on": (compare["checks"]["overlap_filter"], n),
            "Room IoU 0.75": (compare["checks"]["room_iou_0.75"], n),
            "Raster2Seq run on a GPU": (compare["checks"].get("raster2seq_cuda"), n),
            "One view (no TTA)": (compare["variants"]["no_tta"], n),
            "Untuned decode": (compare["variants"]["default_decode"], n),
            "Ensemble of the seeds": ((compare.get("ensemble") or {}).get("metrics", {}).get(
                PRIMARY), n)}
    missing = {"Raster2Seq run on a GPU": "GPU reproduction",
               "Ensemble of the seeds": "ensemble (planformer\\_rooms\\_ensemble.py)"}
    for label in labels:
        row, n = rows[label]
        if row is None:
            lines.append(f"{label} & \\multicolumn{{5}}{{c}}{{{pending(missing[label])}}} \\\\")
            continue
        lines.append(f"{label} & {n} & {score(row['planformer'])} & {score(row['raster2seq'])} & "
                     f"{signed(row['difference'])} {span(row['difference_ci95'], signed)} & "
                     f"{word(decision({PRIMARY: row}))} \\\\")
    return lines + ["\\bottomrule", "\\end{tabular}"]


def efficiency_table(compare, r2s_gpu, val, finalist, speed):
    """Parameters, FLOPs, same-GPU batch-1 time and throughput (speed.json), training per seed."""
    cost = compare["efficiency"] if compare else []
    own = val.get(finalist["experiment"], {}) if finalist else {}
    hours = hours_by_gpu(own.values())
    sp = speed_summary(speed) if speed else None
    no_speed = pending(NO_SPEED)
    lines = ["\\begin{tabular}{@{}lrrrrl@{}}", "\\toprule",
             "Method & Params & GFLOPs & Batch 1 & Throughput & Training \\\\",
             " & (M) & per view & (ms/img) & (img/s) & per seed \\\\", "\\midrule"]
    size = (f"{score(cost[0]['parameters'] / 1e6)} & {score(cost[0]['gflops_per_view'])}" if cost
            else f"\\multicolumn{{2}}{{c}}{{{pending(NO_TEST)}}}")
    for label, latency, rate in (("PlanFormer, 8 views", "pf_views", "pf_rate"),
                                 ("PlanFormer, 1 view", "pf_one_view", None)):
        timing = (f"{score(sp[latency])} & {score(sp[rate]) if rate else '--'}" if sp
                  else f"\\multicolumn{{2}}{{c}}{{{no_speed}}}")
        lines.append(f"{label} & {size} & {timing} & {hours} \\\\")
    # Raster2Seq: parameters counted from the released model, timed on the same GPU; training
    # as published (A6000)
    counted = r2s_gpu is not None and "parameters" in r2s_gpu
    params = score(r2s_gpu["parameters"] / 1e6) if counted else pending(NO_GPU)
    timing = (f"{score(sp['rs_latency'])} & {score(sp['rs_rate'])}" if sp
              else f"\\multicolumn{{2}}{{c}}{{{no_speed}}}")
    lines += [f"Raster2Seq & {params} & -- & {timing} & "
              f"{score(R2S_TRAIN_HOURS)} h ({R2S_GPU_NAME}) \\\\", "\\bottomrule",
              "\\end{tabular}"]
    return lines


def val_table(val, finalist):
    """Validation only: candidates and single-setting variants, tuned decode and 8 views."""
    lines = ["\\begin{tabular}{@{}lc" + "c" * len(OFFICIAL) + "ccc@{}}", "\\toprule",
             "Configuration & Seeds & " + " & ".join(HEADS[k] for k in OFFICIAL)
             + " & Mean & Decode gain & Hours \\\\", "\\midrule"]
    chosen = finalist["experiment"] if finalist else None
    for experiment in (*CANDIDATES, *VARIANTS):
        if experiment == VARIANTS[0]:
            lines.append("\\midrule")
        label = LABELS[experiment] + ("$^\\dagger$" if experiment == chosen else "")
        runs = val.get(experiment)
        if not runs:
            what = pending(f"val results for {tex(experiment)}")
            lines.append(f"{label} & -- & \\multicolumn{{{len(OFFICIAL) + 3}}}{{c}}{{{what}}} \\\\")
            continue
        rows = runs.values()
        cells = [score(mean(rows, "val", k)) for k in OFFICIAL]
        five = float(np.mean([mean(rows, "val", k) for k in OFFICIAL]))
        incomplete = experiment in CANDIDATES and len(runs) < len(RUN_SEEDS)
        seed_count = f"{len(runs)} {pending('remaining seeds')}" if incomplete else str(len(runs))
        lines.append(f"{label} & {seed_count} & " + " & ".join(cells)
                     + f" & {score(five)} & {decode_gain(rows)} & {hours_by_gpu(rows)} \\\\")
    return lines + ["\\bottomrule", "\\end{tabular}"]


def degraded_drop(rows, level):
    """Mean val Room F1 change of the runs' degraded copies at level (None while none is done)."""
    done = [r["degraded"] for r in rows.values() if r.get("degraded")]
    return (float(np.mean([d["levels"][level][PRIMARY] - d["clean"][PRIMARY] for d in done]))
            if done else None)


def degraded_table(val, finalist):
    """Val Room F1 clean and on each ROOM_DEGRADE copy: candidates and the scan-trained variant."""
    levels = tuple(ROOM_DEGRADE)
    lines = ["\\begin{tabular}{@{}lc" + "c" * (1 + len(levels)) + "@{}}", "\\toprule",
             "Configuration & Seeds & Clean & " + " & ".join(v.title() for v in levels)
             + " \\\\", "\\midrule"]
    chosen = finalist["experiment"] if finalist else None
    for experiment in DEGRADED:
        if experiment == "rooms_scan":
            lines.append("\\midrule")
        label = LABELS[experiment] + ("$^\\dagger$" if experiment == chosen else "")
        rows = [r["degraded"] for r in val.get(experiment, {}).values() if r.get("degraded")]
        if not rows:
            what = pending(f"degraded val results for {tex(experiment)}")
            lines.append(f"{label} & -- & \\multicolumn{{{1 + len(levels)}}}{{c}}{{{what}}} \\\\")
            continue
        cells = [score(float(np.mean([r["clean"][PRIMARY] for r in rows])))]
        cells += [score(float(np.mean([r["levels"][v][PRIMARY] for r in rows]))) for v in levels]
        expected = len(RUN_SEEDS) if experiment in CANDIDATES else len(val[experiment])
        seed_count = (f"{len(rows)} {pending('remaining seeds')}"
                      if len(rows) < expected else str(len(rows)))
        lines.append(f"{label} & {seed_count} & " + " & ".join(cells) + " \\\\")
    return lines + ["\\bottomrule", "\\end{tabular}"]


def decode_table(val, finalist):
    """Decode settings: default, search grid on val and the tuned values of the finalist seeds."""
    own = val.get(finalist["experiment"], {}) if finalist else {}
    seeds = "/".join(str(s) for s in sorted(own)) or "seeds"
    lines = ["\\begin{tabular}{@{}lrll@{}}", "\\toprule",
             f"Setting & Default & Val grid & Tuned ({seeds}) \\\\", "\\midrule"]
    for name, default in ROOM_DECODE.items():
        grid = ", ".join(f"{v:g}" for v in ROOM_TUNE[name]) if name in ROOM_TUNE else "--"
        tuned = "/".join(f"{own[s]['decode'][name]:g}" for s in sorted(own))
        if name not in ROOM_TUNE:
            tuned = "--"
        elif not own:
            tuned = pending("val runs")
        lines.append(f"\\texttt{{{tex(name)}}} & {default:g} & {grid} & {tuned} \\\\")
    return lines + ["\\bottomrule", "\\end{tabular}"]


def write(name, lines, sources):
    """Write generated/<name>.tex with a header naming its sources."""
    header = [f"% Generated by make_tables.py from {', '.join(sources)}; never edit by hand."]
    (GENERATED / f"{name}.tex").write_text("\n".join(header + lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, help="Use this folder of room runs explicitly")
    parser.add_argument("--figures", type=Path, default=FIGURE_SOURCE,
                        help="research/figures/rooms.py output folder")
    args = parser.parse_args()

    # Inputs (None while missing -> pending markers in the draft)
    compare = read(COMPARE)
    overlap = read(OVERLAP_FILE)
    finalist = read(FINALIST)
    repro = read(R2S_CPU)
    r2s_gpu = read(R2S_GPU)
    speed = read(SPEED_FILE)
    roots = (args.runs,) if args.runs else (RUNS, COLAB_RUNS)
    val = {experiment: finished(experiment, roots) for experiment in (*CANDIDATES, *VARIANTS)}
    released = []
    for name in (compare or {}).get("runs", []):
        folders = [root / name for root in roots]
        folders += [Path(d) for d in compare.get("run_dirs", []) if Path(d).name == name]
        test = next((read(f / "test.json") for f in folders if (f / "test.json").is_file()), None)
        if test:
            released.append(test["metrics"]["window_door_released_f1"])
    if len(released) != len((compare or {}).get("runs", [])):
        released = []

    # Macros and tables
    GENERATED.mkdir(exist_ok=True)
    lengths = length_fit(read(R2S_SPEED_FILE), read(R2S_PREDICTIONS))
    macros = numbers(compare, overlap, finalist, repro, r2s_gpu, val, released,
                     read(SELF_SCORE_FILE), speed, lengths, read(AREA_FILE))
    write("numbers", [f"\\newcommand\\res{k}{{{v}}}" for k, v in macros.items()],
          ["rooms_compare.json", "cubicasa_overlap.json", "study_a_finalist.json",
           "reproduction.json", "evaluator_ceiling.json", "speed.json",
           "speed_raster2seq.json", "Raster2Seq predictions.json", "rooms_area.json",
           "run folders"])
    write("tab_main", main_table(compare, repro, released),
          ["rooms_compare.json", "reproduction.json", "test.json"])
    write("tab_published", published_table(compare, repro),
          ["Raster2Seq Table 1", "reproduction.json", "rooms_compare.json"])
    write("tab_seeds", seeds_table(compare), ["rooms_compare.json"])
    write("tab_robust", robust_table(compare), ["rooms_compare.json"])
    write("tab_efficiency", efficiency_table(compare, r2s_gpu, val, finalist, speed),
          ["rooms_compare.json", "speed.json", "Raster2Seq GPU eval", "metrics.jsonl"])
    write("tab_val", val_table(val, finalist),
          ["result.json", "decode.json", "metrics.jsonl"])
    write("tab_decode", decode_table(val, finalist), ["planformer/config.py", "result.json"])
    write("tab_degraded", degraded_table(val, finalist),
          ["val_degraded.json", "planformer/config.py"])

    # Figures: research/figures/rooms.py PDFs (val curves of the finalist's first seed)
    FIGURES.mkdir(exist_ok=True)
    sources = {name: args.figures / f"{name}.pdf" for name in FIGURE_NAMES}
    if finalist:
        sources["val_curves"] = args.figures / sorted(finalist["runs"])[0] / "val_curves.pdf"
    copied = [name for name, path in sources.items() if path.is_file()]
    for name in copied:
        shutil.copyfile(sources[name], FIGURES / f"{name}.pdf")

    # Summary
    texts = [path.read_text() for path in GENERATED.glob("*.tex")]
    marks = sum(text.count("\\pending{") for text in texts)
    found = {"compare": compare, "overlap": overlap, "finalist": finalist, "reproduction": repro,
             "r2s_gpu": r2s_gpu}
    print(f"inputs: {', '.join(k for k, v in found.items() if v)} found; "
          f"missing: {', '.join(k for k, v in found.items() if not v) or 'none'}")
    print(f"val runs: {', '.join(f'{k} {len(v)}' for k, v in val.items())}")
    print(f"{len(macros)} macros, {marks} pending marks in generated/ "
          f"(the final build stops while any is left); figures copied: {copied or 'none'}")
    print(f"-> {GENERATED}, {FIGURES}")
