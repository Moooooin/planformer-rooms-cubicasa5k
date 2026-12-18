"""Room-stage figures: learning curves of run folders, the Study A comparison, test examples."""

import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import orjson

from research.benchmarks import published
from research.figures import style

PROXY = ("room_f1", "room_sem_f1", "corner_f1", "wd_f1")  # Val proxy scores per epoch (rooms.py)
OFFICIAL = ("room_f1", "room_sem_f1", "corner_f1", "angle_f1", "window_door_f1")
NAMES = {
    "room_f1": "Room", "room_sem_f1": "Room semantic", "corner_f1": "Corner",
    "angle_f1": "Angle", "window_door_f1": "Window & door", "wd_f1": "Window & door",
}
PUBLISHED = {"room_f1": 88.7, "corner_f1": 59.4, "angle_f1": 37.4, "room_sem_f1": 63.8,
             "window_door_f1": 77.8}  # Raster2Seq, CubiCasa5K test (paper v3, Table 10)
EXAMPLES = 4  # Rows of the example figure
DEGRADED_EXAMPLES = (3, 120)  # Val images of the degraded-copy figure (never test images)
FRAME = 256  # Evaluation frame px of images, GT and predictions
CARD_SCALE = 3  # Model-card grid: panels upsampled before drawing, so the outlines stay sharp
ROOM_COLOURS = (  # Fill per room category 0-8 (config.ROOM_CATEGORIES order), light over the plan
    (134, 239, 172), (253, 224, 71), (147, 197, 253), (196, 181, 253), (103, 232, 249),
    (253, 164, 175), (214, 211, 209), (253, 186, 116), (228, 228, 231))
OPENING_COLOURS = {9: (37, 99, 235), 10: (220, 38, 38)}  # Window blue, door red (ROOM_OPENINGS)


def load_run(folder):
    """Run folder -> name and its epoch records (metrics.jsonl; finished or still running)."""
    lines = (folder / "metrics.jsonl").read_text().splitlines()
    return {"name": folder.name, "epochs": [json.loads(line) for line in lines]}


def plot_run(run, out):
    """One run: the four val proxy scores per epoch, room F1 black, the best epoch dotted."""
    x = [e["epoch"] for e in run["epochs"]]
    series = {NAMES[k]: [e["val"][k] for e in run["epochs"]] for k in PROXY}
    fig, ax = plt.subplots()
    style.lines(ax, x, series, highlight=NAMES["room_f1"])
    best = [e for e in run["epochs"] if e["best"]][-1]["epoch"]
    ax.axvline(best, color=style.GREY, linestyle=":", linewidth=1.6)
    ax.set(xlabel="epoch", ylabel="validation F1 (proxy scorer)", xlim=(x[0], max(x[-1], 2)))
    style.zoom(ax, [v for values in series.values() for v in values])
    style.integer_x(ax)
    style.legend_below(ax)
    ax.set_title(run["name"], loc="left")
    style.save(fig, out / run["name"] / "val_curves")


def plot_seeds(runs, metric, out):
    """One val proxy score per epoch for every run (seeds of a configuration side by side)."""
    fig, ax = plt.subplots()
    series = {run["name"]: [e["val"][metric] for e in run["epochs"]] for run in runs}
    longest = max(runs, key=lambda run: len(run["epochs"]))
    x = [e["epoch"] for e in longest["epochs"]]
    for i, (name, y) in enumerate(series.items()):
        color, dash = (style.HIGHLIGHT, "-") if i == 0 else style.SERIES[i - 1]
        ax.plot(x[:len(y)], y, color=color, linestyle=dash, label=name,
                linewidth=3.2 if i == 0 else 1.8)
    ax.set(xlabel="epoch", ylabel=f"validation {NAMES[metric]} F1 (proxy)")
    style.zoom(ax, [v for values in series.values() for v in values])
    style.integer_x(ax)
    style.legend_below(ax)
    style.save(fig, out / f"seeds_{metric}")


def plot_compare(result, out):
    """Test F1 per metric: PlanFormer (mean of seeds), Raster2Seq reproduced and published."""
    metrics = result["metrics"]
    groups = [NAMES[k] for k in OFFICIAL]
    rows = {
        "PlanFormer": ([metrics[k]["planformer"] for k in OFFICIAL],
                       [metrics[k]["planformer_ci95"] for k in OFFICIAL], style.HIGHLIGHT),
        "Raster2Seq (reproduced)": ([metrics[k]["raster2seq"] for k in OFFICIAL],
                                    [metrics[k]["raster2seq_ci95"] for k in OFFICIAL], style.GREY),
        "Raster2Seq (published)": ([PUBLISHED[k] for k in OFFICIAL], None, style.LIGHT),
    }
    fig, ax = plt.subplots()
    width = style.BAR_WIDTH / len(rows)
    for i, (name, (values, errors, color)) in enumerate(rows.items()):
        x = np.arange(len(groups)) + (i - (len(rows) - 1) / 2) * width
        yerr = None
        if errors is not None:
            yerr = [[v - low for v, (low, _) in zip(values, errors, strict=True)],
                    [high - v for v, (_, high) in zip(values, errors, strict=True)]]
        ax.bar(x, values, width=width * 0.92, color=color, label=name, yerr=yerr,
               ecolor=style.TEXT, error_kw={"capsize": 3, "linewidth": 1})
        tops = values if errors is None else [high for _, high in errors]
        for xi, value, top in zip(x, values, tops, strict=True):
            ax.text(xi, top + 0.8, f"{value:.1f}", ha="center", va="bottom", fontsize=9,
                    fontweight="bold" if name == "PlanFormer" else "normal")
    ax.set_xticks(range(len(groups)), groups)
    ax.set(ylabel="test F1 (%)", ylim=(0, 100))
    style.legend_below(ax)
    seeds = len(result["runs"])
    ax.set_title(f"CubiCasa5K test, {result['images']} images, {seeds} seed{'s' * (seeds > 1)}",
                 loc="left")
    style.save(fig, out / "study_a_test")


def plot_differences(result, out):
    """PlanFormer - Raster2Seq per metric with the paired 95 % interval, margin and zero."""
    metrics = result["metrics"]
    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    for i, k in enumerate(OFFICIAL):
        low, high = metrics[k]["difference_ci95"]
        primary = k == result["primary"]
        color = style.HIGHLIGHT if primary else style.MID
        y = len(OFFICIAL) - 1 - i
        ax.plot([low, high], [y, y], color=color, linewidth=3.2 if primary else 1.8)
        ax.plot(metrics[k]["difference"], y, "o", color=color, markersize=8)
        ax.text(high + 0.15, y, f"{metrics[k]['difference']:+.2f}  [{low:+.2f}, {high:+.2f}]",
                va="center", fontsize=10, fontweight="bold" if primary else "normal")
    ax.axvline(0, color=style.TEXT, linewidth=1)
    ax.axvline(-result["margin"], color=style.GREY, linestyle="--", linewidth=1.4)
    ax.set_yticks(range(len(OFFICIAL)), [NAMES[k] for k in reversed(OFFICIAL)])
    ax.set_xlabel("PlanFormer - Raster2Seq, F1 points (paired 95 % interval over buildings)")
    left, right = ax.get_xlim()
    ax.set_xlim(min(left, -result["margin"] - 0.5), right + 2.5)
    style.save(fig, out / "study_a_differences")


def plot_leaderboard(result, out):
    """Test Room F1 of the published methods, the reproduced Raster2Seq and PlanFormer (CIs)."""
    rows = [(f"{name} (published)", row["room_f1"], None, style.LIGHT)
            for name, row in sorted(published.table().items(), key=lambda i: i[1]["room_f1"])]
    room = result["metrics"]["room_f1"]
    rows += [("Raster2Seq (reproduced)", room["raster2seq"], room["raster2seq_ci95"], style.GREY),
             ("PlanFormer", room["planformer"], room["planformer_ci95"], style.HIGHLIGHT)]
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    for y, (name, value, ci, color) in enumerate(rows):  # Dots: the axis does not start at 0
        if ci is not None:
            ax.plot(ci, [y, y], color=color, linewidth=3.2 if name == "PlanFormer" else 2)
        ax.plot(value, y, "o", color=color if ci else style.MID, markersize=9)
        ax.text((ci[1] if ci else value) + 0.6, y, f"{value:.1f}", va="center", fontsize=10,
                fontweight="bold" if name == "PlanFormer" else "normal")
    ax.set_yticks(range(len(rows)), [name for name, *_ in rows])
    for tick in ax.get_yticklabels():
        tick.set_fontweight("bold" if tick.get_text() == "PlanFormer" else "normal")
    ax.set_xlim(50, 95)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel(f"CubiCasa5K test Room F1 (%), 95 % intervals; published: {published.SOURCE}")
    style.save(fig, out / "study_a_leaderboard")


def per_image_f1(predictions, records):
    """Room F1 (percent) of every test image with the official scorer, in record order."""
    from research.experiments.study_a_rooms import per_image

    pr = per_image(predictions, records)[:, 0]  # [I, 2] room precision, recall
    return 100 * 2 * pr[:, 0] * pr[:, 1] / np.maximum(pr.sum(axis=1), 1e-9)


def vertices(polygon, scale=1):
    """Polygon or line vertices as integer pixels of an image upsampled by scale."""
    return np.round(np.asarray(polygon) * scale).astype(np.int32)


def draw(image, rooms, openings=(), fills=None, lines=None, scale=1):
    """Image with room polygons (filled, outlined black) and thick openings, grey by default."""
    if scale > 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    canvas = (0.55 * image + 0.45 * 255).astype(np.uint8)  # Faded plan under the polygons
    fill = canvas.copy()
    for i, polygon in enumerate(rooms):
        cv2.fillPoly(fill, [vertices(polygon, scale)], fills[i] if fills else (212, 212, 216))
    canvas = cv2.addWeighted(fill, 0.6, canvas, 0.4, 0)
    for polygon in rooms:
        cv2.polylines(canvas, [vertices(polygon, scale)], True, (10, 10, 12), scale, cv2.LINE_AA)
    for i, line in enumerate(openings):
        cv2.polylines(canvas, [vertices(line, scale)], False,
                      lines[i] if lines else (113, 113, 122), 2 * scale, cv2.LINE_AA)
    return canvas


def plan_box(image, margin=6):
    """Frame px (top, bottom, left, right) around the non-white plan, so the padding is cut."""
    ys, xs = np.nonzero(image.min(axis=2) < 250)
    return (max(ys.min() - margin, 0), min(ys.max() + 1 + margin, FRAME),
            max(xs.min() - margin, 0), min(xs.max() + 1 + margin, FRAME))


def plot_card(images, records, predictions, picks, path):
    """Model-card header: test plans, their ground truth and predictions, rooms by type."""
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    from trajanos.models.planformer.config import ROOM_CATEGORIES, ROOM_OPENINGS

    # Columns as wide as their cropped plans, so every row has one height
    by_id = {int(p["image_id"]): p for p in predictions}
    boxes = [plan_box(np.asarray(images[i])) for i in picks]
    widths = [(right - left) / (bottom - top) for top, bottom, left, right in boxes]
    fig, axes = plt.subplots(3, len(picks), figsize=(3.2 * sum(widths) + 0.6, 10.6),
                             gridspec_kw={"width_ratios": widths})
    for col, (i, box) in enumerate(zip(picks, boxes, strict=True)):
        image, record = np.asarray(images[i]), records[i]
        panels = [cv2.resize(image, None, fx=CARD_SCALE, fy=CARD_SCALE,
                             interpolation=cv2.INTER_CUBIC)]
        for p in (record, by_id[int(record["image_id"])]):  # Ground truth, prediction
            panels.append(draw(image, [r["polygon"] for r in p["rooms"]],
                               [o["polygon"] for o in p["openings"]],
                               [ROOM_COLOURS[r["category"]] for r in p["rooms"]],
                               [OPENING_COLOURS[o["category"]] for o in p["openings"]],
                               CARD_SCALE))
        top, bottom, left, right = (CARD_SCALE * v for v in box)
        for ax, panel in zip(axes[:, col], panels, strict=True):
            ax.imshow(panel[top:bottom, left:right])
            ax.axis("off")
    for ax, title in zip(axes[:, 0], ("Plan", "Ground truth", "PlanFormer"), strict=True):
        ax.text(-0.04, 0.5, title, transform=ax.transAxes, rotation=90, ha="right",
                va="center", fontsize=13, color=style.TEXT)

    # Legend: room types, then windows and doors
    handles = [Patch(facecolor=np.array(c) / 255, edgecolor=style.DARK, label=name)
               for c, name in zip(ROOM_COLOURS, ROOM_CATEGORIES, strict=True)]
    handles += [Line2D([0], [0], color=np.array(OPENING_COLOURS[k]) / 255, linewidth=3,
                       label=name) for k, name in zip(ROOM_OPENINGS, ("Window", "Door"),
                                                      strict=True)]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=12)
    fig.tight_layout(rect=(0.02, 0.07, 1, 1))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, metadata={"Software": None})
    plt.close(fig)


def plot_examples(images, records, planformer, raster2seq, out):
    """Test images where PlanFormer gains most, least and typically against Raster2Seq."""
    ours = per_image_f1(planformer, records)
    theirs = per_image_f1(raster2seq, records)
    order = np.argsort(ours - theirs)  # Ascending gain
    picks = [order[-1], order[len(order) // 2], order[len(order) // 4], order[0]][:EXAMPLES]
    by_id = [{int(p["image_id"]): p for p in preds} for preds in (planformer, raster2seq)]
    fig, axes = plt.subplots(len(picks), 4, figsize=(10, 2.6 * len(picks)))
    titles = ("Plan", "Ground truth", "Raster2Seq", "PlanFormer")
    for row, i in enumerate(picks):
        record = records[i]
        image = np.asarray(images[i])
        panels = [image]
        for p in (record, *reversed(by_id)):  # Ground truth, Raster2Seq, PlanFormer
            p = p if p is record else p[int(record["image_id"])]
            panels.append(draw(image, [r["polygon"] for r in p["rooms"]],
                               [o["polygon"] for o in p["openings"]]))
        scores = ("", "", f"F1 {theirs[i]:.1f}", f"F1 {ours[i]:.1f}")
        for col, (ax, panel) in enumerate(zip(axes[row], panels, strict=True)):
            ax.imshow(panel, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(titles[col], loc="center")
            if scores[col]:
                ax.text(4, FRAME - 6, scores[col], fontsize=10, color=style.TEXT,
                        fontweight="bold" if col == 3 else "normal",
                        bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5})
    fig.tight_layout()
    style.save(fig, out / "study_a_examples")


def plot_degraded(images, out):
    """Val images clean and at each ROOM_DEGRADE level (the degraded val copies)."""
    from trajanos.models.planformer import rooms
    from trajanos.models.planformer.config import ROOM_DEGRADE

    fig, axes = plt.subplots(len(images), 1 + len(ROOM_DEGRADE),
                             figsize=(2.5 * (1 + len(ROOM_DEGRADE)), 2.6 * len(images)))
    for row, image in enumerate(images):
        panels = [("Clean", image)] + [(name.title(), rooms.degraded(image[None], effects)[0])
                                       for name, effects in ROOM_DEGRADE.items()]
        for ax, (title, panel) in zip(axes[row], panels, strict=True):
            ax.imshow(panel, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for spine in ax.spines.values():
                spine.set_visible(False)
            if row == 0:
                ax.set_title(title, loc="center")
    fig.tight_layout()
    style.save(fig, out / "val_degraded_examples")


def plot_speed(speed, raw, predictions, out):
    """Raster2Seq's batch-1 ms per test image against its output length; PlanFormer's mean."""
    from matplotlib.ticker import NullFormatter, StrMethodFormatter

    from research.benchmarks.speed import length_fit, r2s_lengths

    lengths, ms = r2s_lengths(raw, predictions)
    fit = length_fit(raw, predictions)
    runs = list(speed["planformer"]["runs"].values())
    mean_ms, p95_ms = (np.mean([run["batch1_views"][key] for run in runs])
                       for key in ("mean_ms", "p95_ms"))
    fig, ax = plt.subplots(figsize=(6.4, 5.2))  # One paper column
    ax.scatter(lengths, ms, s=14, color=style.GREY, linewidths=0, label="Raster2Seq, per image")
    x = np.linspace(0, lengths.max(), 200)  # Dense: a straight line bends on the log axis
    ax.plot(x, fit["intercept_ms"] + fit["ms_per_item"] * x, color=style.DARK, linestyle="--",
            label=f"Raster2Seq, linear fit: {fit['ms_per_item']:.1f} ms each, r = {fit['r']:.2f}")
    ax.axhline(mean_ms, color=style.HIGHLIGHT, linewidth=3.2,
               label=f"PlanFormer, 8 views: mean {mean_ms:.0f} ms, p95 {p95_ms:.0f} ms")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set(xlabel="corners and polygons predicted by Raster2Seq",
           ylabel="ms per image at batch 1", xlim=(0, lengths.max() * 1.03))
    style.legend_below(ax, ncol=1)
    ax.set_title(f"{speed['images']} test images, end to end", loc="left")
    style.save(fig, out / "study_a_speed")


def main():
    """Learning curves of run folders; Study A figures when --compare or --speed is given."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="*", type=Path, help="Room run folders with metrics.jsonl")
    parser.add_argument("--compare", type=Path, help="study_a_rooms.py output (rooms_compare)")
    parser.add_argument("--out", type=Path, default=Path("data/figures/rooms"))
    parser.add_argument("--degraded", action="store_true", help="val images at each degradation")
    parser.add_argument("--speed", type=Path, help="speed.py output (speed.json)")
    args = parser.parse_args()
    style.apply()
    if args.degraded:
        from trajanos.models.planformer.config import ROOM_DATASET_DIR

        images = np.load(ROOM_DATASET_DIR / "val" / "images_256.npy", mmap_mode="r")
        plot_degraded([np.asarray(images[i]) for i in DEGRADED_EXAMPLES], args.out)
    runs = [load_run(folder) for folder in args.runs]
    for run in runs:
        plot_run(run, args.out)
    if len(runs) > 1:
        for metric in PROXY:
            plot_seeds(runs, metric, args.out)
    if args.compare:
        result = json.loads(args.compare.read_text())
        plot_compare(result, args.out)
        plot_differences(result, args.out)
        plot_leaderboard(result, args.out)
        if all((Path(run) / "predictions_test.json").is_file() for run in result["run_dirs"]):
            examples(result, args.out)
    if args.speed:
        from research.benchmarks.speed import R2S_PREDICTIONS, raw_file

        plot_speed(json.loads(args.speed.read_text()), json.loads(raw_file(args.speed).read_text()),
                   json.loads(R2S_PREDICTIONS.read_text()), args.out)
    print(f"figures -> {args.out}")


def examples(result, out):
    """Example figure of the first tested seed against the reproduced Raster2Seq."""
    from research.baselines.raster2seq import to_eval_format
    from trajanos.models.planformer.config import ROOM_DATASET_DIR

    records = json.loads((ROOM_DATASET_DIR / "test" / "annotations.json").read_text())["images"]
    images = np.load(ROOM_DATASET_DIR / "test" / "images_256.npy", mmap_mode="r")
    planformer = orjson.loads((Path(result["run_dirs"][0]) / "predictions_test.json").read_bytes())
    r2s_dir = Path(result["raster2seq_eval"])
    raster2seq = [to_eval_format(json.loads(f.read_text()), int(f.stem))
                  for f in sorted((r2s_dir / "jsons").glob("*.json"))]
    plot_examples(images, records, planformer, raster2seq, out)


if __name__ == "__main__":
    main()
