"""Study A finalist: the frozen val-only selection rule over the candidate room configurations."""

import argparse
import json
from pathlib import Path

import numpy as np

from research.experiments.planformer_rooms import FINALIST, OFFICIAL
from trajanos.core.errors import InvalidInput
from trajanos.core.telemetry import utc_now
from trajanos.models.planformer.config import RUN_SEEDS

# Candidates: the headline configuration and its encoder variants (one change each); the last two
# were added by the amendment of 17 Dec 2026, before any test score. Ablations and the 512 input
# variant are reported on val only and never selected
CANDIDATES = ("rooms_convnext", "rooms_dinov3_s", "rooms_dinov3_b", "rooms_dinov3_convnext_t",
              "rooms_convnext_s")
PRIMARY = "room_f1"
TIE = 0.1  # Val Room F1 points within which the mean of the five official val F1s decides


def candidates(root):
    """Per candidate with every RUN_SEEDS run finished: the val results of its seeds."""
    found = {}
    for name in CANDIDATES:
        results = {f"{name}-s{seed}": root / f"{name}-s{seed}" / "result.json"
                   for seed in RUN_SEEDS}
        if all(path.is_file() for path in results.values()):
            found[name] = {run: json.loads(path.read_text()) for run, path in results.items()}
    return found


def means(found):
    """Mean val Room F1 and mean of the five official val F1s of each found candidate."""
    return {name: {"room_f1": float(np.mean([r["val"][PRIMARY] for r in runs.values()])),
                   "official_mean": float(np.mean([[r["val"][k] for k in OFFICIAL]
                                                   for r in runs.values()]))}
            for name, runs in found.items()}


def select(found):
    """The finalist by the frozen rule, and the val means every candidate was judged on."""
    # Every candidate with all its seeds: a missing one would silently drop out of the choice
    missing = [name for name in CANDIDATES if name not in found]
    if missing:
        raise InvalidInput(f"candidates {missing} lack finished seeds of {RUN_SEEDS}; the "
                           f"finalist is chosen once all of {CANDIDATES} are finished")
    table = means(found)
    top = max(row["room_f1"] for row in table.values())
    close = [name for name, row in table.items() if row["room_f1"] >= top - TIE]
    return max(close, key=lambda name: table[name]["official_mean"]), table


def main():
    """Apply the rule to the finished runs under ROOT and write FINALIST (commit it, then test)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Folder of the room run folders <exp>-s<seed>")
    args = parser.parse_args()
    if FINALIST.is_file():
        raise InvalidInput(f"{FINALIST} exists: the finalist is chosen once")
    found = candidates(args.root)
    name, table = select(found)
    FINALIST.write_text(json.dumps({
        "experiment": name, "seeds": list(RUN_SEEDS),
        "runs": {run: result["sha256"] for run, result in found[name].items()},
        "rule": f"highest mean val {PRIMARY}; within {TIE} the higher mean of {list(OFFICIAL)}",
        "val": table, "candidates": list(CANDIDATES), "decided_at": utc_now(),
    }, indent=1) + "\n")
    for row_name, row in sorted(table.items(), key=lambda item: -item[1]["room_f1"]):
        print(f"  {row_name:16} val room F1 {row['room_f1']:5.2f}   mean of five "
              f"{row['official_mean']:5.2f}" + ("   <- finalist" if row_name == name else ""))
    print(f"-> {FINALIST}: commit and push it, then test its seeds {RUN_SEEDS}")


if __name__ == "__main__":
    main()
