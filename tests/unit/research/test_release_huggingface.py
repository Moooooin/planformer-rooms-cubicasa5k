"""Unit tests of the Hugging Face export of the room stage (research/release/huggingface)."""

import json
import re
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from safetensors.torch import load_file
from torch import nn

from research.experiments.planformer_rooms import CI, NAMES, OFFICIAL, PARTS
from research.release.huggingface import export
from tests.unit.models.test_planformer_rooms import SMOKE, fake_dataset, small_model
from trajanos.core.errors import InvalidInput
from trajanos.core.hashing import hash_bytes
from trajanos.models.planformer import config, engine, rooms

SEEDS = (42, 43, 44)
EXPERIMENT = "rooms_smoke"
REPO = "owner/planformer-rooms"  # Hub repository given at export (--repo)
# A number of the card: not inside a word or a longer number ("DINOv3", "F1", "sha256" are not)
NUMBER = re.compile(r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?!\w)(?!\.\d)")
OPEN = re.compile(r"\{[a-z_][\w\[\]'\".]*\}|\bNone\b|\bnan\b|TODO|TBD|XXX")  # Unfilled text
ENCODERS = {  # Pretrained ROOM_BACKBONE -> (settings config.json adds to SETTINGS, Hub setting)
    "convnext_tiny": ((), None),
    "convnext_small": ((), None),
    "dinov3_vits16": ((*export.DINOV3_SETTINGS, *export.DINOV3_SHARED), "DINOV3_HUB"),
    "dinov3_vitb16": ((*export.DINOV3_SETTINGS, *export.DINOV3_SHARED), "DINOV3_HUB"),
    "dinov3_convnext_tiny": (("DINOV3_CONVNEXT_HUB",), "DINOV3_CONVNEXT_HUB"),
}


def crafted(model):
    """A random RoomNet whose maps decode to rooms and openings on the fake plans (no training)."""
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, nn.GroupNorm):
                module.weight.fill_(1.0)  # ResBlocks start as identity: open every branch
        model.head[-1].weight.mul_(20)
        model.head[-1].bias[rooms.CLASSES + 1 : rooms.CLASSES + 3] = 0  # Openings near p = 0.5
    return model


def paired_metrics(rng):
    """Per official metric: a comparison row in the layout of study_a_rooms.paired."""
    rows = {}
    for k in OFFICIAL:
        pf, r2s, sd = rng.uniform(60, 95), rng.uniform(60, 95), rng.uniform(0.1, 1)
        low, high = sorted(rng.uniform(60, 95, 2))
        rows[k] = {"planformer": pf, "seed_range": [low, high], "seed_sd": sd,
                   "planformer_ci95": [pf - rng.uniform(0.5, 2), pf + rng.uniform(0.5, 2)],
                   "raster2seq": r2s,
                   "raster2seq_ci95": [r2s - rng.uniform(0.5, 2), r2s + rng.uniform(0.5, 2)],
                   "difference": pf - r2s,
                   "difference_ci95": [pf - r2s - rng.uniform(1, 3), pf - r2s + rng.uniform(1, 3)]}
    return rows


def write_run(root, models, seed, rng, model=None):
    """A finished, tested run folder (settings, result, decode, test, metrics) with odd numbers."""
    name = f"{EXPERIMENT}-s{seed}"
    run_dir = root / name
    run_dir.mkdir(parents=True)
    version = f"{name}-20261220T1011{seed}"
    weights = models / "planformer_rooms" / "versions" / f"{version}.pt"
    sha256 = "sha256:" + "ab" * 32
    if model is not None:
        weights.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), weights)
        sha256 = hash_bytes(weights)
    decode = config.ROOM_DECODE | {"eps": 2.0, "watershed": 3.0}  # As tuned on val
    official = {f"{n}_{part}": rng.uniform(40, 95) for n in NAMES for part in PARTS}
    metrics = official | {f"window_door_released_{part}": rng.uniform(20, 60) for part in PARTS}
    params = sum(p.numel() for p in rooms.RoomNet("none", pretrained=False).parameters())
    files = {
        "settings.json": {"experiment": EXPERIMENT, "seed": seed, "overrides": {},
                          "stages": ["rooms"], "settings": engine.config_snapshot(),
                          "started_at": "2026-12-18T08:00:00.000+00:00"},
        "result.json": {"version": version, "weights": weights.relative_to(models).as_posix(),
                        "sha256": sha256, "licence": "research_only", "val": official,
                        "decode": decode, "tta": True, "val_hash": "sha256:val",
                        "finished_at": "2026-12-19T09:00:00.000+00:00"},
        "decode.json": {"settings": decode, "objective": rng.uniform(40, 80),
                        "metrics": list(OFFICIAL), "split": "val", "tta": True,
                        "minutes": rng.uniform(5, 40), "history": []},
        "test.json": {
            "version": version, "experiment": EXPERIMENT, "seed": seed, "images": 7,
            "test_hash": "sha256:test", "metrics": metrics,
            "ci95": {k: [metrics[k] - rng.uniform(1, 3), metrics[k] + rng.uniform(1, 3)]
                     for k in OFFICIAL},
            "bootstrap": 2000, "tta": True, "decode": decode,
            "variants": {v: {k: rng.uniform(40, 95) for k in OFFICIAL}
                         for v in ("no_tta", "default_decode")},
            "efficiency": {"parameters": params, "gflops_per_view": rng.uniform(1, 9),
                           "device": "cpu", "gpu": "cpu", "batch": 16,
                           "predict_s_per_image_tta": rng.uniform(0.1, 0.9),
                           "predict_s_per_image_no_tta": rng.uniform(0.01, 0.09),
                           "decode_s_per_image": rng.uniform(0.01, 0.09), "decode_workers": 3},
            "finalist": "study_a_finalist.json", "tested_at": "2026-12-20T10:11:12.345+00:00"},
    }
    for file, record in files.items():
        (run_dir / file).write_text(json.dumps(record))
    epochs = [{"epoch": e + 1, "minutes": rng.uniform(20, 70)} for e in range(4)]
    (run_dir / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in epochs))
    return run_dir, version, sha256, decode


@pytest.fixture
def release(tmp_path, monkeypatch):
    """Three tested rooms_smoke seeds (the first with registered weights) and the study files."""
    # Smoke sizes in rooms and in config, so the run's settings are the current ones; CPU
    small_model(monkeypatch)
    for name, value in SMOKE.items():
        monkeypatch.setattr(config, name, value)
    data = tmp_path / "cubicasa5k_r2s"
    fake_dataset(data, {"val": 3, "test": 7})
    models, study = tmp_path / "models", tmp_path / "study_a"
    study.mkdir()
    paths = {"ROOM_DATASET_DIR": data, "MODEL_DIR": models,
             "COMPARE": study / "rooms_compare.json", "OVERLAP": study / "cubicasa_overlap.json"}
    for name, value in paths.items():
        monkeypatch.setattr(export, name, value)

    # Runs: weights as registered (EMA state dict of a channels_last model), seeds without
    torch.manual_seed(0)
    model = crafted(rooms.RoomNet("none", pretrained=False)).to(memory_format=torch.channels_last)
    rng = np.random.default_rng(7)
    runs = [write_run(tmp_path / "runs", models, seed, rng, model if seed == SEEDS[0] else None)
            for seed in SEEDS]
    test = json.loads((data / "test" / "annotations.json").read_text())["images"]
    predictions = [{key: r[key] for key in ("image_id", "rooms", "openings")} for r in test]
    (runs[0][0] / "predictions_test.json").write_text(json.dumps(predictions))  # Test pass
    names = [run_dir.name for run_dir, *_ in runs]

    # Study files: the frozen comparison of the three seeds (their test.json values) and overlap
    seeds = {}
    for i, (run_dir, *_) in enumerate(runs):
        rows = paired_metrics(rng)
        for k, value in json.loads((run_dir / "test.json").read_text())["metrics"].items():
            if k in rows:
                rows[k]["planformer"] = value
        seeds[run_dir.name] = {"metrics": rows, "non_inferior": i != 1, "superior": False}
    compare = {
        "experiment": EXPERIMENT, "runs": names, "run_dirs": [str(d) for d, *_ in runs],
        "metrics": paired_metrics(rng), "primary": "room_f1", "margin": 1.0,
        "non_inferior": True, "superior": False, "published": 88.7, "above_published": False,
        "seeds": seeds,
        "unseen": {"metrics": paired_metrics(rng), "images": 5, "non_inferior": False,
                   "superior": False},
        "checks": {"overlap_filter": paired_metrics(rng)["room_f1"],
                   "room_iou_0.75": paired_metrics(rng)["room_f1"]},
        "variants_room_f1": {"no_tta": rng.uniform(40, 95), "default_decode": rng.uniform(40, 95)},
        "variants": {"no_tta": paired_metrics(rng)["room_f1"],
                     "default_decode": paired_metrics(rng)["room_f1"]},
        "efficiency": [], "images": 7, "clusters": 6, "buildings": 7, "replicates": 10000,
        "wd_centre_lines": True, "raster2seq_eval": str(tmp_path / "r2s"),
        "ensemble": {"metrics": paired_metrics(rng), "non_inferior": True, "superior": False,
                     "efficiency": {"parameters": 3}, "decode": {},
                     "folder": str(tmp_path / "ensemble")},  # A local path: never exported
    }
    overlap = {"leak_f1": 90.0, "candidates": 10, "mask_px": 64, "images": 7,
               "seen": [1003, 1005], "unseen": 5, "test_pairs": [[1001, 1002]], "rows": []}
    paths["COMPARE"].write_text(json.dumps(compare))
    paths["OVERLAP"].write_text(json.dumps(overlap))
    run_dir, version, sha256, decode = runs[0]
    return SimpleNamespace(run=run_dir, seeds=[d for d, *_ in runs], version=version,
                           sha256=sha256, decode=decode, state=model.state_dict(), data=data,
                           models=models, out=tmp_path / "release", root=tmp_path)


def test_export_refuses_weights_that_differ_from_result_json(release):
    """TU-REL-01 (M2): Weights whose sha256 differs from result.json: refused, nothing written."""
    weights = next((release.models / "planformer_rooms" / "versions").glob("*.pt"))
    weights.write_bytes(weights.read_bytes() + b"\0")
    with pytest.raises(InvalidInput, match="sha256"):
        export.export(release.run, repo=REPO, out_dir=release.out)
    assert not release.out.exists()


def test_config_json_rebuilds_the_model_and_loads_the_weights_strictly(release):
    """TU-REL-02 (M2): config.json rebuilds the "none" RoomNet; strict load of the weights."""
    folder = export.export(release.run, repo=REPO, out_dir=release.out)
    assert sorted(f.name for f in folder.iterdir()) == sorted([
        "CITATION.cff", "LICENSE", "README.md", "config.json", "eval", "images",
        "model.safetensors", "planformer_rooms.py", "requirements.txt"])
    cfg = json.loads((folder / "config.json").read_text())
    weights = load_file(folder / "model.safetensors")
    module = export.standalone(folder / "planformer_rooms.py")
    module.RoomNet(cfg).load_state_dict(weights, strict=True)
    assert weights.keys() == release.state.keys()
    assert all(torch.equal(weights[k], release.state[k]) for k in weights)
    assert set(cfg["settings"]) == set(export.SETTINGS) and cfg["dinov3_hub"] is None
    assert cfg["decode"] == release.decode and cfg["tta"] is True
    assert cfg["sha256"] == hash_bytes(folder / "model.safetensors")
    assert cfg["registered_sha256"] == release.sha256


def test_standalone_release_decodes_exactly_as_trajanos(release, tmp_path, monkeypatch):
    """TU-REL-03 (M2): Standalone = trajanos decode; a drift or a trajanos import is refused."""
    folder = export.export(release.run, repo=REPO, out_dir=release.out)
    images = np.load(release.data / "val" / "images_256.npy")
    module = export.standalone(folder / "planformer_rooms.py")
    found = module.predict_polygons(module.load(folder, "cpu"), images)
    model = rooms.RoomNet("none", pretrained=False)
    model.load_state_dict(release.state)
    expected = rooms.decode_all(rooms.predict(model, images, True), release.decode)
    assert export.polygons(found) == export.polygons(expected)
    assert all(p["rooms"] and p["openings"] for p in found)  # Not a comparison of empty output
    assert all(room["label"] == config.ROOM_CATEGORIES[room["category"]]
               for p in found for room in p["rooms"])

    # A standalone whose TTA mean drifts, or one that needs trajanos, is refused
    source = export.STANDALONE.read_text()
    old = "p = total / len(views)"
    assert old in source
    for case, text, match in (("drift", source.replace(old, "p = total / (len(views) + 1)"),
                               "differs from trajanos"),
                              ("imports", "import trajanos\n" + source, "imports")):
        path = tmp_path / case / "planformer_rooms.py"
        path.parent.mkdir()
        path.write_text(text)
        monkeypatch.setattr(export, "STANDALONE", path)
        with pytest.raises(InvalidInput, match=match):
            export.export(release.run, repo=REPO, out_dir=tmp_path / f"out-{case}")
        assert not (tmp_path / f"out-{case}" / release.version).exists()
    assert (tmp_path / "out-drift" / f"{release.version}.partial").is_dir()  # Kept for review


def test_export_refuses_without_the_frozen_comparison(release):
    """TU-REL-04 (M2): No rooms_compare.json or overlap facts, other runs, stale values: refused."""
    for path in (export.COMPARE, export.OVERLAP):
        text = path.read_text()
        path.unlink()
        with pytest.raises(InvalidInput, match=f"{path.name} is missing"):
            export.export(release.run, repo=REPO, out_dir=release.out)
        path.write_text(text)

    compare = json.loads(export.COMPARE.read_text())
    with pytest.raises(InvalidInput, match="exactly the compared runs"):
        export.export(release.run, release.seeds[:2], repo=REPO, out_dir=release.out)
    stale = json.loads(export.COMPARE.read_text())
    stale["seeds"][compare["runs"][0]]["metrics"]["room_f1"]["planformer"] += 0.01
    export.COMPARE.write_text(json.dumps(stale))
    with pytest.raises(InvalidInput, match="differs from rooms_smoke-s42/test.json"):
        export.export(release.run, repo=REPO, out_dir=release.out)
    export.COMPARE.write_text(json.dumps(compare | {"runs": compare["runs"][1:]}))
    with pytest.raises(InvalidInput, match="not a run of the comparison"):
        export.export(release.run, repo=REPO, out_dir=release.out)
    assert not release.out.exists()


def numbers(value, found):
    """Add every number of a JSON value: leaves, list lengths and numbers written in strings."""
    if isinstance(value, bool):
        return
    if isinstance(value, int | float):
        found.add(float(value))
    elif isinstance(value, str):
        found.update(float(t) for t in NUMBER.findall(value))
    elif isinstance(value, list):
        found.add(float(len(value)))
        for item in value:
            numbers(item, found)
    elif isinstance(value, dict):
        for key, item in value.items():
            numbers(key, found)
            numbers(item, found)


def traced(token, allowed):
    """True if the card's number token is some allowed value at the token's precision."""
    text = token.lstrip("+")
    digits = len(text.split(".")[1]) if "." in text else 0
    return any(f"{v:.{digits}f}" == text for v in allowed)


def test_every_number_of_the_card_comes_from_the_inputs(release):
    """TU-REL-05 (M2): Every card number traces to the run and study files; no placeholders."""
    folder = export.export(release.run, release.seeds, repo=REPO, out_dir=release.out)
    card = (folder / "README.md").read_text()

    # Front matter: licence and the test metrics of the released weights
    _, front, body = card.split("---\n", 2)
    meta = yaml.safe_load(front)
    test = json.loads((release.run / "test.json").read_text())
    assert meta["license"] == "cc-by-nc-sa-4.0" and meta["datasets"] == [export.DATASET_ID]
    values = {m["name"]: m["value"] for m in meta["model-index"][0]["results"][0]["metrics"]}
    assert values == {export.METRIC_NAMES[k]: round(test["metrics"][k], 2) for k in OFFICIAL}

    # Allowed: the input files' numbers, hours and parameters derived from them, the interval
    # level and the identifiers of the fixed reference text (licence versions, years, arXiv)
    allowed = set()
    inputs = [export.COMPARE, export.OVERLAP]
    inputs += [d / name for d in release.seeds for name in export.RUN_FILES]
    for path in inputs:
        numbers(json.loads(path.read_text()), allowed)
    hours = []
    for run_dir in release.seeds:
        minutes = [json.loads(line)["minutes"]
                   for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
        numbers(minutes, allowed)
        hours.append(sum(minutes) / 60)
        decode = json.loads((run_dir / "decode.json").read_text())
        allowed.add(decode["minutes"] / 60)
    allowed |= {*hours, sum(hours), test["efficiency"]["parameters"] / 1e6, CI[1] - CI[0]}
    fixed = [export.LICENCE_ID, export.LICENCE_NAME, export.LICENCE_SHORT, export.LICENCE_URL,
             export.NOTICES, export.REFERENCES, export.BACKBONES]
    numbers(fixed, allowed)
    unknown = [t for t in NUMBER.findall(card) if not traced(t, allowed)]
    assert not unknown, unknown
    assert not OPEN.search(body), OPEN.search(body)

    # The facts the card must state: overlap, these weights' result, the per-seed spread, hours
    room, low_high = test["metrics"]["room_f1"], test["ci95"]["room_f1"]
    assert "**2 of 7** test layouts" in body
    assert f"Room F1 {room:.1f} [{low_high[0]:.1f}, {low_high[1]:.1f}]**" in body
    assert "Per-seed spread" in body and "Standard deviation" in body
    assert f"**{hours[0]:.1f} GPU hours**" in body and f"{sum(hours):.1f} GPU hours" in body


@pytest.mark.parametrize("name", ENCODERS)
def test_every_pretrained_encoder_exports_exactly_with_its_licence(release, name, monkeypatch):
    """TU-REL-06 (M2): Each pretrained encoder exports: trajanos' names, logits; its licence."""
    # A run of this encoder: random weights registered as its result, the current settings
    extra, hub_setting = ENCODERS[name]
    run = export.read_run(release.run)
    run["settings"]["settings"]["ROOM_BACKBONE"] = name
    torch.manual_seed(0)
    reference = crafted(rooms.RoomNet(name, pretrained=False)).eval()
    weights = release.models / run["result"]["weights"]
    torch.save(reference.state_dict(), weights)
    run["result"]["sha256"] = hash_bytes(weights)
    for file in ("result", "decode", "test"):  # CPU time: one view (TTA as in TU-REL-03)
        run[file]["tta"] = False
    for file in ("settings", "result", "decode", "test"):
        (release.run / f"{file}.json").write_text(json.dumps(run[file]))
    monkeypatch.setattr(config, "ROOM_BACKBONE", name)
    monkeypatch.setattr(export, "EQUIVALENCE_IMAGES", 1)

    # DINOv3 weights: a run of another Hub revision is refused
    if hub_setting:
        repo, revision = getattr(config, hub_setting)[name]
        stale = json.loads(json.dumps(run["settings"]))
        stale["settings"][hub_setting][name] = [repo, "0" * 40]
        (release.run / "settings.json").write_text(json.dumps(stale))
        with pytest.raises(InvalidInput, match=hub_setting):
            export.export(release.run, repo=REPO, out_dir=release.out)
        assert not release.out.exists()
        (release.run / "settings.json").write_text(json.dumps(run["settings"]))

    # Export (identical maps and polygons), then the standalone RoomNet's names and logits
    folder = export.export(release.run, repo=REPO, out_dir=release.out)
    cfg = json.loads((folder / "config.json").read_text())
    module = export.standalone(folder / "planformer_rooms.py")
    model = module.RoomNet(cfg)
    model.load_state_dict(load_file(folder / "model.safetensors"), strict=True)
    x = torch.rand(1, 3, 256, 256)
    with torch.no_grad():
        assert torch.equal(model.eval()(x), reference(x))
    net = [k.split(".")[2:4] for k in reference.state_dict() if k.startswith("encoder.net.")]
    if name in module.CONVNEXT:  # torchvision features: stem, then stage and downsampling
        assert {stage for stage, _ in net} == {str(i) for i in range(8)}
    if name in module.DINOV3_CONVNEXT:  # DINOv3ConvNextModel.model.stages
        assert {stage for stage, _ in net} == {"0", "1", "2", "3"}
        assert {part for _, part in net} == {"downsample_layers", "layers"}

    # config.json: the encoder's own settings and, for DINOv3 weights, the pinned revision
    assert cfg["backbone"] == name and set(cfg["settings"]) == {*export.SETTINGS, *extra}
    if hub_setting:
        assert cfg["dinov3_hub"] == {"repo": repo, "revision": revision}
        assert cfg["settings"][hub_setting] == [repo, revision]
    else:
        assert cfg["dinov3_hub"] is None

    # Card, LICENSE and requirements: the encoder and the licence of its initial weights
    _, front, body = (folder / "README.md").read_text().split("---\n", 2)
    meta = yaml.safe_load(front)
    licence = (folder / "LICENSE").read_text()
    requirements = (folder / "requirements.txt").read_text()
    label, tag = export.BACKBONES[name]
    assert meta["license"] == export.LICENCE_ID and tag in meta["tags"]
    assert f"built on {label} with" in body and not OPEN.search(body)
    assert export.notice(cfg) in body and export.notice(cfg) in licence
    if hub_setting:
        code = "ConvNeXt" if name in module.DINOV3_CONVNEXT else "ViT"
        assert meta["base_model"] == repo and "transformers>=" in requirements
        assert f"{export.LICENCE_SHORT} and, for its encoder, the [DINOv3 License]" in body
        assert all(text in licence for text in (repo, revision, export.DINOV3_LICENCE_URL,
                                                f"The {code} code comes from transformers"))
    else:
        initial = rooms.CONVNEXT[name][1]  # trajanos' ImageNet-1k weights
        assert "base_model" not in meta and "transformers" not in requirements
        assert f"{type(initial).__name__}.{initial.name}" in licence
        assert "BSD 3-Clause" in licence


def test_card_opens_with_the_grid_of_random_test_predictions(release):
    """TU-REL-07 (M2): The card opens with the grid of test predictions; none, no export."""
    folder = export.export(release.run, release.seeds, repo=REPO, out_dir=release.out)
    body = (folder / "README.md").read_text().split("---\n", 2)[2]
    assert body.lstrip().startswith(f"![PlanFormer rooms grid]({export.GRID})")
    assert (folder / export.GRID).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    citation = yaml.safe_load((folder / "CITATION.cff").read_text())
    assert citation["authors"] == [{"family-names": "Leupold", "given-names": "Mark-Daniel"}]
    assert citation["repository-code"] == export.CODE_URL

    (release.run / "predictions_test.json").unlink()
    with pytest.raises(InvalidInput, match="test predictions"):
        export.export(release.run, repo=REPO, out_dir=release.root / "again")
