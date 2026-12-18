"""Unit tests for the PlanFormer room stage (rooms.py) and research/.../planformer_rooms.py."""

import json
import runpy
import sys

import cv2
import numpy as np
import orjson
import pytest
import torch
from torch import nn

import trajanos.config
import trajanos.models.config
from research.benchmarks import floorplan_eval
from trajanos.core.errors import InvalidInput
from trajanos.core.hashing import hash_bytes
from trajanos.models import registry
from trajanos.models.planformer import config, engine, rooms, train

SMOKE = {k: v for k, v in config.EXPERIMENTS["rooms_smoke"].items() if k != "STAGES"}
COLOURS = {0: (200, 230, 200), 1: (230, 200, 200), 2: (200, 200, 230), 3: (230, 230, 200)}
TOUCHING = [  # Two rooms sharing the edge x = 120, an L-shaped room below, two openings
    {"polygon": [[20, 20], [120, 20], [120, 100], [20, 100]], "category": 2},
    {"polygon": [[120, 20], [200, 20], [200, 100], [120, 100]], "category": 3},
    {"polygon": [[20, 104], [100, 104], [100, 150], [60, 150], [60, 200], [20, 200]],
     "category": 4},
]
OPENINGS = [{"polygon": [[40, 20], [70, 20]], "category": 9},
            {"polygon": [[120, 50], [120, 70]], "category": 10}]


def fake_plan(rng, index):
    """(uint8 image [256, 256, 3], record) of a plan: a row of 2-3 touching rooms, 2 openings."""
    x0, y0 = rng.integers(10, 60, 2)
    x1, y1 = x0 + rng.integers(120, 180), y0 + rng.integers(80, 160)
    cuts = np.sort(rng.choice(np.arange(x0 + 30, x1 - 30, 5), rng.integers(1, 3), replace=False))
    xs = [x0, *cuts.tolist(), x1]
    rooms_ = [{"polygon": [[float(a), float(y0)], [float(b), float(y0)], [float(b), float(y1)],
                           [float(a), float(y1)]], "category": int(rng.integers(4))}
              for a, b in zip(xs[:-1], xs[1:], strict=True)]
    openings = [{"polygon": [[x0 + 8.0, float(y0)], [x0 + 24.0, float(y0)]], "category": 9},
                {"polygon": [[float(xs[1]), y0 + 10.0], [float(xs[1]), y0 + 26.0]],
                 "category": 10}]
    image = np.full((256, 256, 3), 255, np.uint8)
    for room in rooms_:
        cv2.fillPoly(image, [np.int32(room["polygon"])], COLOURS[room["category"]])
    for room in rooms_:
        cv2.polylines(image, [np.int32(room["polygon"])], True, (0, 0, 0), 2)
    for opening, colour in zip(openings, ((0, 0, 255), (255, 0, 0)), strict=True):
        cv2.line(image, *[tuple(map(int, p)) for p in opening["polygon"]], colour, 3)
    record = {"index": index, "image_id": 1000 + index, "file_name": f"{index}.png",
              "rooms": rooms_, "openings": openings}
    return image, record


def fake_dataset(root, sizes):
    """Splits in the cubicasa5k_r2s layout (images_256.npy, annotations.json) under root."""
    rng = np.random.default_rng(0)
    for split, n in sizes.items():
        plans = [fake_plan(rng, i) for i in range(n)]
        folder = root / split
        folder.mkdir(parents=True)
        np.save(folder / "images_256.npy", np.stack([image for image, _ in plans]))
        (folder / "annotations.json").write_text(json.dumps(
            {"split": split, "images": [record for _, record in plans]}))
        if split == "test":  # Official id mapping: one building (house * 10 + floor) per plan
            mapping = {str(10 * (k + 1)): record["image_id"] for k, (_, record) in
                       enumerate(plans)}
            (root / "coco" / "annotations").mkdir(parents=True)
            (root / "coco" / "annotations" / "test_image_id_mapping.json").write_text(
                json.dumps(mapping))


def stand_in(predictions, annotations, wd_centre_lines=True):
    """Proxy scores under the official names, in percent (no Raster2Seq checkout in tests)."""
    by_id = {p["image_id"]: p for p in predictions}
    images = annotations["images"]
    empty = {"rooms": [], "openings": []}
    scores = rooms.proxy_scores([by_id.get(i["image_id"], empty) for i in images],
                                rooms.as_scored(images))
    out = {"official": {}, "per_scene_room_f1": []}
    for name, official in (("room", "room"), ("room_sem", "room_sem"), ("corner", "corner"),
                           ("corner", "angle"), ("wd", "window_door")):
        p, r = scores[f"{name}_precision"], scores[f"{name}_recall"]
        out |= {f"{official}_precision": 100 * p, f"{official}_recall": 100 * r,
                f"{official}_f1": 100 * 2 * p * r / (p + r + 1e-5)}  # As the official F1
    return out


def small_model(monkeypatch):
    """rooms_smoke model sizes in the rooms module (CPU, no backbone)."""
    for name, value in SMOKE.items():
        if hasattr(rooms, name):
            monkeypatch.setattr(rooms, name, value)
    monkeypatch.setattr(rooms, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(engine, "DEVICE", torch.device("cpu"))


def logits_of(target):
    """Near-perfect logits [N, OUT, F, F] of uint8 targets [N, 7, F, F]."""
    t = target.long()
    z = torch.full((len(t), rooms.OUT, *t.shape[-2:]), -20.0)
    one_hot = nn.functional.one_hot(t[:, 0], rooms.CLASSES).permute(0, 3, 1, 2)
    z[:, : rooms.CLASSES] = one_hot * 40 - 20
    z[:, rooms.CLASSES : rooms.CLASSES + 4] = (t[:, 1:5] >= 128).float() * 40 - 20
    z[:, rooms.CLASSES + 4 :] = torch.logit((t[:, 5:7].float() / 255).clamp(1e-4, 1 - 1e-4))
    return z


def test_targets_rasterise_rooms_boundaries_openings_corners():
    """TU-ROOM-01 (M2): Targets: room classes, edge strokes between touching rooms, openings."""
    target = rooms.rasterise(TOUCHING, OPENINGS)
    assert target.shape == (7, 256, 256) and target.dtype == np.uint8
    assert target[0, 60, 60] == 3 and target[0, 60, 160] == 4 and target[0, 180, 40] == 5
    assert target[0, 180, 80] == 0 and target[0, 5, 5] == 0  # Outside the L, outside all rooms
    assert (target[1, 60, 119:122] == 255).all() and target[1, 60, 117] == 0  # 3-px edge stroke
    assert target[2, 20, 55] == 255 and target[3, 60, 120] == 255 and target[2, 60, 120] == 0
    corners = np.argwhere(target[4] == 255)[:, ::-1]  # x, y
    assert {tuple(c) for c in corners} == {tuple(v) for r in TOUCHING for v in r["polygon"]}
    assert (target[5:7][:, target[4] == 255] == 128).all()  # Integer vertices: offset 0.5

    shifted = rooms.rasterise([{"polygon": [[10.3, 10.0], [50.0, 10.0], [50.0, 40.7]],
                                "category": 0}], [])
    assert shifted[4, 10, 10] == 255 and shifted[5, 10, 10] == round(0.8 * 255)
    assert shifted[4, 41, 50] == 255 and shifted[6, 41, 50] == round(0.2 * 255)


def test_dihedral_augmentation_keeps_image_and_polygons_aligned(monkeypatch, tmp_path):
    """TU-ROOM-02 (M2): All 8 dihedral transforms move image pixels and polygons together."""
    target = rooms.rasterise(TOUCHING, OPENINGS)
    image = target[:3].transpose(1, 2, 0)  # Maps as an image: every pixel is a label
    for k in range(8):
        moved = rooms.rasterise(
            [r | {"polygon": rooms.dihedral_points(r["polygon"], k)} for r in TOUCHING],
            [o | {"polygon": rooms.dihedral_points(o["polygon"], k)} for o in OPENINGS])
        assert np.array_equal(rooms.dihedral_image(image, k), moved[:3].transpose(1, 2, 0)), k
        big = rooms.dihedral_image(np.repeat(np.repeat(image, 2, 0), 2, 1), k)  # 512 input
        assert np.array_equal(big[::2, ::2], moved[:3].transpose(1, 2, 0)), k
        x = torch.from_numpy(target[None].astype(np.float32))
        assert np.array_equal(rooms.dihedral(x, k)[0, :3].numpy().transpose(1, 2, 0),
                              rooms.dihedral_image(image, k))

    # load_batch draws one transform per item for image and polygons (jitter off to compare)
    monkeypatch.setattr(rooms, "ROOM_JITTER", 0.0)
    rng = np.random.default_rng(1)
    plans = [fake_plan(rng, i) for i in range(4)]
    np.save(tmp_path / "images.npy", np.stack([p[0] for p in plans]))
    records = [p[1] for p in plans]
    rows = np.array([[e, i] for e in range(3) for i in range(4)])
    images, targets = rooms.load_batch(rows, str(tmp_path / "images.npy"), records, 7, True)
    assert images.shape == (12, 3, 256, 256) and targets.shape == (12, 7, 256, 256)
    dark = images.numpy().max(axis=1) < 60  # Black walls
    edge = targets[:, 1].numpy() == 255
    assert (dark & edge).sum() / dark.sum() > 0.9
    again = rooms.load_batch(rows, str(tmp_path / "images.npy"), records, 7, True)
    assert torch.equal(again[0], images) and torch.equal(again[1], targets)


def test_decode_recovers_polygons_from_perfect_maps():
    """TU-ROOM-03 (M2): Perfect maps decode to the true rooms (touching ones split) and openings."""
    maps = rooms.rasterise(TOUCHING, OPENINGS)
    pred = rooms.decode(maps, config.ROOM_DECODE)
    found = {tuple(sorted(map(tuple, r["polygon"]))): r["category"] for r in pred["rooms"]}
    assert found == {tuple(sorted(map(tuple, r["polygon"]))): r["category"] for r in TOUCHING}
    assert len(pred["openings"]) == 2
    for opening in OPENINGS:
        mine = [o for o in pred["openings"] if o["category"] == opening["category"]][0]
        ends = np.array(mine["polygon"])
        true = np.array(opening["polygon"])
        assert min(np.abs(ends - true).max(), np.abs(ends[::-1] - true).max()) <= 1.0
    assert rooms.proxy_scores([pred], [{"rooms": TOUCHING, "openings": OPENINGS}])["room_f1"] == 1

    # Without the boundary the two touching rooms merge; watershed and noise keep the rooms
    merged = maps.copy()
    merged[1] = 0
    assert len(rooms.decode(merged, config.ROOM_DECODE)["rooms"]) == 2
    rng = np.random.default_rng(0)
    noisy = maps.copy()
    noisy[1:5] = np.clip(noisy[1:5].astype(int) + rng.integers(-60, 60, noisy[1:5].shape), 0, 255)
    pred = rooms.decode(noisy, config.ROOM_DECODE | {"watershed": 5.0})
    assert rooms.proxy_scores([pred], [{"rooms": TOUCHING, "openings": OPENINGS}])["room_f1"] == 1


def test_tta_of_equivariant_model_is_identity_and_offsets_map_back(monkeypatch):
    """TU-ROOM-04 (M2): TTA of a pointwise model equals one pass; offsets map back exactly."""
    monkeypatch.setattr(rooms, "DEVICE", torch.device("cpu"))
    torch.manual_seed(0)
    model = nn.Conv2d(3, rooms.OUT, 1)
    with torch.no_grad():
        model.weight[-2:] = 0  # Offsets 0.5: the fixed point of the flip rule
        model.bias[-2:] = 0
    images = np.random.default_rng(0).integers(0, 256, (3, 256, 256, 3), dtype=np.uint8)
    one, tta = rooms.predict(model, images, tta=False), rooms.predict(model, images, tta=True)
    assert np.abs(one.astype(int) - tta.astype(int)).max() <= 1  # uint8 rounding of the mean

    # A vertex at v: its map under transform k, undone, has v's cell and offset again
    v = np.array([[37.3, 120.8], [200.0, 15.45]])
    truth = rooms.rasterise([{"polygon": [*v, [5.0, 5.0]], "category": 0}], [])
    for k in range(8):
        moved = rooms.rasterise([{"polygon": [*rooms.dihedral_points(v, k), *
                                              rooms.dihedral_points([[5.0, 5.0]], k)],
                                  "category": 0}], [])
        p = torch.from_numpy(moved[None, 4:].astype(np.float32) / 255)  # corner, dx, dy
        p = torch.cat([torch.zeros(1, rooms.OUT - 3, 256, 256), p], dim=1)
        back = (rooms.undo(p, k)[0, -3:].numpy() * 255).round()
        cells = truth[4] == 255
        assert np.array_equal(back[0] == 255, cells), k
        assert np.abs(back[1:][:, cells] - truth[5:7][:, cells]).max() <= 1, k


def test_losses_finite_and_lower_for_perfect_logits(monkeypatch):
    """TU-ROOM-05 (M2): Every loss part is finite; near-perfect logits score far lower."""
    small_model(monkeypatch)
    target = torch.from_numpy(np.stack([rooms.rasterise(TOUCHING, OPENINGS)] * 2))
    model = rooms.RoomNet("none")
    loss, parts = rooms.room_loss(model(torch.rand(2, 3, 256, 256)), target)
    assert loss.isfinite() and all(v.isfinite() for v in parts.values())
    assert set(parts) == {"semantic", "boundary", "opening", "corner", "offset", "total"}
    perfect, perfect_parts = rooms.room_loss(logits_of(target), target)
    assert perfect < 0.01 < loss
    assert all(perfect_parts[k] < parts[k] for k in parts)


def test_one_batch_overfits_on_cpu(monkeypatch):
    """TU-ROOM-06 (M2): No backbone, CPU: one batch is learnt (loss falls, rooms decode)."""
    small_model(monkeypatch)
    rng = np.random.default_rng(3)
    plans = [fake_plan(rng, i) for i in range(1)]
    x = torch.from_numpy(np.stack([p[0] for p in plans])).permute(0, 3, 1, 2).float() / 255
    target = torch.from_numpy(np.stack([rooms.rasterise(p[1]["rooms"], p[1]["openings"])
                                        for p in plans]))
    torch.manual_seed(0)
    model = rooms.RoomNet("none")
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    losses = []
    for _ in range(150):
        loss, _ = rooms.room_loss(model(x), target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.25 * losses[0]
    maps = rooms.predict(model, np.stack([p[0] for p in plans]), tta=False)
    pred = rooms.decode_all(maps, config.ROOM_DECODE)
    assert rooms.proxy_scores(pred, [p[1] for p in plans])["room_f1"] > 0.5


@pytest.fixture
def rooms_run(tmp_path, monkeypatch):
    """Entry-script set-up on a tiny fake dataset (CPU, rooms_smoke): .use(name), .run(*argv)."""
    data = tmp_path / "data"
    fake_dataset(data / "datasets" / "cubicasa5k_r2s", {"train": 6, "val": 3, "test": 3})
    small_model(monkeypatch)
    for name, value in SMOKE.items():
        monkeypatch.setattr(config, name, value)
    for module in (config, rooms):
        monkeypatch.setattr(module, "CHECKPOINT_MINUTES", 0)
    monkeypatch.setitem(config.STAGES["rooms"], "epochs", 2)
    monkeypatch.setattr(config, "ROOM_DATASET_DIR", data / "datasets" / "cubicasa5k_r2s")
    monkeypatch.setattr(trajanos.models.config, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(engine, "DRIVE_DIR", tmp_path / "no-drive")
    monkeypatch.setattr(floorplan_eval, "score", stand_in)

    def use(name):
        """Point checkpoints, run folder and registry at tmp_path / name."""
        root = tmp_path / name
        for module in (config, engine, rooms):
            monkeypatch.setattr(module, "CHECKPOINT_DIR", root / "checkpoints")
        monkeypatch.setattr(engine, "MIRROR_DIR", root / "mirror")
        for module in (config, train):
            monkeypatch.setattr(module, "RUN_DIR", root / "run")
        monkeypatch.setattr(trajanos.config, "MODEL_DIR", root / "models")
        monkeypatch.setattr(registry, "MODEL_DIR", root / "models")
        monkeypatch.setattr(registry, "REGISTRY_PATH", root / "models" / "registry.json")
        return root / "run"

    finalist = tmp_path / "study_a_finalist.json"  # Absent until a test writes it
    monkeypatch.setenv("TRAJANOS_FINALIST", str(finalist))

    def run(*argv):
        """Execute research/experiments/planformer_rooms.py with arguments, in this process."""
        monkeypatch.setattr(sys, "argv", ["planformer_rooms", *argv])
        runpy.run_module("research.experiments.planformer_rooms", run_name="__main__")

    return type("RoomsRun", (), {"use": staticmethod(use), "run": staticmethod(run),
                                 "finalist": finalist})


def test_entry_script_resumes_exactly_tunes_and_tests_once(rooms_run):
    """TU-ROOM-07 (M2): Exact resume; tuning on val; test once, for the finalist's seeds only."""
    whole = rooms_run.use("whole")
    rooms_run.run()
    split = rooms_run.use("split")
    rooms_run.run("--steps", "2")  # Stopped inside epoch 1
    assert not (split / "metrics.jsonl").exists() and not (split / "result.json").exists()
    rooms_run.run("--steps", "2")  # Through the epoch-1 boundary into epoch 2
    assert len((split / "metrics.jsonl").read_bytes().split()) == 1
    rooms_run.run()

    def history(run):
        """Validation records (train means cover only the steps of their session)."""
        lines = [orjson.loads(line) for line in (run / "metrics.jsonl").read_bytes().split()]
        return [{k: r[k] for k in ("epoch", "step", "val", "best", "skipped_total")} for r in lines]

    assert history(split) == history(whole) and len(history(whole)) == 2
    for name in ("last", "best-rooms"):
        a, b = (torch.load(run.parent / "checkpoints" / f"{name}.pt", weights_only=True)
                for run in (whole, split))
        assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
        assert all(torch.equal(a["ema"][k], b["ema"][k]) for k in a["ema"])
    result = orjson.loads((split / "result.json").read_bytes())
    assert result["licence"] == "research_only"
    assert result["decode"] == orjson.loads((whole / "result.json").read_bytes())["decode"]
    decode = orjson.loads((split / "decode.json").read_bytes())
    assert decode["split"] == "val" and decode["settings"] == result["decode"]
    predictions = orjson.loads((split / "predictions_val.json").read_bytes())
    assert [p["image_id"] for p in predictions] == [1000, 1001, 1002]
    assert not (split / "test.json").exists()

    # Test only for a seed of the committed val-selected finalist, with its registered weights
    with pytest.raises(InvalidInput, match="finalist"):
        rooms_run.run("--test")
    run_name = f"{config.EXPERIMENT}-s{config.RUN_SEED}"
    rooms_run.finalist.write_text(json.dumps(
        {"experiment": config.EXPERIMENT, "runs": {run_name: "sha256:other"}}))
    with pytest.raises(InvalidInput, match="selected run"):
        rooms_run.run("--test")
    rooms_run.finalist.write_text(json.dumps(
        {"experiment": config.EXPERIMENT, "runs": {run_name: result["sha256"]}}))
    rooms_run.run("--test")
    test = orjson.loads((split / "test.json").read_bytes())
    assert test["images"] == 3 and len(test["ci95"]) == 5
    assert all(0 <= low <= high <= 100 for low, high in test["ci95"].values())
    assert set(test["variants"]) == {"no_tta", "default_decode"}
    assert test["efficiency"]["parameters"] > 0 and test["efficiency"]["gflops_per_view"] > 0
    timed = [f"predict_s_per_image{s}_{v}" for s in ("", "_b1") for v in ("tta", "no_tta")]
    assert all(test["efficiency"][key] > 0 for key in timed)  # Batch ROOM_BATCH and batch 1
    assert test["efficiency"]["batch"] == config.ROOM_BATCH
    with pytest.raises(InvalidInput, match="scored on test already"):
        rooms_run.run("--test")
    assert registry.model_meta("planformer_rooms", result["version"])["metrics"]["test"]


def test_recompute_gives_identical_gradients(monkeypatch):
    """TU-ROOM-08 (M2): Activation recompute (RECOMPUTE) leaves the gradients unchanged."""
    torch.manual_seed(0)
    model = rooms.RoomNet("none", pretrained=False).train()
    x = torch.rand(2, 3, 256, 256)

    def grads(flag):
        monkeypatch.setattr(rooms, "RECOMPUTE", flag)
        model.zero_grad()
        model(x).square().mean().backward()
        return torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])

    assert torch.equal(grads(False), grads(True))


def test_dinov3_encoder_learning_rates_decay_by_layer():
    """TU-ROOM-11 (M2): DINOv3 room encoders train block b at the decayed rate, heads at ROOM_LR."""
    model = rooms.RoomNet("dinov3_vits16", pretrained=False)
    optimizer, _ = rooms.make_optimizer(model, 10)
    lr = {id(p): g["initial_lr"] for g in optimizer.param_groups for p in g["params"]}  # Base
    params = dict(model.named_parameters())
    top = config.ROOM_LR * config.STAGES["rooms"]["lr"]
    vit = top * config.ROOM_BACKBONE_LR
    decay = config.ROOM_LAYER_DECAY
    expected = {"encoder.net.vit.blocks.11.mlp.up_proj.weight": vit,
                "encoder.net.vit.norm.weight": vit,
                "encoder.net.vit.blocks.0.norm1.weight": vit * decay ** 11,
                "encoder.net.vit.embeddings.patch_embeddings.weight": vit * decay ** 12}
    for name, value in expected.items():
        assert lr[id(params[name])] == pytest.approx(value), name
    heads = [n for n in params if not n.startswith("encoder.net.")]
    assert heads and all(lr[id(params[n])] == pytest.approx(top) for n in heads)


def test_plan_inference_maps_back_and_respects_the_licence(tmp_path, monkeypatch):
    """TU-ROOM-13 (M2): Any image size in, rooms in its own px; research_only refused in product."""
    from trajanos.core.errors import LicenceViolation, NotFound
    from trajanos.models.planformer import rooms_infer

    # Official ResizeAndPad geometry: a 100 x 200 image -> 128 x 256 on the 256 frame, top 64
    assert rooms_infer.frame_geometry(100, 200, 256) == (1.28, 1.28, 0, 64)
    frame = rooms_infer.to_frame(np.zeros((100, 200), np.uint8), 256)
    assert frame.shape == (256, 256, 3) and frame[:64].min() == 255 and frame[64:192].max() == 0

    # A registered research_only model (rooms_smoke sizes) answers in research mode only
    small_model(monkeypatch)
    monkeypatch.setattr(trajanos.models.config, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(rooms_infer, "DEVICE", torch.device("cpu"))
    monkeypatch.setattr(registry, "MODEL_DIR", tmp_path)
    monkeypatch.setattr(registry, "REGISTRY_PATH", tmp_path / "registry.json")
    torch.manual_seed(0)
    model = rooms.RoomNet("none", pretrained=False)
    weights = tmp_path / "planformer_rooms" / "v1.pt"
    weights.parent.mkdir()
    torch.save(model.state_dict(), weights)
    snapshot = orjson.loads(orjson.dumps(engine.config_snapshot() | SMOKE))  # As registered
    registry.register_model("planformer_rooms", "v1", weights, {
        "licence": "research_only", "data_licences": ["research_only"], "experiment": "rooms_smoke",
        "backbone": "none", "decode": config.ROOM_DECODE, "config": snapshot})
    monkeypatch.setattr(rooms_infer.engine, "config_snapshot", lambda: snapshot)
    monkeypatch.setattr(registry, "PRODUCT_MODE", True)
    with pytest.raises(NotFound, match="product mode"):  # No product_ok version to choose
        rooms_infer.load_model()
    with pytest.raises(LicenceViolation):  # Named explicitly: refused by its licence
        rooms_infer.load_model("v1")
    monkeypatch.setattr(registry, "PRODUCT_MODE", False)
    loaded = rooms_infer.load_model()

    # Perfect maps of a known plan: the decoded rooms land on the plan in image px
    image, record = fake_plan(np.random.default_rng(1), 0)
    big = cv2.resize(image, (512, 512), interpolation=cv2.INTER_NEAREST)  # 2x, square
    maps = rooms.rasterise(record["rooms"], record["openings"])
    monkeypatch.setattr(rooms, "predict", lambda m, x, tta: maps[None])
    plan = rooms_infer.predict_plan(loaded, big)
    assert plan["model"] == "planformer_rooms@v1" and len(plan["rooms"]) == len(record["rooms"])
    def boxes(items, scale):
        """Bounding boxes [x0, y0, x1, y1] of polygons times scale, sorted by x0."""
        rows = [np.r_[np.min(r["polygon"], 0), np.max(r["polygon"], 0)] * scale for r in items]
        return np.array(sorted(rows, key=lambda row: row[0]))

    # The plan's rooms at 2x within 3 px (cells, decode rounding, the resize's half pixel)
    assert np.abs(boxes(plan["rooms"], 1) - boxes(record["rooms"], 2)).max() <= 3
    assert all(r["type"] in config.ROOM_CATEGORIES for r in plan["rooms"])
    assert {o["type"] for o in plan["openings"]} == {"window", "door"}
    with pytest.raises(InvalidInput, match="uint8"):
        rooms_infer.predict_plan(loaded, big.astype(np.float32))


def test_settings_check_ignores_other_experiments_and_inert_later_settings():
    """TU-ROOM-15 (M2): A run stays the same run across unrelated entries and inert additions."""
    current = engine.config_snapshot()
    name = current["EXPERIMENT"]
    older = {k: v for k, v in current.items() if k not in engine.LATER_SETTINGS}
    older["EXPERIMENTS"] = {name: current["EXPERIMENTS"][name]}  # Before the new entries
    assert engine.changed_settings(older, current) == []
    assert engine.changed_settings(older | {"ROOM_LR": 1.0}, current) == ["ROOM_LR"]
    assert engine.changed_settings({k: v for k, v in older.items() if k != "ROOM_LR"},
                                   current) == ["ROOM_LR"]  # Never a later setting
    own = older | {"EXPERIMENTS": {name: {"ROOM_LR": 1.0}}}
    assert engine.changed_settings(own, current) == ["EXPERIMENTS"]

    # A later setting that the run's own entry sets is no inert addition
    sets_it = current | {"EXPERIMENTS": current["EXPERIMENTS"] | {name: {"ROOM_SCAN_P": 0.5}},
                         "ROOM_SCAN_P": 0.5}
    assert engine.changed_settings(older, sets_it) == ["EXPERIMENTS", "ROOM_SCAN_P"]


def test_scan_effects_keep_geometry_and_are_reproducible(monkeypatch, tmp_path):
    """TU-ROOM-16 (M2): Scan effects keep the frame; seeded copies repeat; off draws nothing."""
    image, record = fake_plan(np.random.default_rng(5), 0)
    identity = {"ink": 0.0, "paper": 1.0, "scale": 1.0, "blur": 0.0, "noise": 0.0, "jpeg": 100}
    same = rooms.scan(image, identity, np.random.default_rng(0))
    assert same.shape == image.shape and same.dtype == np.uint8
    assert np.abs(same.astype(int) - image).mean() < 1.0  # JPEG at quality 100 only
    for name, effects in config.ROOM_DEGRADE.items():
        a, b = rooms.degraded(image[None], effects), rooms.degraded(image[None], effects)
        assert np.array_equal(a, b) and a.shape == (1, *image.shape), name
        dark = image.max(axis=2) < 60  # Walls stay where they were: darker than the paper
        assert a[0][dark].mean() < a[0][~dark].mean() - 40, name
    strong = rooms.degraded(image[None], config.ROOM_DEGRADE["strong"])[0].astype(int)
    light = rooms.degraded(image[None], config.ROOM_DEGRADE["light"])[0].astype(int)
    assert np.abs(strong - image).mean() > np.abs(light - image).mean()

    # In training: off (ROOM_SCAN_P 0) gives the batches of before; on changes images, not targets
    np.save(tmp_path / "images.npy", image[None])
    rows = np.array([[e, 0] for e in range(4)])
    off = rooms.load_batch(rows, str(tmp_path / "images.npy"), [record], 7, True)
    monkeypatch.setattr(rooms, "ROOM_SCAN_P", 0.0)
    assert torch.equal(rooms.load_batch(rows, str(tmp_path / "images.npy"), [record], 7,
                                        True)[0], off[0])
    monkeypatch.setattr(rooms, "ROOM_SCAN_P", 1.0)
    on = rooms.load_batch(rows, str(tmp_path / "images.npy"), [record], 7, True)
    assert not torch.equal(on[0], off[0]) and torch.equal(on[1], off[1])


@pytest.mark.parametrize("name", ["convnext_small", "dinov3_convnext_tiny"])
def test_convnext_encoders_give_four_strides(name):
    """TU-ROOM-17 (M2): Added ConvNeXt encoders give maps at strides 4 to 32 and 256 outputs."""
    model = rooms.RoomNet(name, pretrained=False).eval()
    x = torch.rand(1, 3, 256, 256)
    with torch.no_grad():
        maps = model.encoder(nn.functional.interpolate(x, size=(512, 512)))
        out = model(x)
    assert [m.shape[1:] for m in maps] == [(c, 512 // s, 512 // s) for c, s in
                                           zip(model.encoder.dims, (4, 8, 16, 32), strict=True)]
    assert out.shape == (1, rooms.OUT, 256, 256)
    optimizer, _ = rooms.make_optimizer(model, 10)  # Encoder at ROOM_BACKBONE_LR, no layer decay
    rates = {g["initial_lr"] for g in optimizer.param_groups}
    top = config.ROOM_LR * config.STAGES["rooms"]["lr"]
    assert sorted(rates) == pytest.approx(sorted({top, top * config.ROOM_BACKBONE_LR}))


def test_ensemble_and_degraded_val_of_finished_runs(rooms_run, monkeypatch):
    """TU-ROOM-18 (M2): Ensemble of finalist seeds: val-tuned decode, test once; degraded val."""
    monkeypatch.setattr(config, "RUN_SEEDS", (42, 43))  # Two seeds, each a run of its own
    run = rooms_run.use("one")
    rooms_run.run()
    rooms_run.run("--degraded")
    degraded = orjson.loads((run / "val_degraded.json").read_bytes())
    assert set(degraded["levels"]) == set(config.ROOM_DEGRADE) and degraded["images"] == 3
    assert all(0 <= v["room_f1"] <= 100 for v in degraded["levels"].values())
    result = orjson.loads((run / "result.json").read_bytes())
    assert degraded["clean"]["room_f1"] == result["val"]["room_f1"]

    # The second seed: its seed-derived settings (seed, run name, folders) differ from the first
    for name, value in (("RUN_SEED", 43), ("RUN_NAME", f"{config.EXPERIMENT}-s43")):
        monkeypatch.setattr(config, name, value)
    second = rooms_run.use("two")
    shared = run.parent / "models"  # One registry for both seeds, as on Colab
    monkeypatch.setattr(trajanos.config, "MODEL_DIR", shared)
    monkeypatch.setattr(registry, "MODEL_DIR", shared)
    monkeypatch.setattr(registry, "REGISTRY_PATH", shared / "registry.json")
    rooms_run.run()
    second_result = orjson.loads((second / "result.json").read_bytes())

    # Two copies of one model: the same maps as the model alone (uint8 rounding)
    model = rooms.RoomNet("none", pretrained=False)
    images = np.random.default_rng(0).integers(0, 256, (2, 256, 256, 3), dtype=np.uint8)
    one, two = rooms.predict(model, images, False), rooms.predict([model, model], images, False)
    assert np.abs(one.astype(int) - two.astype(int)).max() <= 1

    # The ensemble module, imported afresh under the test settings
    for module in ("research.experiments.planformer_rooms",
                   "research.experiments.planformer_rooms_ensemble"):
        monkeypatch.delitem(sys.modules, module, raising=False)
    out = run.parent / "ensemble"

    def ensemble(*argv):
        """Execute planformer_rooms_ensemble.py with arguments, in this process."""
        monkeypatch.setattr(sys, "argv", ["planformer_rooms_ensemble", str(run), str(second),
                                          "--out", str(out), *argv])
        runpy.run_module("research.experiments.planformer_rooms_ensemble", run_name="__main__")

    with pytest.raises(InvalidInput, match="finalist"):
        ensemble()
    rooms_run.finalist.write_text(json.dumps(
        {"experiment": config.EXPERIMENT,
         "runs": {f"{config.EXPERIMENT}-s42": result["sha256"],
                  f"{config.EXPERIMENT}-s43": second_result["sha256"]}}))
    ensemble("--test")
    tuned = orjson.loads((out / "result.json").read_bytes())
    assert [m["sha256"] for m in tuned["members"]] == [result["sha256"], second_result["sha256"]]
    assert set(tuned["val"]) >= {"room_f1", "window_door_released_f1"}
    assert orjson.loads((out / "decode.json").read_bytes())["split"] == "val"
    test = orjson.loads((out / "test.json").read_bytes())
    assert test["images"] == 3 and test["decode"] == tuned["decode"]
    assert test["efficiency"]["parameters"] > 0
    with pytest.raises(InvalidInput, match="scored on test already"):
        ensemble("--test")

    # Scoring stopped after the saved predictions: resumed from them, nothing predicted again
    with pytest.raises(InvalidInput, match="no stopped test"):
        ensemble("--score-saved")
    (out / "test.json").unlink()
    monkeypatch.setattr(rooms, "predict", None)  # Any prediction would fail
    ensemble("--score-saved")
    resumed = orjson.loads((out / "test.json").read_bytes())
    assert resumed["metrics"] == test["metrics"] and resumed["ci95"] == test["ci95"]
    assert resumed["test_hash"] == test["test_hash"] and resumed["decode"] == test["decode"]
    assert resumed["resumed"]["predictions"] == hash_bytes(out / "predictions_test.json")
    for key in ("parameters", "gflops_per_view"):
        assert resumed["efficiency"][key] == pytest.approx(test["efficiency"][key])
    assert "predict_s_per_image_b1_tta" not in resumed["efficiency"]  # Never timed
    with pytest.raises(InvalidInput, match="scored on test already"):
        ensemble("--test")
