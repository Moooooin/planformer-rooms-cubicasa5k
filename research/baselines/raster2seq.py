"""Research-only Raster2Seq wrapper (CC BY-NC checkpoints, ADR-011): inference, protocol, VLM."""

# Licence: Raster2Seq code and checkpoints (Cornell VAILab, huggingface.co/haopt/Raster2Seq) are
# used only here under research/. Checkpoints are CC BY-NC (verify the LICENSE file at the pinned
# revision). Never imported by src/trajanos; refused when PRODUCT_MODE is on; anything trained or
# distilled from it is registered research_only (ADR-011, OD-04).
LICENCE_CLASS = "research_only"
R2S_CODE_URL = "https://github.com/Cornell-VAILab/Raster2Seq"
R2S_COMMIT = ""  # Note: pinned commit of the official code, set in BASE-06
R2S_HF_REPO = "haopt/Raster2Seq"
R2S_REVISION = ""  # Note: pinned checkpoint revision, set in BASE-06
R2S_SUBDIR = "research/raster2seq"  # Code checkout and checkpoints below trajanos.config.DATA_DIR
PUBLISHED_ROOM_F1 = 88.7  # CubiCasa5K RoomF1 of the semantic model as published (plan 16.1)
VLM_CLI_VERSION = ""  # Note: pinned Gemini CLI version of the official vlm_refinement
VLM_BUDGET = {"calls_per_image": None, "seconds_per_image": None}  # Note: fixed before runs
FINE_TUNE_ALLOWED = False  # Note: True only after written clearance (OD-03 own plans, OD-04)


def require_research_mode():
    """Raise LicenceViolation when PRODUCT_MODE is on; called first by every function here."""
    # TODO BASE-06 (M1): Inference wrapper with licence guard and output conversion
    # How: if trajanos.config.PRODUCT_MODE: raise core.errors.LicenceViolation("raster2seq")
    # How: weights only through models.registry.register_model / load_weights with
    # How: meta {"licence": LICENCE_CLASS, "source": R2S_HF_REPO, "revision": R2S_REVISION}
    # Test: TU-BASE-10
    raise NotImplementedError


def load_model():
    """Official model with the pinned checkpoint, loaded once per process."""
    # How: part of BASE-06; code checkout at DATA_DIR / R2S_SUBDIR (git clone at R2S_COMMIT,
    # How: done once by hand per the README runbook, never at import)
    # How: huggingface_hub.snapshot_download(R2S_HF_REPO, revision=R2S_REVISION, local_dir=...)
    # How: build the model exactly as the official inference script does (same config file,
    # How: same call order), torch.inference_mode, eval(); kept in a module-level variable
    # Fast: loaded once per worker process
    # Test: TU-BASE-10
    raise NotImplementedError


def predict(case, settings):
    """Study A prediction of the original Raster2Seq on one sheet image."""
    # How: part of BASE-06; require_research_mode(); model = load_model()
    # How: preprocessing exactly as the official inference (resize, pad, normalise per its config)
    # How: forward under torch.inference_mode -> official decoding of the vertex sequence
    # How: to_polygons(output, case["sheet"]) -> rooms, walls (room edges), openings if emitted
    # How: methods.make_prediction(rooms=..., walls=..., openings=..., seconds=...,
    # How: notes=[f"raster2seq@{R2S_COMMIT}", LICENCE_CLASS])
    # Fast: batch of images per call when the runner passes several pages; GPU when available
    # Test: TU-BASE-11
    raise NotImplementedError


def to_polygons(output, sheet):
    """Room Polygons and classes in the sheet frame from the official output format."""
    # How: part of BASE-06; per room: vertex list in model input pixels -> undo resize / pad ->
    # How: sheet_px; ragged rings -> core.geometry.polygons Polygons(xy, offsets, parent = -1)
    # How: semantic class names mapped to the Study A output taxonomy (one shared table)
    # Test: TU-BASE-11
    raise NotImplementedError


def to_candidate_graph(rooms, sheet):
    """CandidateGraph from Raster2Seq rooms, so research can feed it to the reconstruction."""
    # How: part of BASE-06; models.perception_interface.candidates.make_graph(sheet,
    # How: f"raster2seq@{R2S_COMMIT}", room_xy=..., room_offsets=..., wall_seg=room edges)
    # How: research use only; the product never receives such a graph
    # Test: TU-BASE-11
    raise NotImplementedError


def reproduce_cubicasa():
    """Reproduce the published CubiCasa5K protocol; our reproduced RoomF1 with metadata."""
    # TODO BASE-07 (M1): CubiCasa5K protocol reproduction
    # How: official preprocessing and evaluation script of the pinned code on the official test
    # How: split (dataset via research/datasets/registry.py, licence checked there)
    # How: returns {"room_f1": ours, "published": PUBLISHED_ROOM_F1, "commit", "revision",
    # How: "preprocessing_hash"}; reported side by side, never our own metric vs their number
    # Fast: batched inference with the official data loader settings
    # Test: TU-BASE-12
    raise NotImplementedError


def refine_vlm(case, settings):
    """Official VLM refinement as a separate Study A variant (raster2seq_vlm)."""
    # TODO BASE-10 (M3): Official VLM refinement variant
    # How: require_research_mode(); prediction = predict(case, settings); then the official
    # How: vlm_refinement step per its README (Gemini CLI at VLM_CLI_VERSION) via subprocess.run
    # How: with the budget VLM_BUDGET; only public or rights-cleared images, never real plans
    # How: without written permission (ADR-015, OD-08)
    # How: notes record CLI version, calls and seconds; no assumption that the published 88.7
    # How: includes refinement or that refinement helps
    # Test: TU-BASE-13
    raise NotImplementedError


def fine_tune(train_cases, settings):
    """Fair fine-tune on own plans with the PlanFormer compute budget; refused without clearance."""
    # TODO BASE-11 (M3): Fair fine-tune, gated by rights
    # How: require_research_mode(); FINE_TUNE_ALLOWED False -> core.errors.LicenceViolation
    # How: official training script with its documented hyperparameters, same data splits and
    # How: GPU hours as PlanFormer (Study A fairness), seeds from the experiment config
    # How: checkpoint registered research_only via models.registry.register_model
    # Test: TU-BASE-14
    raise NotImplementedError
