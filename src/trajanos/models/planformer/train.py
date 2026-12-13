"""Train PlanFormer through the stages of STAGE_ORDER, resuming automatically, save MODEL_PATH."""

RUN_SEED = 42  # Note: Study A repeats runs with several seeds; the data splits do not change

if __name__ == "__main__":
    # TODO PF-19 (M1): First training run: dense stage on cached features
    # Data (splits by building from the manifest)
    # How: manifest = shards.read_manifest(DATASET_DIR); shards.verify_dataset(DATASET_DIR,
    # How: ("train", "val")) must be empty (a broken copy fails here, not mid-run)
    # How: index per split = data.index_split; "cached" stages read FEATURE_DIR (meta must match
    # How: backbone, weights hash and manifest hash, else run cache_features.py first)
    # How: train loader over data.stage_items(n, epochs, RUN_SEED) sliced at the resumed item;
    # How: val loader with mode "eval" (persistent workers, reused every epoch)
    # Model
    # How: model = model.build_model(heads of the stages so far); torch.manual_seed(RUN_SEED)
    # How: optimizer, scheduler = engine.make_optimizer(model, stage, total_steps)
    # Resume
    # How: path = engine.latest_checkpoint(); if path: state = engine.load_checkpoint(...) and the
    # How: stage loop starts at state["stage"]; a finished stage is never rerun
    # Training (one print per epoch: stage, epoch, every loss part, val metrics, minutes)
    # How: engine.train_epoch then engine.evaluate on val; best val metric of the stage (dense:
    # How: mean of wall IoU and junction F1) kept as CHECKPOINT_DIR / f"best-{stage}.pt"
    # Final test + save
    # How: best weights of the last stage; test split once per finished configuration
    # How: torch.save(model.state_dict(), MODEL_PATH)
    # How: models.registry.register_model("planformer", version, MODEL_PATH, meta) with metrics,
    # How: datasets [manifest hash], data_licences [manifest["licence"]], parents [[BACKBONE,
    # How: weights sha256]] (the backbone weights registered once with BACKBONE_LICENCE), stage
    # How: list and config snapshot; the effective licence stays "unknown" until OD-05 is decided
    # Test: TR-PF-01
    # TODO PF-26 (M2): Staged training: heads individually, then joint with selective fine-tuning
    # How: for stage in STAGE_ORDER: model gains the stage's heads (strict=False load of earlier
    # How: weights); set_trainable to STAGES[stage]["train"]; fresh optimizer per stage
    # How: vector and annotation stages on cached features with the dense parts frozen
    # How: joint: data "images" with random views and gpu_augment; backbone_top unfrozen with
    # How: layer-wise decay; all main losses; best by mean of room F1, line F1, dimension F1
    # How: each finished stage's best weights registered as its own version (ablation baseline)
    # Test: TR-PF-02, TU-PF-23
    # TODO PF-33 (M3): Loss-scale probe, auxiliary stage and documented ablations
    # How: before each stage: LOSS_PROBE_STEPS steps without update, mean of every part printed
    # How: and written to the run ledger (research/experiments/tracking.py) with LOSS_WEIGHTS
    # How: "aux" appended to STAGE_ORDER: topology, reprojection, NLL and metric terms switched on
    # How: ablation switches = the STAGES and LOSS_WEIGHTS tables; one run per removed term, same
    # How: data, steps and seeds; results reported per term (plan 4.1: scaling and ablations)
    # How: after training: quality.fit_quality on train / val -> QUALITY_PATH, hash in meta
    # Test: TU-PF-42
    raise NotImplementedError
