"""Cache frozen-backbone features of CACHE_SHEETS sheets per split in FEATURE_DIR (memmaps)."""

CACHE_BATCH = 16  # Views per backbone forward
PROGRESS_EVERY = 50  # Batches between progress records (a closed session resumes from there)

if __name__ == "__main__":
    # TODO PF-18 (M1): Frozen-backbone feature cache
    # Check (refuse to start rather than fill the disk)
    # How: views = CACHE_SHEETS[split] * (1 + CACHE_CROPS); bytes = views * len(BACKBONE_LAYERS)
    # How: * EMBED_DIM[BACKBONE] * (IMAGE_SIZE / PATCH)^2 * 2; total > CACHE_MAX_GB or > 0.8 *
    # How: shutil.disk_usage(FEATURE_DIR).free -> InvalidInput with the numbers
    # How: meta = {backbone id, weights sha256, BACKBONE_LAYERS, IMAGE_SIZE, manifest hash,
    # How: sheets, crops}; an existing cache with equal meta and complete progress is kept
    # Data
    # How: index = data.index_split(DATASET_DIR, split); sheets = first CACHE_SHEETS[split] of
    # How: np.random.default_rng([SEED, 7]).permutation(len(index.keys)) (fixed subset)
    # How: boxes, rot per sheet from data.view_boxes(size, np.random.default_rng([SEED, i]),
    # How: CACHE_CROPS): global + fixed detail crops, stored in FEATURE_DIR / f"{split}-views.npz"
    # How: DataLoader over the views with workers rendering them (data.render_view)
    # Model
    # How: vit = backbone.Backbone().to(DEVICE).eval(), channels_last; torch.inference_mode()
    # How: with torch.autocast(DEVICE.type, dtype=amp_settings dtype)
    # Cache
    # How: feat = np.lib.format.open_memmap(FEATURE_DIR / f"{split}.npy", mode="r+" if resuming
    # How: else "w+", dtype=np.float16, shape=(views, len(BACKBONE_LAYERS), C, S / 16, S / 16))
    # How: rows written in view order; FEATURE_DIR / f"{split}-progress.json" {"done": rows} every
    # How: PROGRESS_EVERY batches after feat.flush(); restart skips done rows
    # How: meta json written last; print one line per split: views, GB, minutes, views/s
    # Fast: workers decode PNGs while the GPU runs; features leave the GPU as float16 in one
    # Fast: copy per batch; the memmap writes through the page cache (no Python file loop)
    # Test: TU-PF-43
    raise NotImplementedError
