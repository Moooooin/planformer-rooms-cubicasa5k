"""Settings shared by all model packages: DEVICE (cuda, else mps, else cpu) and SEED."""

import torch

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")  # Note: no float64 on MPS; solver-in-the-loop math runs on CPU
else:
    DEVICE = torch.device("cpu")

SEED = 42  # Global seed of training runs; data splits are seeded by building id, not by this
