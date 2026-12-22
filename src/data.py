"""Dataset loading, split verification, and exact Milestone 1 augmentation.

Strictly reuses the exact index files in `data/splits/` (`train_idx.npy`,
`val_idx.npy`, `test_idx.npy`, `train_10pct_idx.npy`) and loads the single
`subset_64.npz` array file directly into RAM (with optional local SSD copy
for Google Colab sessions).
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

CLASS_NAMES = [
    "stingray",
    "coucal",
    "limpkin",
    "Bedlington terrier",
    "Border terrier",
    "butcher shop",
    "French horn",
    "rubber eraser",
    "umbrella",
    "acorn",
]

# Exact Milestone 1 protocol constants (from notebooks/cse473-team43-classifiers.ipynb
# and src/complete_run_records.py)
M1_AUGMENTATION_DESC = "random left-right flip + 4 px reflect pad + random 64x64 crop"
M1_MAX_STEPS = 6000
M1_BATCH_SIZE = 128
M1_EVAL_EVERY = 100
M1_PATIENCE = 10


def to_tensor(images_uint8: np.ndarray) -> torch.Tensor:
    """Convert (N, 64, 64, 3) uint8 RGB array to (N, 3, 64, 64) float32 in [0, 1]."""
    return torch.from_numpy(np.ascontiguousarray(images_uint8)).permute(0, 3, 1, 2).float() / 255.0


def augment(x: torch.Tensor) -> torch.Tensor:
    """Exact Milestone 1 data augmentation pipeline.

    Applies random horizontal flip (p=0.5 per image), 4-pixel reflect padding,
    and a random 64x64 crop. Operates on (B, 3, 64, 64) float tensors in [0, 1].
    """
    flip = torch.rand(x.size(0), device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    x = F.pad(x, (4, 4, 4, 4), mode="reflect")
    i, j = np.random.randint(0, 9, 2)
    return x[:, :, i : i + 64, j : j + 64]


def compute_train_stats(x_train: torch.Tensor) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
    """Compute per-channel (mean, std) strictly on the TRAIN tensor (N, 3, H, W)."""
    mean = x_train.mean(dim=(0, 2, 3))
    std = x_train.std(dim=(0, 2, 3)).clamp_min(1e-6)
    return (
        tuple(round(float(v), 6) for v in mean.tolist()),
        tuple(round(float(v), 6) for v in std.tolist()),
    )


def load_split_indices(splits_dir: str | Path) -> Dict[str, np.ndarray]:
    """Load and validate the Milestone 1 split index files."""
    sdir = Path(splits_dir)
    indices = {
        "train": np.load(sdir / "train_idx.npy"),
        "val": np.load(sdir / "val_idx.npy"),
        "test": np.load(sdir / "test_idx.npy"),
    }
    p10 = sdir / "train_10pct_idx.npy"
    if p10.exists():
        indices["train_10pct"] = np.load(p10)

    # Disjointness check
    tr_s, va_s, te_s = set(indices["train"].tolist()), set(indices["val"].tolist()), set(indices["test"].tolist())
    if (tr_s & va_s) or (tr_s & te_s) or (va_s & te_s):
        raise ValueError("Split index files overlap! Aborting to preserve protocol integrity.")
    if "train_10pct" in indices and not (set(indices["train_10pct"].tolist()) <= tr_s):
        raise ValueError("train_10pct_idx.npy is not a subset of train_idx.npy.")
    return indices


def load_dataset_splits(
    npz_path: str | Path,
    splits_dir: str | Path,
    include_test: bool = False,
    use_10pct: bool = False,
    copy_to_local: Optional[str | Path] = None,
) -> Dict[str, torch.Tensor]:
    """Load subset_64.npz into RAM using the exact Milestone 1 split index files.

    Args:
        npz_path: Path to `subset_64.npz` (e.g. on Google Drive or Kaggle input).
        splits_dir: Path to `data/splits/` containing `*_idx.npy` files.
        include_test: If False (default), TEST tensors are not returned so training
            and hyperparameter tuning scripts cannot accidentally access TEST.
        use_10pct: If True, returns the fixed 10% stratified TRAIN subset instead of 100%.
        copy_to_local: Optional fast local path (e.g. `/content/subset_64.npz` on Colab)
            to copy the npz file before loading into RAM.
    """
    src_npz = Path(npz_path)
    load_path = src_npz
    if copy_to_local is not None:
        dst_npz = Path(copy_to_local)
        if not dst_npz.exists():
            dst_npz.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_npz, dst_npz)
        load_path = dst_npz

    indices = load_split_indices(splits_dir)
    with np.load(load_path) as d:
        images = d["images"]
        labels = d["labels"]
        split_codes = d["split"] if "split" in d.files else None

    if split_codes is not None:
        if not np.all(split_codes[indices["train"]] == 0):
            raise ValueError("train_idx.npy does not match split == 0 in subset_64.npz.")
        if not np.all(split_codes[indices["val"]] == 1):
            raise ValueError("val_idx.npy does not match split == 1 in subset_64.npz.")
        if not np.all(split_codes[indices["test"]] == 2):
            raise ValueError("test_idx.npy does not match split == 2 in subset_64.npz.")

    train_key = "train_10pct" if use_10pct else "train"
    tr_idx = indices[train_key]
    va_idx = indices["val"]

    out: Dict[str, torch.Tensor] = {
        "X_train": to_tensor(images[tr_idx]),
        "y_train": torch.from_numpy(labels[tr_idx].astype(np.int64, copy=True)),
        "X_val": to_tensor(images[va_idx]),
        "y_val": torch.from_numpy(labels[va_idx].astype(np.int64, copy=True)),
    }
    if include_test:
        te_idx = indices["test"]
        out["X_test"] = to_tensor(images[te_idx])
        out["y_test"] = torch.from_numpy(labels[te_idx].astype(np.int64, copy=True))
    return out
