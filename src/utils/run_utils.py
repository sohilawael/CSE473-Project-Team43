"""Run-logging, atomic checkpointing, SHA-256 hashing, and evaluation utilities."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

CHECKPOINT_CSV_COLUMNS = [
    "model",
    "run",
    "arch",
    "val_acc",
    "val_f1",
    "test_acc",
    "test_f1",
    "params",
    "sha256",
    "checkpoint_file",
    "cloud_url",
    "notes",
]


def get_git_commit(repo_dir: Optional[str | Path] = None) -> str:
    """Return the short git commit hash, or 'unknown' if outside a git clone."""
    try:
        cmd = ["git", "rev-parse", "--short", "HEAD"]
        if repo_dir is not None:
            cmd = ["git", "-C", str(repo_dir), "rev-parse", "--short", "HEAD"]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return "unknown"


def get_gpu_name(device: torch.device) -> str:
    """Return human-readable hardware name (e.g., 'Tesla T4' or 'cpu')."""
    if device.type == "cuda" and torch.cuda.is_available():
        return torch.cuda.get_device_name(device)
    return "cpu"


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 hex digest of a file without loading it all into RAM."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def verify_checkpoint_sha256(checkpoint_path: str | Path, expected_sha256: str) -> bool:
    """Return True if the file's SHA-256 matches expected_sha256 (case-insensitive)."""
    actual = sha256_file(checkpoint_path)
    return actual.lower() == expected_sha256.strip().lower()


def save_json_atomic(path: str | Path, payload: Dict[str, Any]) -> None:
    """Atomically write a JSON file so interrupted Drive syncs never leave corrupt files."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")
    os.replace(tmp, p)


def save_torch_atomic(path: str | Path, obj: Any) -> None:
    """Atomically save a PyTorch checkpoint file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, p)


def save_curves_csv(path: str | Path, history: List[Dict[str, Any]]) -> None:
    """Save training/validation curves to CSV for plotting."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not history:
        return
    fieldnames = list(history[0].keys())
    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)
    os.replace(tmp, p)


def load_yaml_config(path: str | Path) -> Dict[str, Any]:
    """Load a YAML (or JSON) configuration file."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() == ".json":
        return json.loads(text)
    try:
        import yaml  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "PyYAML is required to load .yaml configs. Install it with `pip install pyyaml`."
        ) from exc
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping at root of {p}")
    return data


def compute_metrics(logits: torch.Tensor, y_true: torch.Tensor) -> Tuple[float, float]:
    """Compute top-1 accuracy and macro-F1 matching Milestone 1."""
    preds = logits.argmax(dim=1).detach().cpu().numpy()
    targets = y_true.detach().cpu().numpy()
    acc = float(accuracy_score(targets, preds))
    f1 = float(f1_score(targets, preds, average="macro"))
    return acc, f1


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    batch_size: int = 512,
    measure_inference: bool = False,
) -> Dict[str, float]:
    """Evaluate a classifier on (X, y), returning loss, top-1 accuracy, macro-F1, and optional latency."""
    was_training = model.training
    model.eval()
    logits_list: List[torch.Tensor] = []

    if measure_inference and device.type == "cuda":
        # Short warmup for accurate GPU timing
        _ = model(X[: min(batch_size, len(X))].to(device))
        torch.cuda.synchronize(device)

    t0 = time.perf_counter()
    for i in range(0, len(X), batch_size):
        xb = X[i : i + batch_size].to(device, non_blocking=True)
        logits_list.append(model(xb).cpu())
    if measure_inference and device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed_s = time.perf_counter() - t0

    logits = torch.cat(logits_list, dim=0)
    loss = float(F.cross_entropy(logits, y).item())
    acc, f1 = compute_metrics(logits, y)

    if was_training:
        model.train()

    res = {
        "loss": round(loss, 5),
        "acc": round(acc, 4),
        "f1": round(f1, 4),
    }
    if measure_inference:
        res["infer_ms_per_img"] = round(elapsed_s / max(len(X), 1) * 1000.0, 4)
    return res


def register_checkpoint(csv_path: str | Path, row: Dict[str, Any]) -> None:
    """Insert or update a checkpoint entry (keyed by `run`) in results/checkpoints.csv."""
    p = Path(csv_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    existing: List[Dict[str, str]] = []
    if p.exists():
        with open(p, "r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                existing.append(r)

    clean_row = {col: ("" if row.get(col) is None else str(row.get(col))) for col in CHECKPOINT_CSV_COLUMNS}

    updated = False
    for idx, r in enumerate(existing):
        if r.get("run") == clean_row["run"]:
            # Preserve non-empty existing fields if the new update leaves them blank
            merged = {col: (clean_row[col] if clean_row[col] != "" else r.get(col, "")) for col in CHECKPOINT_CSV_COLUMNS}
            existing[idx] = merged
            updated = True
            break
    if not updated:
        existing.append(clean_row)

    tmp = p.with_suffix(p.suffix + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CHECKPOINT_CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(existing)
    os.replace(tmp, p)


def capture_rng_state(batch_generator: torch.Generator) -> Dict[str, Any]:
    """Capture RNG states for deterministic checkpoint resumption."""
    state: Dict[str, Any] = {
        "torch": torch.get_rng_state(),
        "numpy": np.random.get_state(),
        "batch_gen": batch_generator.get_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def _as_cpu_byte_tensor(t: Any) -> torch.Tensor:
    if isinstance(t, torch.Tensor):
        return t.detach().cpu().to(torch.uint8)
    return torch.as_tensor(t, dtype=torch.uint8).cpu()


def restore_rng_state(state: Optional[Dict[str, Any]], batch_generator: torch.Generator) -> None:
    """Restore RNG states from a resume checkpoint (ensuring CPU ByteTensor)."""
    if not state:
        return
    if "torch" in state:
        torch.set_rng_state(_as_cpu_byte_tensor(state["torch"]))
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "batch_gen" in state:
        batch_generator.set_state(_as_cpu_byte_tensor(state["batch_gen"]))
    if "cuda" in state and torch.cuda.is_available():
        try:
            cuda_states = [_as_cpu_byte_tensor(s) for s in state["cuda"]]
            torch.cuda.set_rng_state_all(cuda_states)
        except Exception:
            # Safe fallback if resuming on a different GPU count/device
            pass
