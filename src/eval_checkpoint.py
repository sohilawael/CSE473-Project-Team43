"""Unified checkpoint evaluation script (VAL or TEST) with SHA-256 verification.

Satisfies the CSE473 brief requirement:
  "Keep the weights of every model in your tables in cloud storage, list them
   with their SHA-256 hashes in results/checkpoints.csv, and provide one script
   that evaluates a listed checkpoint on VAL or TEST."

Example usage:
  # Verify and evaluate on VAL:
  python -m src.eval_checkpoint \
      --checkpoint /content/drive/MyDrive/CSE473/checkpoints/resnet64/resnet64_t01_best.pt \
      --checkpoints-csv results/checkpoints.csv \
      --npz /content/subset_64.npz \
      --split val

  # Single final evaluation on TEST for the selected best model:
  python -m src.eval_checkpoint \
      --checkpoint /content/drive/MyDrive/CSE473/checkpoints/resnet64/resnet64_t01_best.pt \
      --checkpoints-csv results/checkpoints.csv \
      --npz /content/subset_64.npz \
      --split test \
      --update-run-json results/runs/resnet64_t01.json
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
from sklearn.metrics import classification_report

from src.data import CLASS_NAMES, load_dataset_splits
from src.models import build_model, count_parameters
from src.utils.run_utils import (
    evaluate_model,
    register_checkpoint,
    save_json_atomic,
    sha256_file,
    verify_checkpoint_sha256,
)


def lookup_checkpoint_row(checkpoints_csv: Path, run_name: Optional[str], ckpt_name: str) -> Optional[Dict[str, str]]:
    """Find a matching entry in results/checkpoints.csv by run name or filename."""
    if not checkpoints_csv.exists():
        return None
    with open(checkpoints_csv, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if run_name and row.get("run") == run_name:
                return row
            if row.get("checkpoint_file") == ckpt_name:
                return row
    return None


def evaluate_checkpoint(
    checkpoint_path: str | Path,
    npz_path: str | Path,
    splits_dir: str | Path = "data/splits",
    split: str = "val",
    checkpoints_csv: Optional[str | Path] = None,
    expected_sha256: Optional[str] = None,
    arch_override: Optional[str] = None,
    device: Optional[torch.device] = None,
    batch_size: int = 512,
    update_run_json: Optional[str | Path] = None,
    update_checkpoints_csv: bool = False,
    force_overwrite_test: bool = False,
) -> Dict[str, Any]:
    """Load, verify SHA-256, and evaluate a saved model checkpoint on VAL or TEST."""
    split_key = split.lower().strip()
    if split_key not in ("val", "test"):
        raise ValueError(f"--split must be 'val' or 'test', got '{split}'.")

    ckpt_p = Path(checkpoint_path)
    if not ckpt_p.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_p}")

    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actual_sha = sha256_file(ckpt_p)

    payload = torch.load(ckpt_p, map_location=dev, weights_only=False)
    if isinstance(payload, dict) and "model_state_dict" in payload:
        state_dict = payload["model_state_dict"]
        arch = arch_override or str(payload.get("arch", "resnet64"))
        model_kwargs = dict(payload.get("model_kwargs", {}))
        run_name = payload.get("run")
    else:
        state_dict = payload
        arch = arch_override or "resnet64"
        model_kwargs = {}
        run_name = ckpt_p.stem.replace("_best", "")

    # SHA-256 verification against --expected-sha256 or results/checkpoints.csv
    ref_sha = expected_sha256
    csv_row = None
    if checkpoints_csv is not None:
        csv_row = lookup_checkpoint_row(Path(checkpoints_csv), run_name, ckpt_p.name)
        if ref_sha is None and csv_row and csv_row.get("sha256"):
            ref_sha = csv_row["sha256"]

    sha_verified: Optional[bool] = None
    if ref_sha:
        sha_verified = verify_checkpoint_sha256(ckpt_p, ref_sha)
        if not sha_verified:
            raise ValueError(
                f"SHA-256 mismatch for {ckpt_p.name}!\n"
                f"  Expected: {ref_sha}\n"
                f"  Actual:   {actual_sha}"
            )

    model = build_model(arch, **model_kwargs).to(dev)
    model.load_state_dict(state_dict)
    model.eval()
    num_params = count_parameters(model, trainable_only=False)

    data = load_dataset_splits(
        npz_path=npz_path,
        splits_dir=splits_dir,
        include_test=(split_key == "test"),
    )
    X_eval = data["X_test"] if split_key == "test" else data["X_val"]
    y_eval = data["y_test"] if split_key == "test" else data["y_val"]

    metrics = evaluate_model(model, X_eval, y_eval, device=dev, batch_size=batch_size, measure_inference=True)

    # Also compute per-class predictions for diagnostic reporting
    with torch.no_grad():
        preds = torch.cat(
            [model(X_eval[i : i + batch_size].to(dev)).argmax(dim=1).cpu() for i in range(0, len(X_eval), batch_size)]
        ).numpy()
    report_str = classification_report(
        y_eval.numpy(),
        preds,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )

    result: Dict[str, Any] = {
        "run": run_name,
        "arch": arch,
        "checkpoint_file": ckpt_p.name,
        "sha256": actual_sha,
        "sha256_verified": sha_verified,
        "split": split_key.upper(),
        "n_samples": int(len(X_eval)),
        "params": int(num_params),
        "loss": metrics["loss"],
        "acc": metrics["acc"],
        "f1": metrics["f1"],
        "infer_ms_per_img": metrics["infer_ms_per_img"],
        "classification_report": report_str,
    }

    # Optionally record TEST metrics once into run JSON / checkpoints.csv
    if split_key == "test" and update_run_json is not None:
        rj = Path(update_run_json)
        rec = json.loads(rj.read_text(encoding="utf-8"))
        if rec.get("test_f1") is not None and not force_overwrite_test:
            raise RuntimeError(
                f"{rj} already contains TEST metrics (test_f1={rec['test_f1']}). "
                "Per protocol, evaluate on TEST only once (pass --force-overwrite-test to override)."
            )
        rec["test_acc"] = metrics["acc"]
        rec["test_f1"] = metrics["f1"]
        rec["checkpoint_sha256"] = actual_sha
        save_json_atomic(rj, rec)

    if split_key == "test" and update_checkpoints_csv and checkpoints_csv is not None and run_name:
        register_checkpoint(
            checkpoints_csv,
            {
                "run": run_name,
                "arch": arch,
                "test_acc": metrics["acc"],
                "test_f1": metrics["f1"],
                "params": num_params,
                "sha256": actual_sha,
                "checkpoint_file": ckpt_p.name,
            },
        )

    return result


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Verify SHA-256 and evaluate a saved checkpoint on VAL or TEST.")
    ap.add_argument("--checkpoint", type=Path, required=True, help="Path to saved .pt checkpoint file.")
    ap.add_argument("--npz", type=Path, required=True, help="Path to subset_64.npz.")
    ap.add_argument("--splits-dir", type=Path, default=Path("data/splits"), help="Directory containing *_idx.npy.")
    ap.add_argument("--split", choices=["val", "test"], default="val", help="Split to evaluate on.")
    ap.add_argument("--checkpoints-csv", type=Path, default=Path("results/checkpoints.csv"), help="Optional checkpoints.csv for SHA-256 lookup.")
    ap.add_argument("--expected-sha256", type=str, default=None, help="Explicit expected SHA-256 digest.")
    ap.add_argument("--arch", type=str, default=None, help="Override architecture name if not stored in checkpoint.")
    ap.add_argument("--batch-size", type=int, default=512, help="Evaluation batch size.")
    ap.add_argument("--update-run-json", type=Path, default=None, help="Update test_acc/test_f1 in this run JSON (TEST split only).")
    ap.add_argument("--update-checkpoints-csv", action="store_true", help="Update test_acc/test_f1 in results/checkpoints.csv (TEST split only).")
    ap.add_argument("--force-overwrite-test", action="store_true", help="Allow overwriting existing test metrics in run JSON.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    res = evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        npz_path=args.npz,
        splits_dir=args.splits_dir,
        split=args.split,
        checkpoints_csv=args.checkpoints_csv,
        expected_sha256=args.expected_sha256,
        arch_override=args.arch,
        batch_size=args.batch_size,
        update_run_json=args.update_run_json,
        update_checkpoints_csv=args.update_checkpoints_csv,
        force_overwrite_test=args.force_overwrite_test,
    )
    print(f"Checkpoint : {res['checkpoint_file']} (arch={res['arch']}, params={res['params']:,})")
    print(f"SHA-256    : {res['sha256']} (verified={res['sha256_verified']})")
    print(f"Split      : {res['split']} (N={res['n_samples']})")
    print(
        f"Metrics    : loss={res['loss']:.5f} | top1_acc={res['acc']:.4f} | "
        f"macro_f1={res['f1']:.4f} | infer={res['infer_ms_per_img']:.4f} ms/img"
    )
    print("\nPer-class report:\n" + res["classification_report"])


if __name__ == "__main__":
    main()
