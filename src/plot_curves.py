"""Plot training & validation loss, accuracy, and macro-F1 curves from run records.

Supports plotting a single run (train vs VAL across 3 panels) or comparing
multiple runs (e.g. all ResNet-64 trials, or the 3 Milestone 2 classifiers).

Example usage:
    python -m src.plot_curves \
        --runs results/runs/resnet64_t01_lr1e-3_wd1e-4.json \
        --out results/figures/resnet64_curves.png
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_history(path: Path) -> Tuple[str, List[Dict[str, Any]]]:
    """Load step history from either a run JSON or a curves CSV."""
    if path.suffix.lower() == ".json":
        rec = json.loads(path.read_text(encoding="utf-8"))
        return str(rec.get("run", path.stem)), list(rec.get("history", []))
    rows: List[Dict[str, Any]] = []
    with open(path, "r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append({k: float(v) for k, v in r.items() if v != ""})
    return path.stem, rows


def plot_runs(run_paths: List[Path], out_path: Path, title: Optional[str] = None) -> None:
    """Plot Loss, Top-1 Accuracy, and Macro-F1 curves vs training step."""
    loaded = [load_history(p) for p in run_paths]
    loaded = [(name, hist) for name, hist in loaded if hist]
    if not loaded:
        raise ValueError("No non-empty training histories found in the provided files.")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    single = len(loaded) == 1

    for name, hist in loaded:
        steps = [h["step"] for h in hist]
        tr_loss = [h["train_loss"] for h in hist]
        va_loss = [h["val_loss"] for h in hist]
        tr_acc = [h["train_acc"] for h in hist]
        va_acc = [h["val_acc"] for h in hist]
        va_f1 = [h["val_f1"] for h in hist]

        best_idx = max(range(len(va_f1)), key=lambda i: va_f1[i])
        best_step = steps[best_idx]
        best_f1 = va_f1[best_idx]

        if single:
            axes[0].plot(steps, tr_loss, label="Train loss", linewidth=1.8)
            axes[0].plot(steps, va_loss, label="VAL loss", linewidth=1.8)
            axes[1].plot(steps, tr_acc, label="Train acc", linewidth=1.8)
            axes[1].plot(steps, va_acc, label="VAL acc", linewidth=1.8)
            axes[2].plot(steps, va_f1, label="VAL macro-F1", color="tab:green", linewidth=2.0)
            axes[2].axvline(best_step, color="tab:red", linestyle="--", alpha=0.7, label=f"Best @ {int(best_step)} ({best_f1:.4f})")
        else:
            axes[0].plot(steps, va_loss, label=f"{name}", linewidth=1.6)
            axes[1].plot(steps, va_acc, label=f"{name}", linewidth=1.6)
            axes[2].plot(steps, va_f1, label=f"{name} ({best_f1:.3f})", linewidth=1.6)

    axes[0].set_title("Cross-Entropy Loss" if single else "Validation Loss")
    axes[0].set_ylabel("Loss")
    axes[1].set_title("Top-1 Accuracy" if single else "Validation Top-1 Accuracy")
    axes[1].set_ylabel("Accuracy")
    axes[2].set_title("Validation Macro-F1")
    axes[2].set_ylabel("Macro-F1")

    for ax in axes:
        ax.set_xlabel("Training Step")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.suptitle(title or (f"Training & Validation Curves — {loaded[0][0]}" if single else "Classifier Training Curves"), fontsize=11)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    print(f"Saved curves figure to {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Plot training/validation curves from run JSONs or CSVs.")
    ap.add_argument("--runs", type=Path, nargs="+", required=True, help="One or more run JSON or curves CSV paths.")
    ap.add_argument("--out", type=Path, required=True, help="Output PNG path.")
    ap.add_argument("--title", type=str, default=None, help="Optional figure title.")
    args = ap.parse_args()
    plot_runs(args.runs, args.out, title=args.title)


if __name__ == "__main__":
    main()
