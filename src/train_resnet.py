"""Train and tune the from-scratch ResNet-64 classifier (Milestone 2, Step 1).

Enforces strict Milestone 1 parity:
  - Exact TRAIN / VAL split index files from `data/splits/` (TEST is never loaded)
  - Exact Milestone 1 augmentation (`random left-right flip + 4 px reflect pad + random 64x64 crop`)
  - Exact step budget (`max_steps=6000`), batch size (`128`), eval cadence (`100`),
    and early stopping (`patience=10` on VAL macro-F1)
  - Max 4 hyperparameter trials per model at 100% TRAIN labels (Milestone 2 Brief, Slide 14)
  - Full Google Drive checkpoint save/resume (weights, optimizer, LR scheduler,
    step/epoch, accumulated training time, peak GPU memory, history, RNG state)
  - Every run (including failed/interrupted runs) logged to `results/runs/<run>.json`
    plus curve CSVs in `results/curves/<run>.csv` and SHA-256 checkpoint hashing.

Example usage (Google Colab):
    python -m src.train_resnet \
        --config configs/resnet64.yaml \
        --npz /content/drive/MyDrive/CSE473/subset_64.npz \
        --copy-to-local /content/subset_64.npz \
        --ckpt-dir /content/drive/MyDrive/CSE473/checkpoints/resnet64 \
        --member "Your Name" \
        --all-trials --resume
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data import (
    M1_AUGMENTATION_DESC,
    M1_BATCH_SIZE,
    M1_EVAL_EVERY,
    M1_MAX_STEPS,
    M1_PATIENCE,
    augment,
    compute_train_stats,
    load_dataset_splits,
)
from src.models import ResNet64, build_model, count_parameters, summarize_resnet
from src.utils.run_utils import (
    capture_rng_state,
    evaluate_model,
    get_git_commit,
    get_gpu_name,
    load_yaml_config,
    register_checkpoint,
    restore_rng_state,
    save_curves_csv,
    save_json_atomic,
    save_torch_atomic,
    sha256_file,
)


def build_optimizer(
    name: str,
    params: Any,
    lr: float,
    weight_decay: float = 0.0,
    momentum: float = 0.9,
    beta2: float = 0.999,
) -> torch.optim.Optimizer:
    """Create a PyTorch optimizer by name (supports Part 1 and Part 2 optimizers)."""
    key = name.lower().strip()
    if key == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay, betas=(0.9, beta2))
    if key == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay, betas=(0.9, beta2))
    if key == "nadam":
        return torch.optim.NAdam(params, lr=lr, weight_decay=weight_decay, betas=(0.9, beta2))
    if key == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=momentum, weight_decay=weight_decay, nesterov=True)
    if key == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr, momentum=momentum, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer '{name}'. Expected one of: adamw, adam, nadam, sgd, rmsprop.")


def build_scheduler(
    name: str,
    optimizer: torch.optim.Optimizer,
    max_steps: int,
    min_lr: float = 1e-6,
) -> Optional[torch.optim.lr_scheduler.LRScheduler]:
    """Create a step-based LR scheduler (or None for constant LR)."""
    key = (name or "none").lower().strip()
    if key in ("none", "constant", ""):
        return None
    if key == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(max_steps, 1), eta_min=min_lr)
    raise ValueError(f"Unsupported scheduler '{name}'. Expected 'cosine' or 'none'.")


def _set_seeds(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_single_trial(
    run_name: str,
    trial_cfg: Dict[str, Any],
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    runs_dir: str | Path,
    curves_dir: str | Path,
    ckpt_dir: str | Path,
    member: str,
    device: Optional[torch.device] = None,
    resume: bool = True,
    force: bool = False,
    save_every: int = 500,
    repo_dir: Optional[str | Path] = None,
    checkpoints_csv: Optional[str | Path] = None,
    cloud_url_prefix: str = "",
) -> Dict[str, Any]:
    """Run one training trial with full Drive checkpoint save/resume and JSON logging.

    Never touches TEST data. Writes `results/runs/<run_name>.json` even on failure.
    """
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    runs_dir = Path(runs_dir)
    curves_dir = Path(curves_dir)
    ckpt_dir = Path(ckpt_dir)
    runs_dir.mkdir(parents=True, exist_ok=True)
    curves_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    run_json_path = runs_dir / f"{run_name}.json"
    curves_csv_path = curves_dir / f"{run_name}.csv"
    last_ckpt_path = ckpt_dir / f"{run_name}_last.pt"
    best_ckpt_path = ckpt_dir / f"{run_name}_best.pt"

    # Skip cleanly if already finished and resuming a sweep
    if resume and not force and run_json_path.exists() and best_ckpt_path.exists():
        try:
            existing_rec = json.loads(run_json_path.read_text(encoding="utf-8"))
            if existing_rec.get("status") == "completed":
                print(f"[SKIP] {run_name} already completed (val_f1={existing_rec.get('val_f1')}).")
                return existing_rec
        except Exception:
            pass

    # Extract hyperparameters (defaulting to exact Milestone 1 protocol values)
    arch = str(trial_cfg.get("arch", "resnet64"))
    seed = int(trial_cfg.get("seed", 0))
    batch_size = int(trial_cfg.get("batch_size", M1_BATCH_SIZE))
    max_steps = int(trial_cfg.get("max_steps", M1_MAX_STEPS))
    eval_every = int(trial_cfg.get("eval_every", M1_EVAL_EVERY))
    patience = int(trial_cfg.get("patience", M1_PATIENCE))
    optimizer_name = str(trial_cfg.get("optimizer", "AdamW"))
    lr = float(trial_cfg.get("lr", 1e-3))
    weight_decay = float(trial_cfg.get("weight_decay", 1e-4))
    momentum = float(trial_cfg.get("momentum", 0.9))
    beta2 = float(trial_cfg.get("beta2", 0.999))
    scheduler_name = str(trial_cfg.get("scheduler", "cosine"))
    min_lr = float(trial_cfg.get("min_lr", 1e-6))
    dropout = float(trial_cfg.get("dropout", 0.0))
    channels = list(trial_cfg.get("channels", [32, 64, 128, 256]))
    blocks_per_stage = list(trial_cfg.get("blocks_per_stage", [2, 2, 2, 2]))
    normalize_input = bool(trial_cfg.get("normalize_input", True))
    use_10pct = bool(trial_cfg.get("use_10pct", False))
    grad_clip_norm = trial_cfg.get("grad_clip_norm", None)

    _set_seeds(seed)
    commit_hash = get_git_commit(repo_dir)
    gpu_name = get_gpu_name(dev)

    # Fit input normalization strictly on TRAIN
    if normalize_input:
        train_mean, train_std = compute_train_stats(X_train)
    else:
        train_mean, train_std = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)

    model_kwargs: Dict[str, Any] = {
        "num_classes": 10,
        "channels": channels,
        "blocks_per_stage": blocks_per_stage,
        "dropout": dropout,
        "input_mean": list(train_mean),
        "input_std": list(train_std),
    }
    model = build_model(arch, **model_kwargs).to(dev)
    num_params = count_parameters(model, trainable_only=False)

    optimizer = build_optimizer(
        optimizer_name,
        model.parameters(),
        lr=lr,
        weight_decay=weight_decay,
        momentum=momentum,
        beta2=beta2,
    )
    scheduler = build_scheduler(scheduler_name, optimizer, max_steps=max_steps, min_lr=min_lr)
    batch_gen = torch.Generator().manual_seed(seed)

    full_config: Dict[str, Any] = {
        "arch": arch,
        "channels": channels,
        "blocks_per_stage": blocks_per_stage,
        "dropout": dropout,
        "normalize_input": normalize_input,
        "train_mean": list(train_mean),
        "train_std": list(train_std),
        "optimizer": optimizer_name,
        "lr": lr,
        "weight_decay": weight_decay,
        "scheduler": scheduler_name,
        "min_lr": min_lr if scheduler is not None else None,
        "batch_size": batch_size,
        "max_steps": max_steps,
        "eval_every": eval_every,
        "patience": patience,
        "early_stop_metric": "val macro-F1",
        "augmentation": M1_AUGMENTATION_DESC,
        "init": "random (Kaiming normal, from scratch)",
        "train_labels": "10%" if use_10pct else "100%",
    }
    if optimizer_name.lower() in ("sgd", "rmsprop"):
        full_config["momentum"] = momentum
    if optimizer_name.lower() in ("adam", "adamw", "nadam"):
        full_config["beta2"] = beta2
    if grad_clip_norm is not None:
        full_config["grad_clip_norm"] = float(grad_clip_norm)

    # State variables (potentially restored from resume checkpoint)
    start_step = 0
    best_f1 = -1.0
    best_acc = 0.0
    best_step = 0
    bad_evals = 0
    accumulated_train_time_s = 0.0
    peak_gpu_mem_mb = 0.0
    history: List[Dict[str, Any]] = []
    sessions_count = 1

    if resume and not force and last_ckpt_path.exists():
        ckpt = torch.load(last_ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler is not None and ckpt.get("scheduler_state_dict") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_step = int(ckpt["step"])
        best_f1 = float(ckpt["best_f1"])
        best_acc = float(ckpt.get("best_acc", 0.0))
        best_step = int(ckpt["best_step"])
        bad_evals = int(ckpt["bad_evals"])
        accumulated_train_time_s = float(ckpt.get("train_time_s", 0.0))
        peak_gpu_mem_mb = float(ckpt.get("peak_gpu_mem_MB", 0.0))
        history = list(ckpt.get("history", []))
        sessions_count = int(ckpt.get("sessions", 1)) + 1
        restore_rng_state(ckpt.get("rng_state"), batch_gen)
        print(
            f"[RESUME] {run_name} from step {start_step}/{max_steps} "
            f"(best_f1={best_f1:.4f} @ step {best_step}, prev_time={accumulated_train_time_s:.1f}s)"
        )

    steps_per_epoch = max(len(X_train) / float(batch_size), 1.0)

    def _build_record(
        status: str,
        step_now: int,
        val_acc_now: Optional[float],
        val_f1_now: Optional[float],
        infer_ms: Optional[float] = None,
        ckpt_sha: Optional[str] = None,
        error_msg: Optional[str] = None,
    ) -> Dict[str, Any]:
        rec: Dict[str, Any] = {
            "run": run_name,
            "status": status,
            "member": member,
            "commit": commit_hash,
            "config": full_config,
            "lr": lr,
            "weight_decay": weight_decay,
            "seed": seed,
            "n_train": int(len(X_train)),
            "steps": int(step_now),
            "best_step": int(best_step),
            "epochs_equiv": round(step_now / steps_per_epoch, 2),
            "sessions": int(sessions_count),
            "params": int(num_params),
            "train_time_s": round(accumulated_train_time_s, 1),
            "infer_ms_per_img": infer_ms,
            "peak_gpu_mem_MB": round(peak_gpu_mem_mb, 1),
            "gpu": gpu_name,
            "val_acc": val_acc_now,
            "val_f1": val_f1_now,
            "test_acc": None,
            "test_f1": None,
            "checkpoint_file": str(best_ckpt_path.name) if best_ckpt_path.exists() else None,
            "checkpoint_sha256": ckpt_sha,
            "curves_file": f"results/curves/{run_name}.csv",
            "history": history,
        }
        if error_msg is not None:
            rec["error"] = error_msg
        return rec

    def _save_resume_checkpoint(step_now: int) -> None:
        save_torch_atomic(
            last_ckpt_path,
            {
                "arch": arch,
                "model_kwargs": {k: v for k, v in model_kwargs.items() if k not in ("input_mean", "input_std")},
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                "step": int(step_now),
                "epoch": step_now / steps_per_epoch,
                "best_f1": float(best_f1),
                "best_acc": float(best_acc),
                "best_step": int(best_step),
                "bad_evals": int(bad_evals),
                "train_time_s": float(accumulated_train_time_s),
                "peak_gpu_mem_MB": float(peak_gpu_mem_mb),
                "sessions": int(sessions_count),
                "history": history,
                "rng_state": capture_rng_state(batch_gen),
                "config": full_config,
            },
        )

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    # Write initial running record so even immediate crashes are logged
    save_json_atomic(
        run_json_path,
        _build_record(
            status="running",
            step_now=start_step,
            val_acc_now=round(best_acc, 4) if best_f1 >= 0 else None,
            val_f1_now=round(best_f1, 4) if best_f1 >= 0 else None,
        ),
    )

    step = start_step
    running_loss_sum = 0.0
    running_correct = 0
    running_samples = 0
    session_t0 = time.perf_counter()
    session_eval_time = 0.0

    try:
        model.train()
        loop_start = max_steps if bad_evals >= patience else start_step
        for step in range(loop_start + 1, max_steps + 1):
            idx = torch.randint(0, len(X_train), (batch_size,), generator=batch_gen)
            xb = augment(X_train[idx].to(dev, non_blocking=True))
            yb = y_train[idx].to(dev, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            if not math.isfinite(float(loss.item())):
                raise RuntimeError(f"Non-finite training loss ({loss.item()}) at step {step}.")

            loss.backward()
            if grad_clip_norm is not None:
                nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip_norm))
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            running_loss_sum += float(loss.item()) * yb.size(0)
            running_correct += int((logits.argmax(dim=1) == yb).sum().item())
            running_samples += int(yb.size(0))

            should_eval = (step % eval_every == 0) or (step == max_steps)
            if should_eval:
                te0 = time.perf_counter()
                val_metrics = evaluate_model(model, X_val, y_val, device=dev)
                train_loss_avg = running_loss_sum / max(running_samples, 1)
                train_acc_avg = running_correct / max(running_samples, 1)
                current_lr = float(optimizer.param_groups[0]["lr"])

                history.append(
                    {
                        "step": int(step),
                        "epoch": round(step / steps_per_epoch, 3),
                        "lr": round(current_lr, 8),
                        "train_loss": round(train_loss_avg, 5),
                        "train_acc": round(train_acc_avg, 4),
                        "val_loss": val_metrics["loss"],
                        "val_acc": val_metrics["acc"],
                        "val_f1": val_metrics["f1"],
                    }
                )
                running_loss_sum = 0.0
                running_correct = 0
                running_samples = 0

                improved = val_metrics["f1"] > best_f1
                if improved:
                    best_f1 = val_metrics["f1"]
                    best_acc = val_metrics["acc"]
                    best_step = step
                    bad_evals = 0
                    save_torch_atomic(
                        best_ckpt_path,
                        {
                            "arch": arch,
                            "model_kwargs": {
                                k: v for k, v in model_kwargs.items() if k not in ("input_mean", "input_std")
                            },
                            "model_state_dict": model.state_dict(),
                            "config": full_config,
                            "run": run_name,
                            "seed": seed,
                            "best_step": int(best_step),
                            "val_acc": float(best_acc),
                            "val_f1": float(best_f1),
                        },
                    )
                else:
                    bad_evals += 1

                if dev.type == "cuda":
                    peak_gpu_mem_mb = max(peak_gpu_mem_mb, torch.cuda.max_memory_allocated(dev) / 1e6)

                session_eval_time += time.perf_counter() - te0
                now_train_time = accumulated_train_time_s + (time.perf_counter() - session_t0 - session_eval_time)

                print(
                    f"[{run_name}] step {step:4d}/{max_steps} | "
                    f"tr_loss={train_loss_avg:.4f} tr_acc={train_acc_avg:.4f} | "
                    f"val_loss={val_metrics['loss']:.4f} val_acc={val_metrics['acc']:.4f} "
                    f"val_f1={val_metrics['f1']:.4f} (best={best_f1:.4f}@{best_step}) | "
                    f"bad={bad_evals}/{patience} | lr={current_lr:.2e}"
                )

                # Save resumable Drive checkpoint periodically or on improvement
                if improved or (save_every > 0 and step % save_every == 0) or (step == max_steps):
                    accumulated_train_time_s = now_train_time
                    session_t0 = time.perf_counter()
                    session_eval_time = 0.0
                    _save_resume_checkpoint(step)
                    save_curves_csv(curves_csv_path, history)
                    save_json_atomic(
                        run_json_path,
                        _build_record(
                            status="running",
                            step_now=step,
                            val_acc_now=round(best_acc, 4),
                            val_f1_now=round(best_f1, 4),
                        ),
                    )

                if bad_evals >= patience:
                    print(f"[{run_name}] Early stopping triggered at step {step} (patience={patience}).")
                    break

        # Accumulate final training time segment
        accumulated_train_time_s += max(0.0, time.perf_counter() - session_t0 - session_eval_time)
        if dev.type == "cuda":
            peak_gpu_mem_mb = max(peak_gpu_mem_mb, torch.cuda.max_memory_allocated(dev) / 1e6)

        # Save final resume checkpoint and restore best VAL checkpoint for final VAL measurement
        _save_resume_checkpoint(step)
        best_payload = torch.load(best_ckpt_path, map_location=dev, weights_only=False)
        model.load_state_dict(best_payload["model_state_dict"])

        final_val = evaluate_model(model, X_val, y_val, device=dev, measure_inference=True)
        ckpt_sha = sha256_file(best_ckpt_path)

        record = _build_record(
            status="completed",
            step_now=step,
            val_acc_now=final_val["acc"],
            val_f1_now=final_val["f1"],
            infer_ms=final_val["infer_ms_per_img"],
            ckpt_sha=ckpt_sha,
        )
        save_curves_csv(curves_csv_path, history)
        save_json_atomic(run_json_path, record)

        if checkpoints_csv is not None:
            cloud_url = f"{cloud_url_prefix.rstrip('/')}/{best_ckpt_path.name}" if cloud_url_prefix else ""
            register_checkpoint(
                checkpoints_csv,
                {
                    "model": "ResNet-64 (from scratch)",
                    "run": run_name,
                    "arch": arch,
                    "val_acc": final_val["acc"],
                    "val_f1": final_val["f1"],
                    "test_acc": None,
                    "test_f1": None,
                    "params": num_params,
                    "sha256": ckpt_sha,
                    "checkpoint_file": best_ckpt_path.name,
                    "cloud_url": cloud_url,
                    "notes": f"best_step={best_step}, lr={lr}, wd={weight_decay}, opt={optimizer_name}, sched={scheduler_name}",
                },
            )

        print(
            f"[DONE] {run_name} | val_acc={final_val['acc']:.4f} | val_f1={final_val['f1']:.4f} | "
            f"time={record['train_time_s']}s | infer={final_val['infer_ms_per_img']} ms/img | "
            f"peak_mem={record['peak_gpu_mem_MB']} MB | sha256={ckpt_sha[:12]}..."
        )
        return record

    except BaseException as exc:
        # Log failed or KeyboardInterrupt-interrupted runs (strictly required by brief!)
        accumulated_train_time_s += max(0.0, time.perf_counter() - session_t0 - session_eval_time)
        if dev.type == "cuda":
            try:
                peak_gpu_mem_mb = max(peak_gpu_mem_mb, torch.cuda.max_memory_allocated(dev) / 1e6)
            except Exception:
                pass
        status = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        try:
            _save_resume_checkpoint(step)
        except Exception:
            pass
        save_curves_csv(curves_csv_path, history)
        err_record = _build_record(
            status=status,
            step_now=step,
            val_acc_now=round(best_acc, 4) if best_f1 >= 0 else None,
            val_f1_now=round(best_f1, 4) if best_f1 >= 0 else None,
            error_msg=f"{type(exc).__name__}: {exc}",
        )
        save_json_atomic(run_json_path, err_record)
        print(f"[{status.upper()}] {run_name} logged to {run_json_path}: {exc}")
        if not isinstance(exc, KeyboardInterrupt):
            traceback.print_exc()
        raise


def write_trials_summary_csv(records: List[Dict[str, Any]], out_csv: str | Path) -> None:
    """Write or merge a compact CSV summary of ResNet-64 hyperparameter trials (keyed by run)."""
    p = Path(out_csv)
    p.parent.mkdir(parents=True, exist_ok=True)
    cols = [
        "run",
        "status",
        "member",
        "lr",
        "weight_decay",
        "seed",
        "n_train",
        "steps",
        "best_step",
        "params",
        "train_time_s",
        "infer_ms_per_img",
        "peak_gpu_mem_MB",
        "gpu",
        "val_acc",
        "val_f1",
        "checkpoint_sha256",
    ]
    merged_rows: Dict[str, Dict[str, Any]] = {}
    if p.exists():
        with open(p, "r", newline="", encoding="utf-8") as f:
            for existing in csv.DictReader(f):
                if existing.get("run"):
                    merged_rows[existing["run"]] = existing
    for r in records:
        merged_rows[str(r["run"])] = {c: r.get(c) for c in cols}

    with open(p, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        for row in merged_rows.values():
            writer.writerow({c: row.get(c) for c in cols})


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train from-scratch ResNet-64 with Milestone 1 parity.")
    ap.add_argument("--config", type=Path, default=Path("configs/resnet64.yaml"), help="Path to YAML config.")
    ap.add_argument("--npz", type=Path, required=False, help="Path to subset_64.npz.")
    ap.add_argument("--copy-to-local", type=Path, default=None, help="Optional fast local SSD path (e.g. /content/subset_64.npz).")
    ap.add_argument("--splits-dir", type=Path, default=Path("data/splits"), help="Directory containing *_idx.npy.")
    ap.add_argument("--runs-dir", type=Path, default=Path("results/runs"), help="Directory for per-run JSON logs.")
    ap.add_argument("--curves-dir", type=Path, default=Path("results/curves"), help="Directory for per-run CSV curves.")
    ap.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/resnet64"), help="Directory for checkpoints (Drive on Colab).")
    ap.add_argument("--checkpoints-csv", type=Path, default=Path("results/checkpoints.csv"), help="SHA-256 checkpoint registry CSV.")
    ap.add_argument("--trials-csv", type=Path, default=Path("results/resnet64_trials.csv"), help="Output CSV summarizing trials.")
    ap.add_argument("--member", type=str, default=None, help="Team member name (overrides config default).")
    ap.add_argument("--trial", type=str, default=None, help="Run a single named trial from config.")
    ap.add_argument("--all-trials", action="store_true", help="Run all trials defined in config (max 4 per Slide 14).")
    ap.add_argument("--resume", action="store_true", help="Resume from last checkpoint / skip completed trials.")
    ap.add_argument("--force", action="store_true", help="Ignore existing completed runs and retrain from step 0.")
    ap.add_argument("--save-every", type=int, default=500, help="Save resumable checkpoint every N steps.")
    ap.add_argument("--cloud-url-prefix", type=str, default="", help="Optional Google Drive folder URL prefix for checkpoints.csv.")
    ap.add_argument("--summary-only", action="store_true", help="Print the ResNet-64 layer-by-layer summary and exit.")
    ap.add_argument("--max-steps-override", type=int, default=None, help="Override max_steps ONLY for quick smoke tests.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    defaults = dict(cfg.get("defaults", {}))

    if args.summary_only:
        model = ResNet64(
            num_classes=10,
            channels=defaults.get("channels", [32, 64, 128, 256]),
            blocks_per_stage=defaults.get("blocks_per_stage", [2, 2, 2, 2]),
            dropout=float(defaults.get("dropout", 0.0)),
        )
        _, md = summarize_resnet(model)
        print(md)
        return

    if args.npz is None:
        raise SystemExit("Error: --npz <path/to/subset_64.npz> is required unless --summary-only is set.")

    trials_list: List[Dict[str, Any]] = list(cfg.get("trials", []))
    if len(trials_list) > 4:
        raise ValueError(
            f"Config defines {len(trials_list)} trials, exceeding the strict Milestone 2 Brief (Slide 14) budget of 4 trials!"
        )

    if args.trial:
        selected = [t for t in trials_list if t["name"] == args.trial]
        if not selected:
            names = [t["name"] for t in trials_list]
            raise ValueError(f"Trial '{args.trial}' not found in {args.config}. Available: {names}")
    elif args.all_trials:
        selected = trials_list
    else:
        # Default to first trial if neither --trial nor --all-trials is specified
        selected = trials_list[:1]

    member = args.member or str(cfg.get("member", "Team T43 Member"))
    data = load_dataset_splits(
        npz_path=args.npz,
        splits_dir=args.splits_dir,
        include_test=False,  # Strictly locked out during training/tuning
        use_10pct=bool(defaults.get("use_10pct", False)),
        copy_to_local=args.copy_to_local,
    )
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    print(f"Loaded RAM tensors: TRAIN={tuple(X_train.shape)}, VAL={tuple(X_val.shape)} (TEST locked)")

    # Print architecture summary once at start
    preview_model = ResNet64(
        num_classes=10,
        channels=defaults.get("channels", [32, 64, 128, 256]),
        blocks_per_stage=defaults.get("blocks_per_stage", [2, 2, 2, 2]),
    )
    _, md = summarize_resnet(preview_model)
    print("\nResNet-64 Architecture Summary:\n" + md + "\n")

    records: List[Dict[str, Any]] = []
    for t in selected:
        merged = {**defaults, **t}
        if args.max_steps_override is not None:
            merged["max_steps"] = int(args.max_steps_override)
        run_name = str(t["name"])
        rec = train_single_trial(
            run_name=run_name,
            trial_cfg=merged,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            runs_dir=args.runs_dir,
            curves_dir=args.curves_dir,
            ckpt_dir=args.ckpt_dir,
            member=member,
            resume=args.resume,
            force=args.force,
            save_every=args.save_every,
            repo_dir=Path.cwd(),
            checkpoints_csv=args.checkpoints_csv,
            cloud_url_prefix=args.cloud_url_prefix,
        )
        records.append(rec)

    if records:
        write_trials_summary_csv(records, args.trials_csv)
        completed = [r for r in records if r.get("status") == "completed" and r.get("val_f1") is not None]
        if completed:
            best = max(completed, key=lambda r: float(r["val_f1"]))
            print(
                f"\nBest trial by VAL macro-F1: {best['run']} "
                f"(val_acc={best['val_acc']:.4f}, val_f1={best['val_f1']:.4f}, "
                f"sha256={best.get('checkpoint_sha256')})"
            )


if __name__ == "__main__":
    main()
