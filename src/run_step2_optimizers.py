"""CSE473 Milestone 2 (Step 2: Five Optimisers Study) on Selected Classifier (ResNet-64).

Implements the full Step 2 protocol from Milestone 2 Slides Brief (Slides 15–19 & Table 2.2):
  1. Verifies from-scratch AdamW (`AdamWScratch`) step-by-step against `torch.optim.AdamW`
     and writes `results/adamw_verification.json`.
  2. Runs 5 optimisers (SGD+Nesterov, RMSprop, Adam, NAdam, AdamW) x 3 evenly log-spaced LRs
     = 15 runs at seed=0 using exact PyTorch library defaults (explicitly recorded).
  3. Computes `steps_to_90pct_best_val_acc` for every run.
  4. Repeats the single best (optimizer, lr) setting with 2 further seeds (seeds 1 and 2;
     3 seeds total) and computes mean ± std.
  5. Evaluates the best seed run ONCE on TEST (SHA-256 verified) when `--eval-best-test` is set.

Every run (including failed runs) writes a JSON record to `results/runs/step2_*.json`,
curve CSV to `results/curves/step2_*.csv`, and SHA-256 checkpoint entry to `results/checkpoints.csv`.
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
from src.eval_checkpoint import evaluate_checkpoint
from src.models import build_model, count_parameters
from src.optimizers.adamw_scratch import verify_adamw_against_pytorch
from src.train_resnet import _set_seeds, build_scheduler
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


def compute_steps_to_90pct_best_val_acc(history: List[Dict[str, Any]]) -> Optional[int]:
    """Return the first eval step reaching >= 90% of the run's own maximum VAL accuracy."""
    if not history:
        return None
    val_accs = [float(h["val_acc"]) for h in history if h.get("val_acc") is not None]
    if not val_accs:
        return None
    best_acc = max(val_accs)
    threshold = 0.90 * best_acc
    for h in history:
        if h.get("val_acc") is not None and float(h["val_acc"]) >= threshold:
            return int(h["step"])
    return None


def build_step2_optimizer(
    opt_key: str,
    params: Any,
    lr: float,
    opt_kwargs: Dict[str, Any],
) -> torch.optim.Optimizer:
    """Build one of the 5 Brief Step 2 optimisers using exact PyTorch library defaults."""
    key = opt_key.lower().strip()
    kw = dict(opt_kwargs or {})
    if "betas" in kw and isinstance(kw["betas"], list):
        kw["betas"] = tuple(float(b) for b in kw["betas"])

    if key == "sgd_nesterov":
        return torch.optim.SGD(params, lr=lr, **kw)
    if key == "rmsprop":
        return torch.optim.RMSprop(params, lr=lr, **kw)
    if key == "adam":
        return torch.optim.Adam(params, lr=lr, **kw)
    if key == "nadam":
        return torch.optim.NAdam(params, lr=lr, **kw)
    if key == "adamw":
        return torch.optim.AdamW(params, lr=lr, **kw)
    raise ValueError(f"Unsupported Step 2 optimizer key: {opt_key}")


def train_step2_run(
    run_name: str,
    opt_spec: Dict[str, Any],
    lr: float,
    lr_label: str,
    seed: int,
    stage: str,
    defaults: Dict[str, Any],
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_val: torch.Tensor,
    y_val: torch.Tensor,
    runs_dir: Path,
    curves_dir: Path,
    ckpt_dir: Path,
    member: str,
    device: torch.device,
    resume: bool = True,
    force: bool = False,
    save_every: int = 500,
    checkpoints_csv: Optional[Path] = None,
) -> Dict[str, Any]:
    """Train a single Step 2 optimizer run with full resumability and JSON/CSV logging."""
    runs_dir.mkdir(parents=True, exist_ok=True)
    curves_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    run_json_path = runs_dir / f"{run_name}.json"
    curves_csv_path = curves_dir / f"{run_name}.csv"
    last_ckpt_path = ckpt_dir / f"{run_name}_last.pt"
    best_ckpt_path = ckpt_dir / f"{run_name}_best.pt"

    if resume and not force and run_json_path.exists() and best_ckpt_path.exists():
        try:
            existing = json.loads(run_json_path.read_text(encoding="utf-8"))
            if existing.get("status") == "completed":
                # Ensure steps_to_90pct_best_val_acc is populated on older records
                if existing.get("steps_to_90pct_best_val_acc") is None and existing.get("history"):
                    existing["steps_to_90pct_best_val_acc"] = compute_steps_to_90pct_best_val_acc(
                        existing["history"]
                    )
                    save_json_atomic(run_json_path, existing)
                print(
                    f"[SKIP] {run_name} already completed "
                    f"(val_acc={existing.get('val_acc')}, val_f1={existing.get('val_f1')}, "
                    f"s90={existing.get('steps_to_90pct_best_val_acc')})."
                )
                return existing
        except Exception:
            pass

    arch = str(defaults.get("arch", "resnet64"))
    batch_size = int(defaults.get("batch_size", M1_BATCH_SIZE))
    max_steps = int(defaults.get("max_steps", M1_MAX_STEPS))
    eval_every = int(defaults.get("eval_every", M1_EVAL_EVERY))
    patience = int(defaults.get("patience", M1_PATIENCE))
    scheduler_name = str(defaults.get("scheduler", "cosine"))
    min_lr = float(defaults.get("min_lr", 1e-6))
    dropout = float(defaults.get("dropout", 0.0))
    channels = list(defaults.get("channels", [32, 64, 128, 256]))
    blocks_per_stage = list(defaults.get("blocks_per_stage", [2, 2, 2, 2]))
    normalize_input = bool(defaults.get("normalize_input", True))

    opt_key = str(opt_spec["key"])
    opt_display = str(opt_spec["display_name"])
    opt_class = str(opt_spec["pytorch_class"])
    opt_kwargs = dict(opt_spec.get("kwargs", {}))

    _set_seeds(seed)
    commit_hash = get_git_commit()
    gpu_name = get_gpu_name(device)

    if normalize_input:
        train_mean, train_std = compute_train_stats(X_train)
    else:
        train_mean, train_std = (0.0, 0.0, 0.0), (1.0, 1.0, 1.0)

    model_kwargs: Dict[str, Any] = {
        "num_classes": 10,
        "channels": channels,
        "blocks_per_stage": blocks_per_stage,
        "dropout": dropout,
        "input_mean": train_mean,
        "input_std": train_std,
    }
    model = build_model(arch, **model_kwargs).to(device)
    n_params = count_parameters(model, trainable_only=False)
    n_trainable = count_parameters(model, trainable_only=True)

    optimizer = build_step2_optimizer(opt_key, model.parameters(), lr=lr, opt_kwargs=opt_kwargs)
    scheduler = build_scheduler(scheduler_name, optimizer, max_steps=max_steps, min_lr=min_lr)

    batch_gen = torch.Generator()
    batch_gen.manual_seed(seed + 1000)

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
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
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
            f"(best_f1={best_f1:.4f} @ {best_step})"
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
        s90 = compute_steps_to_90pct_best_val_acc(history)
        max_val_acc = max((float(h["val_acc"]) for h in history), default=val_acc_now)
        return {
            "run": run_name,
            "stage": stage,
            "status": status,
            "member": member,
            "commit": commit_hash,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "gpu": gpu_name,
            "arch": arch,
            "optimizer_key": opt_key,
            "optimizer_display": opt_display,
            "pytorch_class": opt_class,
            "lr": lr,
            "lr_label": lr_label,
            "optimizer_kwargs": opt_kwargs,
            "seed": seed,
            "n_train": int(len(X_train)),
            "n_val": int(len(X_val)),
            "augmentation": M1_AUGMENTATION_DESC,
            "steps": int(step_now),
            "best_step": int(best_step),
            "epochs_equiv": round(step_now / steps_per_epoch, 2),
            "params": int(n_params),
            "trainable_params": int(n_trainable),
            "val_acc": round(float(val_acc_now), 4) if val_acc_now is not None else None,
            "val_f1": round(float(val_f1_now), 4) if val_f1_now is not None else None,
            "max_val_acc": round(float(max_val_acc), 4) if max_val_acc is not None else None,
            "steps_to_90pct_best_val_acc": s90,
            "test_acc": None,
            "test_f1": None,
            "train_time_s": round(float(accumulated_train_time_s), 1),
            "infer_ms_per_img": round(float(infer_ms), 4) if infer_ms is not None else None,
            "peak_gpu_mem_MB": round(float(peak_gpu_mem_mb), 1),
            "sessions": int(sessions_count),
            "checkpoint_file": best_ckpt_path.name if best_ckpt_path.exists() else None,
            "checkpoint_sha256": ckpt_sha,
            "hyperparameters": {
                "optimizer": opt_display,
                "optimizer_key": opt_key,
                "pytorch_class": opt_class,
                "lr": lr,
                "lr_label": lr_label,
                "optimizer_kwargs": opt_kwargs,
                "scheduler": scheduler_name,
                "min_lr": min_lr,
                "batch_size": batch_size,
                "max_steps": max_steps,
                "eval_every": eval_every,
                "patience": patience,
                "dropout": dropout,
                "normalize_input": normalize_input,
                "channels": channels,
                "blocks_per_stage": blocks_per_stage,
            },
            "error": error_msg,
            "history": history,
        }

    def _save_resume_ckpt(step_now: int) -> None:
        payload = {
            "arch": arch,
            "model_kwargs": model_kwargs,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
            "step": int(step_now),
            "best_f1": float(best_f1),
            "best_acc": float(best_acc),
            "best_step": int(best_step),
            "bad_evals": int(bad_evals),
            "train_time_s": float(accumulated_train_time_s),
            "peak_gpu_mem_MB": float(peak_gpu_mem_mb),
            "sessions": int(sessions_count),
            "history": history,
            "rng_state": capture_rng_state(batch_gen),
            "run_name": run_name,
            "member": member,
        }
        save_torch_atomic(last_ckpt_path, payload)

    def _save_best_ckpt(step_now: int, val_acc_now: float, val_f1_now: float) -> None:
        payload = {
            "arch": arch,
            "model_kwargs": model_kwargs,
            "model_state_dict": model.state_dict(),
            "step": int(step_now),
            "val_acc": float(val_acc_now),
            "val_f1": float(val_f1_now),
            "params": int(n_params),
            "run_name": run_name,
            "member": member,
            "seed": seed,
            "optimizer_key": opt_key,
            "optimizer_display": opt_display,
            "lr": lr,
        }
        save_torch_atomic(best_ckpt_path, payload)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    session_t0 = time.perf_counter()
    running_loss_sum = 0.0
    running_correct = 0
    running_samples = 0
    current_step = start_step

    try:
        for step in range(start_step + 1, max_steps + 1):
            current_step = step
            model.train()
            idx = torch.randint(0, len(X_train), (batch_size,), generator=batch_gen)
            xb = augment(X_train[idx]).to(device, non_blocking=True)
            yb = y_train[idx].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss ({loss.item()}) at step {step}")
            loss.backward()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            running_loss_sum += float(loss.item()) * len(yb)
            running_correct += int((logits.detach().argmax(dim=1) == yb).sum().item())
            running_samples += len(yb)

            if device.type == "cuda":
                mem_now = torch.cuda.max_memory_allocated(device) / 1e6
                peak_gpu_mem_mb = max(peak_gpu_mem_mb, mem_now)

            if step % eval_every == 0 or step == max_steps:
                train_loss_avg = running_loss_sum / max(running_samples, 1)
                train_acc_avg = running_correct / max(running_samples, 1)
                running_loss_sum = 0.0
                running_correct = 0
                running_samples = 0

                val_res = evaluate_model(model, X_val, y_val, device=device, batch_size=256)
                val_acc = float(val_res["acc"])
                val_f1 = float(val_res["f1"])
                val_loss = float(val_res["loss"])
                lr_now = float(optimizer.param_groups[0]["lr"])

                history.append(
                    {
                        "step": int(step),
                        "epoch": round(step / steps_per_epoch, 3),
                        "lr": float(f"{lr_now:.6g}"),
                        "train_loss": round(train_loss_avg, 5),
                        "train_acc": round(train_acc_avg, 4),
                        "val_loss": round(val_loss, 5),
                        "val_acc": round(val_acc, 4),
                        "val_f1": round(val_f1, 4),
                    }
                )

                if val_f1 > best_f1:
                    best_f1 = val_f1
                    best_acc = val_acc
                    best_step = step
                    bad_evals = 0
                    _save_best_ckpt(step, best_acc, best_f1)
                else:
                    bad_evals += 1

                accumulated_train_time_s += time.perf_counter() - session_t0
                session_t0 = time.perf_counter()

                if step % (eval_every * 5) == 0 or step == max_steps or bad_evals >= patience:
                    print(
                        f"[{run_name}] step {step:4d}/{max_steps} | "
                        f"tr_loss={train_loss_avg:.4f} tr_acc={train_acc_avg:.4f} | "
                        f"val_acc={val_acc:.4f} val_f1={val_f1:.4f} "
                        f"(best={best_f1:.4f}@{best_step}) | bad={bad_evals}/{patience}"
                    )

                save_curves_csv(curves_csv_path, history)
                save_json_atomic(
                    run_json_path,
                    _build_record("running", step, best_acc, best_f1),
                )

                if save_every > 0 and step % save_every == 0:
                    _save_resume_ckpt(step)

                if bad_evals >= patience:
                    print(f"[{run_name}] Early stopping at step {step} (best_f1={best_f1:.4f}@{best_step}).")
                    break

        accumulated_train_time_s += time.perf_counter() - session_t0
        _save_resume_ckpt(current_step)

        if not best_ckpt_path.exists():
            _save_best_ckpt(current_step, best_acc, best_f1)
        best_payload = torch.load(best_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(best_payload["model_state_dict"])
        infer_ms = float(evaluate_model(model, X_val, y_val, device=device, batch_size=256, measure_inference=True)['infer_ms_per_img'])
        ckpt_sha = sha256_file(best_ckpt_path)

        final_rec = _build_record(
            status="completed",
            step_now=current_step,
            val_acc_now=best_acc,
            val_f1_now=best_f1,
            infer_ms=infer_ms,
            ckpt_sha=ckpt_sha,
        )
        save_json_atomic(run_json_path, final_rec)
        save_curves_csv(curves_csv_path, history)

        if checkpoints_csv is not None:
            register_checkpoint(
                checkpoints_csv,
                {
                    "model": f"ResNet-64 ({opt_display}, lr={lr_label}, seed={seed})",
                    "run": run_name,
                    "arch": arch,
                    "val_acc": final_rec["val_acc"],
                    "val_f1": final_rec["val_f1"],
                    "test_acc": "",
                    "test_f1": "",
                    "params": n_params,
                    "sha256": ckpt_sha,
                    "checkpoint_file": best_ckpt_path.name,
                    "cloud_url": "",
                    "notes": f"step2 {stage}, best_step={best_step}, s90={final_rec['steps_to_90pct_best_val_acc']}",
                },
            )

        print(
            f"[DONE] {run_name} | val_acc={best_acc:.4f} | val_f1={best_f1:.4f} | "
            f"s90={final_rec['steps_to_90pct_best_val_acc']} | time={accumulated_train_time_s:.1f}s | "
            f"peak_mem={peak_gpu_mem_mb:.1f} MB"
        )
        return final_rec

    except KeyboardInterrupt:
        accumulated_train_time_s += time.perf_counter() - session_t0
        _save_resume_ckpt(current_step)
        rec = _build_record(
            status="interrupted",
            step_now=current_step,
            val_acc_now=best_acc if best_f1 >= 0 else None,
            val_f1_now=best_f1 if best_f1 >= 0 else None,
            error_msg="KeyboardInterrupt",
        )
        save_json_atomic(run_json_path, rec)
        save_curves_csv(curves_csv_path, history)
        raise

    except Exception as exc:
        accumulated_train_time_s += time.perf_counter() - session_t0
        err_str = f"{type(exc).__name__}: {exc}"
        rec = _build_record(
            status="failed",
            step_now=current_step,
            val_acc_now=best_acc if best_f1 >= 0 else None,
            val_f1_now=best_f1 if best_f1 >= 0 else None,
            error_msg=err_str,
        )
        rec["traceback"] = traceback.format_exc()
        save_json_atomic(run_json_path, rec)
        if history:
            save_curves_csv(curves_csv_path, history)
        print(f"[FAILED] {run_name}: {err_str} (logged to {run_json_path})")
        return rec


def write_grid_csv(records: List[Dict[str, Any]], out_csv: Path) -> None:
    cols = [
        "run",
        "stage",
        "status",
        "optimizer_key",
        "optimizer_display",
        "pytorch_class",
        "lr",
        "lr_label",
        "seed",
        "steps",
        "best_step",
        "val_acc",
        "val_f1",
        "max_val_acc",
        "steps_to_90pct_best_val_acc",
        "test_acc",
        "test_f1",
        "train_time_s",
        "infer_ms_per_img",
        "peak_gpu_mem_MB",
        "gpu",
        "checkpoint_sha256",
    ]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in records:
            w.writerow({c: r.get(c) for c in cols})


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Run Step 2 Five Optimisers study on ResNet-64.")
    ap.add_argument("--config", type=Path, default=Path("configs/step2_optimizers.yaml"))
    ap.add_argument("--npz", type=Path, required=True)
    ap.add_argument("--copy-to-local", type=Path, default=None)
    ap.add_argument("--splits-dir", type=Path, default=Path("data/splits"))
    ap.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    ap.add_argument("--curves-dir", type=Path, default=Path("results/curves"))
    ap.add_argument("--ckpt-dir", type=Path, default=Path("checkpoints/step2_optimizers"))
    ap.add_argument("--checkpoints-csv", type=Path, default=Path("results/checkpoints.csv"))
    ap.add_argument("--grid-csv", type=Path, default=Path("results/step2_optimizer_grid.csv"))
    ap.add_argument("--seeds-json", type=Path, default=Path("results/step2_best_3seeds.json"))
    ap.add_argument("--table-2-2-csv", type=Path, default=Path("results/table_2_2_optimizers.csv"))
    ap.add_argument("--adamw-verify-json", type=Path, default=Path("results/adamw_verification.json"))
    ap.add_argument("--member", type=str, default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--run-extra-seeds", action="store_true", help="Run 2 extra seeds on best setting.")
    ap.add_argument("--eval-best-test", action="store_true", help="Evaluate best seed ONCE on TEST.")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    defaults = dict(cfg.get("defaults", {}))
    optimizers = list(cfg.get("optimizers", []))
    member = args.member or str(cfg.get("member", "Youssef Ahmed"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Step-by-step from-scratch AdamW verification against torch.optim.AdamW
    print("=== Step 2.0: Verifying From-Scratch AdamW vs torch.optim.AdamW ===")
    ver = verify_adamw_against_pytorch(num_steps=10, lr=1e-3, weight_decay=1e-2)
    save_json_atomic(args.adamw_verify_json, ver)
    print(
        f"AdamWScratch verified={ver['verified']} | "
        f"max_diff_f32={ver['max_param_abs_diff_float32']:.3e} | "
        f"max_diff_f64={ver['max_param_abs_diff_float64']:.3e}"
    )

    # 2. Load TRAIN + VAL splits into RAM (TEST stays locked out during grid + seeds)
    data = load_dataset_splits(
        npz_path=args.npz,
        splits_dir=args.splits_dir,
        include_test=False,
        use_10pct=False,
        copy_to_local=args.copy_to_local,
    )
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    print(f"Loaded RAM tensors: TRAIN={tuple(X_train.shape)}, VAL={tuple(X_val.shape)} (TEST locked)")

    # 3. Run 5 optimizers x 3 log-spaced LRs = 15 runs at seed=0
    base_seed = int(defaults.get("seed", 0))
    grid_records: List[Dict[str, Any]] = []
    opt_by_key = {str(o["key"]): o for o in optimizers}

    print(f"\n=== Step 2.1: Running 5 Optimisers x 3 Log-Spaced LRs (15 runs, seed={base_seed}) ===")
    for opt_spec in optimizers:
        opt_key = str(opt_spec["key"])
        for lr, lr_label in zip(opt_spec["lrs"], opt_spec["lr_labels"]):
            safe_lr = str(lr_label).replace(".", "p")
            run_name = f"step2_{opt_key}_lr{safe_lr}_s{base_seed}"
            rec = train_step2_run(
                run_name=run_name,
                opt_spec=opt_spec,
                lr=float(lr),
                lr_label=str(lr_label),
                seed=base_seed,
                stage="step2_grid",
                defaults=defaults,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                runs_dir=args.runs_dir,
                curves_dir=args.curves_dir,
                ckpt_dir=args.ckpt_dir,
                member=member,
                device=device,
                resume=args.resume,
                force=args.force,
                save_every=args.save_every,
                checkpoints_csv=args.checkpoints_csv,
            )
            grid_records.append(rec)
            write_grid_csv(grid_records, args.grid_csv)

    # 4. Identify best setting per optimizer and best overall setting by VAL macro-F1
    completed_grid = [r for r in grid_records if r.get("status") == "completed" and r.get("val_f1") is not None]
    if not completed_grid:
        raise RuntimeError("No completed Step 2 grid runs found!")

    best_overall = max(completed_grid, key=lambda r: (float(r["val_f1"]), float(r.get("val_acc") or 0.0)))
    print(
        f"\n>>> Best overall Step 2 setting (by VAL macro-F1): "
        f"{best_overall['optimizer_display']} @ lr={best_overall['lr_label']} "
        f"(val_acc={best_overall['val_acc']}, val_f1={best_overall['val_f1']}, "
        f"s90={best_overall['steps_to_90pct_best_val_acc']})"
    )

    seed_records: List[Dict[str, Any]] = [best_overall]
    if args.run_extra_seeds:
        extra_seeds = [int(s) for s in defaults.get("extra_seeds", [1, 2])]
        win_opt = opt_by_key[str(best_overall["optimizer_key"])]
        win_lr = float(best_overall["lr"])
        win_lr_label = str(best_overall["lr_label"])
        safe_lr = win_lr_label.replace(".", "p")
        print(f"\n=== Step 2.2: Repeating Winner with Extra Seeds {extra_seeds} ===")
        for s in extra_seeds:
            run_name = f"step2_{win_opt['key']}_lr{safe_lr}_s{s}"
            rec = train_step2_run(
                run_name=run_name,
                opt_spec=win_opt,
                lr=win_lr,
                lr_label=win_lr_label,
                seed=s,
                stage="step2_extra_seed",
                defaults=defaults,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
                runs_dir=args.runs_dir,
                curves_dir=args.curves_dir,
                ckpt_dir=args.ckpt_dir,
                member=member,
                device=device,
                resume=args.resume,
                force=args.force,
                save_every=args.save_every,
                checkpoints_csv=args.checkpoints_csv,
            )
            seed_records.append(rec)

    completed_seeds = [r for r in seed_records if r.get("status") == "completed" and r.get("val_f1") is not None]
    best_seed_rec = max(completed_seeds, key=lambda r: (float(r["val_f1"]), float(r.get("val_acc") or 0.0)))

    val_accs = [float(r["val_acc"]) for r in completed_seeds]
    val_f1s = [float(r["val_f1"]) for r in completed_seeds]
    s90s = [float(r["steps_to_90pct_best_val_acc"]) for r in completed_seeds if r.get("steps_to_90pct_best_val_acc") is not None]

    # 5. Single final TEST evaluation on the single best seed (the best classifier)
    test_eval_res: Optional[Dict[str, Any]] = None
    best_run_json_path = args.runs_dir / f"{best_seed_rec['run']}.json"
    best_ckpt_path = args.ckpt_dir / f"{best_seed_rec['run']}_best.pt"

    if args.eval_best_test:
        # Check if already evaluated on TEST to stay idempotent on reruns
        loaded_best = json.loads(best_run_json_path.read_text(encoding="utf-8"))
        if loaded_best.get("test_acc") is not None and loaded_best.get("test_f1") is not None:
            print(
                f"[SKIP TEST] {best_seed_rec['run']} already has TEST metrics "
                f"(test_acc={loaded_best['test_acc']}, test_f1={loaded_best['test_f1']})."
            )
            best_seed_rec = loaded_best
        else:
            print(f"\n=== Step 2.3: SINGLE FINAL TEST Evaluation on Best Seed ({best_seed_rec['run']}) ===")
            npz_for_eval = args.copy_to_local if (args.copy_to_local and args.copy_to_local.exists()) else args.npz
            test_eval_res = evaluate_checkpoint(
                checkpoint_path=best_ckpt_path,
                npz_path=npz_for_eval,
                splits_dir=args.splits_dir,
                split="test",
                checkpoints_csv=args.checkpoints_csv,
                device=device,
                update_run_json=best_run_json_path,
                update_checkpoints_csv=True,
            )
            best_seed_rec = json.loads(best_run_json_path.read_text(encoding="utf-8"))
            print(
                f"[TEST DONE] {best_seed_rec['run']} | "
                f"test_acc={best_seed_rec['test_acc']} | test_f1={best_seed_rec['test_f1']} | "
                f"sha256_verified={test_eval_res['sha256_verified']}"
            )
            # Refresh in seed_records and grid_records
            seed_records = [best_seed_rec if r["run"] == best_seed_rec["run"] else r for r in seed_records]
            grid_records = [best_seed_rec if r["run"] == best_seed_rec["run"] else r for r in grid_records]

    # Save 3-seed summary JSON
    summary_3seeds = {
        "winning_optimizer_key": best_overall["optimizer_key"],
        "winning_optimizer_display": best_overall["optimizer_display"],
        "winning_lr": best_overall["lr"],
        "winning_lr_label": best_overall["lr_label"],
        "n_seeds": len(completed_seeds),
        "seeds": [int(r["seed"]) for r in completed_seeds],
        "val_acc_mean": round(float(np.mean(val_accs)), 4),
        "val_acc_std": round(float(np.std(val_accs, ddof=1)) if len(val_accs) > 1 else 0.0, 4),
        "val_f1_mean": round(float(np.mean(val_f1s)), 4),
        "val_f1_std": round(float(np.std(val_f1s, ddof=1)) if len(val_f1s) > 1 else 0.0, 4),
        "steps_to_90pct_mean": round(float(np.mean(s90s)), 1) if s90s else None,
        "steps_to_90pct_std": round(float(np.std(s90s, ddof=1)) if len(s90s) > 1 else 0.0, 1) if s90s else None,
        "best_seed_run": best_seed_rec["run"],
        "best_seed": int(best_seed_rec["seed"]),
        "best_seed_val_acc": best_seed_rec.get("val_acc"),
        "best_seed_val_f1": best_seed_rec.get("val_f1"),
        "best_seed_test_acc": best_seed_rec.get("test_acc"),
        "best_seed_test_f1": best_seed_rec.get("test_f1"),
        "best_seed_sha256": best_seed_rec.get("checkpoint_sha256"),
        "per_seed": [
            {
                "run": r["run"],
                "seed": r["seed"],
                "val_acc": r["val_acc"],
                "val_f1": r["val_f1"],
                "steps_to_90pct_best_val_acc": r.get("steps_to_90pct_best_val_acc"),
                "best_step": r.get("best_step"),
                "train_time_s": r.get("train_time_s"),
                "test_acc": r.get("test_acc"),
                "test_f1": r.get("test_f1"),
                "checkpoint_sha256": r.get("checkpoint_sha256"),
            }
            for r in completed_seeds
        ],
    }
    save_json_atomic(args.seeds_json, summary_3seeds)

    # Save combined Table 2.2 CSV (15 grid runs + 2 extra seed runs)
    all_records = grid_records + [r for r in seed_records if r["run"] not in {g["run"] for g in grid_records}]
    write_grid_csv(grid_records, args.grid_csv)
    write_grid_csv(all_records, args.table_2_2_csv)

    print("\n=== Step 2 Summary ===")
    print(json.dumps(summary_3seeds, indent=2))


if __name__ == "__main__":
    main()
