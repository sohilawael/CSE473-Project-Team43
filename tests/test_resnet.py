"""Unit tests for ResNet-64 architecture, Milestone 1 parity, checkpoint resume, and evaluation."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

from src.data import M1_BATCH_SIZE, M1_EVAL_EVERY, M1_MAX_STEPS, M1_PATIENCE, augment, compute_train_stats
from src.eval_checkpoint import evaluate_checkpoint
from src.models import BasicBlock, ResNet64, count_parameters, summarize_resnet
from src.train_resnet import train_single_trial
from src.utils.run_utils import load_yaml_config, sha256_file, verify_checkpoint_sha256

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_resnet64_output_shape_and_param_count():
    model = ResNet64(num_classes=10)
    x = torch.rand(4, 3, 64, 64)
    logits = model(x)
    assert logits.shape == (4, 10)
    assert torch.isfinite(logits).all()

    total = count_parameters(model, trainable_only=False)
    trainable = count_parameters(model, trainable_only=True)
    assert total == trainable == 2_797_610


def test_basic_block_skip_connections():
    id_block = BasicBlock(32, 32, stride=1)
    assert isinstance(id_block.shortcut, nn.Identity)
    y_id = id_block(torch.randn(2, 32, 64, 64))
    assert y_id.shape == (2, 32, 64, 64)

    proj_block = BasicBlock(32, 64, stride=2)
    assert isinstance(proj_block.shortcut, nn.Sequential)
    assert isinstance(proj_block.shortcut[0], nn.Conv2d)
    assert proj_block.shortcut[0].kernel_size == (1, 1)
    assert proj_block.shortcut[0].stride == (2, 2)
    y_proj = proj_block(torch.randn(2, 32, 64, 64))
    assert y_proj.shape == (2, 64, 32, 32)


def test_resnet64_determinism_and_gradient_flow():
    torch.manual_seed(42)
    m1 = ResNet64(num_classes=10)
    torch.manual_seed(42)
    m2 = ResNet64(num_classes=10)

    x = torch.rand(3, 3, 64, 64)
    m1.eval()
    m2.eval()
    assert torch.allclose(m1(x), m2(x))

    m1.train()
    y = torch.tensor([0, 4, 9], dtype=torch.long)
    loss = nn.functional.cross_entropy(m1(x), y)
    loss.backward()
    for name, param in m1.named_parameters():
        assert param.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient on {name}"


def test_resnet64_summary_shapes_and_param_sum():
    model = ResNet64(num_classes=10)
    rows, md = summarize_resnet(model)
    outputs = [r["output_shape"] for r in rows]
    assert "32x64x64" in outputs
    assert "64x32x32" in outputs
    assert "128x16x16" in outputs
    assert "256x8x8" in outputs
    assert "256" in outputs
    assert outputs[-1] == "10"

    summed = sum(int(r["params"]) for r in rows)
    assert summed == count_parameters(model, trainable_only=False)
    assert "2,797,610" in md


def test_m1_augment_and_train_stats():
    torch.manual_seed(0)
    np.random.seed(0)
    x = torch.rand(8, 3, 64, 64)
    aug = augment(x)
    assert aug.shape == (8, 3, 64, 64)
    assert float(aug.min()) >= 0.0 and float(aug.max()) <= 1.0

    mean, std = compute_train_stats(x)
    assert len(mean) == 3 and len(std) == 3
    assert all(0.0 <= m <= 1.0 for m in mean)
    assert all(s > 0.0 for s in std)


def test_resnet64_config_respects_budget_and_m1_parity():
    cfg_path = REPO_ROOT / "configs" / "resnet64.yaml"
    assert cfg_path.exists()
    try:
        cfg = load_yaml_config(cfg_path)
    except ImportError:
        pytest.skip("PyYAML not installed in test environment")

    defaults = cfg["defaults"]
    trials = cfg["trials"]
    assert 1 <= len(trials) <= 4
    assert defaults["max_steps"] == M1_MAX_STEPS == 6000
    assert defaults["batch_size"] == M1_BATCH_SIZE == 128
    assert defaults["eval_every"] == M1_EVAL_EVERY == 100
    assert defaults["patience"] == M1_PATIENCE == 10
    assert defaults["use_10pct"] is False
    names = [t["name"] for t in trials]
    assert len(names) == len(set(names)), "Duplicate trial names in configs/resnet64.yaml"


def test_train_resume_logging_sha256_and_eval(tmp_path):
    # Tiny synthetic dataset for fast CPU end-to-end verification
    rng = np.random.default_rng(0)
    n_tr, n_va, n_te = 20, 10, 10
    total = n_tr + n_va + n_te
    images = rng.integers(0, 256, size=(total, 64, 64, 3), dtype=np.uint8)
    labels = np.array([i % 10 for i in range(total)], dtype=np.int64)
    split = np.array([0] * n_tr + [1] * n_va + [2] * n_te, dtype=np.int8)

    npz_path = tmp_path / "subset_64.npz"
    np.savez_compressed(npz_path, images=images, labels=labels, split=split)
    splits_dir = tmp_path / "splits"
    splits_dir.mkdir()
    np.save(splits_dir / "train_idx.npy", np.where(split == 0)[0])
    np.save(splits_dir / "val_idx.npy", np.where(split == 1)[0])
    np.save(splits_dir / "test_idx.npy", np.where(split == 2)[0])

    X_tr = torch.from_numpy(images[:n_tr]).permute(0, 3, 1, 2).float() / 255.0
    y_tr = torch.from_numpy(labels[:n_tr])
    X_va = torch.from_numpy(images[n_tr : n_tr + n_va]).permute(0, 3, 1, 2).float() / 255.0
    y_va = torch.from_numpy(labels[n_tr : n_tr + n_va])

    runs_dir = tmp_path / "runs"
    curves_dir = tmp_path / "curves"
    ckpt_dir = tmp_path / "ckpts"
    ckpts_csv = tmp_path / "checkpoints.csv"
    cpu = torch.device("cpu")

    # Session 1: train 2 steps
    cfg_s1 = {
        "arch": "resnet64",
        "channels": [8, 16, 32, 64],  # small width only to keep unit test instant on CPU
        "blocks_per_stage": [1, 1, 1, 1],
        "batch_size": 4,
        "max_steps": 2,
        "eval_every": 1,
        "patience": 5,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "optimizer": "AdamW",
        "scheduler": "cosine",
        "seed": 0,
    }
    rec1 = train_single_trial(
        run_name="smoke_resnet",
        trial_cfg=cfg_s1,
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_va,
        y_val=y_va,
        runs_dir=runs_dir,
        curves_dir=curves_dir,
        ckpt_dir=ckpt_dir,
        member="Tester",
        device=cpu,
        resume=False,
        save_every=1,
        checkpoints_csv=ckpts_csv,
    )
    assert rec1["status"] == "completed"
    assert rec1["steps"] == 2
    assert rec1["test_acc"] is None and rec1["test_f1"] is None
    assert (curves_dir / "smoke_resnet.csv").exists()

    # Simulate resuming an unfinished run by marking JSON status='running' and extending max_steps to 4
    run_json = runs_dir / "smoke_resnet.json"
    j = json.loads(run_json.read_text(encoding="utf-8"))
    j["status"] = "running"
    run_json.write_text(json.dumps(j), encoding="utf-8")

    cfg_s2 = dict(cfg_s1, max_steps=4)
    rec2 = train_single_trial(
        run_name="smoke_resnet",
        trial_cfg=cfg_s2,
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_va,
        y_val=y_va,
        runs_dir=runs_dir,
        curves_dir=curves_dir,
        ckpt_dir=ckpt_dir,
        member="Tester",
        device=cpu,
        resume=True,
        save_every=1,
        checkpoints_csv=ckpts_csv,
    )
    assert rec2["status"] == "completed"
    assert rec2["steps"] == 4
    assert rec2["sessions"] == 2
    assert len(rec2["history"]) == 4

    best_ckpt = ckpt_dir / "smoke_resnet_best.pt"
    assert verify_checkpoint_sha256(best_ckpt, rec2["checkpoint_sha256"])

    # Verify unified eval_checkpoint on VAL and once on TEST
    val_res = evaluate_checkpoint(
        checkpoint_path=best_ckpt,
        npz_path=npz_path,
        splits_dir=splits_dir,
        split="val",
        checkpoints_csv=ckpts_csv,
        device=cpu,
    )
    assert val_res["sha256_verified"] is True
    assert val_res["acc"] == rec2["val_acc"]
    assert val_res["f1"] == rec2["val_f1"]

    # Bad SHA-256 must raise ValueError
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        evaluate_checkpoint(
            checkpoint_path=best_ckpt,
            npz_path=npz_path,
            splits_dir=splits_dir,
            split="val",
            expected_sha256="0" * 64,
            device=cpu,
        )

    # Single TEST evaluation updates JSON and checkpoints.csv, and guards against re-evaluation
    test_res = evaluate_checkpoint(
        checkpoint_path=best_ckpt,
        npz_path=npz_path,
        splits_dir=splits_dir,
        split="test",
        checkpoints_csv=ckpts_csv,
        device=cpu,
        update_run_json=run_json,
        update_checkpoints_csv=True,
    )
    assert test_res["sha256_verified"] is True
    updated = json.loads(run_json.read_text(encoding="utf-8"))
    assert updated["test_acc"] == test_res["acc"]
    assert updated["test_f1"] == test_res["f1"]

    with pytest.raises(RuntimeError, match="already contains TEST metrics"):
        evaluate_checkpoint(
            checkpoint_path=best_ckpt,
            npz_path=npz_path,
            splits_dir=splits_dir,
            split="test",
            checkpoints_csv=ckpts_csv,
            device=cpu,
            update_run_json=run_json,
        )

    # Check CSV row has SHA-256 and TEST scores
    with open(ckpts_csv, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["sha256"] == sha256_file(best_ckpt)
    assert float(rows[0]["test_f1"]) == test_res["f1"]


def test_failed_run_writes_json_record(tmp_path):
    X_tr = torch.full((8, 3, 64, 64), float("nan"))  # forces non-finite loss failure
    y_tr = torch.zeros(8, dtype=torch.long)
    X_va = torch.rand(4, 3, 64, 64)
    y_va = torch.zeros(4, dtype=torch.long)

    cfg = {
        "arch": "resnet64",
        "channels": [8, 16, 32, 64],
        "blocks_per_stage": [1, 1, 1, 1],
        "normalize_input": False,
        "batch_size": 4,
        "max_steps": 2,
        "eval_every": 1,
        "patience": 5,
    }
    with pytest.raises(RuntimeError, match="Non-finite training loss"):
        train_single_trial(
            run_name="failing_run",
            trial_cfg=cfg,
            X_train=X_tr,
            y_train=y_tr,
            X_val=X_va,
            y_val=y_va,
            runs_dir=tmp_path / "runs",
            curves_dir=tmp_path / "curves",
            ckpt_dir=tmp_path / "ckpts",
            member="Tester",
            device=torch.device("cpu"),
            resume=False,
        )
    rec = json.loads((tmp_path / "runs" / "failing_run.json").read_text(encoding="utf-8"))
    assert rec["status"] == "failed"
    assert "Non-finite training loss" in rec["error"]
