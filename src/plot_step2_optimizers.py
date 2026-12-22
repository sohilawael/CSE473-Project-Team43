"""Plot all Step 2 (Five Optimisers) figures and export a multi-page PDF report.

Generates (per Milestone 2 Slides Brief, Slides 18, 39 Table 2.2, and Slide 40):
  1. `results/figures/step2_val_acc_vs_lr.png`       — VAL Accuracy & VAL Macro-F1 vs Learning Rate (log x-axis)
  2. `results/figures/step2_best_optimizer_curves.png` — Train/VAL loss, VAL Acc, VAL F1 curves of best LR per optimiser
  3. `results/figures/step2_convergence_speed.png`   — Steps to 90% of own best VAL acc + 3-seed stability bar chart
  4. `results/step2_optimizer_study.pdf`             — Multi-page styled PDF with Table 2.2, 3-seed summary,
                                                       from-scratch AdamW verification, and all figures.

Usage:
    python -m src.plot_step2_optimizers
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

OPT_ORDER = ["sgd_nesterov", "rmsprop", "adam", "nadam", "adamw"]
OPT_COLORS = {
    "sgd_nesterov": "#D95F02",
    "rmsprop": "#7570B3",
    "adam": "#1B9E77",
    "nadam": "#E7298A",
    "adamw": "#1F4E79",
}
OPT_MARKERS = {
    "sgd_nesterov": "s",
    "rmsprop": "^",
    "adam": "o",
    "nadam": "D",
    "adamw": "P",
}


def _load_step2_runs(runs_dir: Path) -> List[Dict[str, Any]]:
    runs: List[Dict[str, Any]] = []
    for p in sorted(runs_dir.glob("step2_*.json")):
        try:
            runs.append(json.loads(p.read_text(encoding="utf-8")))
        except Exception:
            continue
    return runs


def _best_per_optimizer(grid_runs: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    best: Dict[str, Dict[str, Any]] = {}
    for r in grid_runs:
        if r.get("status") != "completed" or r.get("val_f1") is None:
            continue
        k = str(r["optimizer_key"])
        if k not in best or (float(r["val_f1"]), float(r["val_acc"])) > (
            float(best[k]["val_f1"]),
            float(best[k]["val_acc"]),
        ):
            best[k] = r
    return best


def plot_val_vs_lr(grid_runs: List[Dict[str, Any]], out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.2), dpi=200)
    fig.patch.set_facecolor("white")

    for opt_key in OPT_ORDER:
        sub = [
            r
            for r in grid_runs
            if r.get("optimizer_key") == opt_key and r.get("status") == "completed" and r.get("val_acc") is not None
        ]
        if not sub:
            continue
        sub.sort(key=lambda r: float(r["lr"]))
        lrs = [float(r["lr"]) for r in sub]
        accs = [float(r["val_acc"]) for r in sub]
        f1s = [float(r["val_f1"]) for r in sub]
        label = str(sub[0].get("optimizer_display", opt_key))
        c = OPT_COLORS.get(opt_key, "#333333")
        m = OPT_MARKERS.get(opt_key, "o")

        axes[0].plot(lrs, accs, marker=m, linewidth=2.2, markersize=8, color=c, label=label)
        axes[1].plot(lrs, f1s, marker=m, linewidth=2.2, markersize=8, color=c, label=label)

        for x, ya, yf in zip(lrs, accs, f1s):
            axes[0].annotate(f"{ya:.3f}", (x, ya), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.8, color=c)
            axes[1].annotate(f"{yf:.3f}", (x, yf), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=7.8, color=c)

    for ax, ylabel, title in [
        (axes[0], "Best VAL Top-1 Accuracy", "VAL Accuracy vs. Learning Rate (Log Scale)"),
        (axes[1], "Best VAL Macro-F1", "VAL Macro-F1 vs. Learning Rate (Log Scale)"),
    ]:
        ax.set_xscale("log")
        ax.set_xlabel("Learning Rate (log10 scale)", fontsize=10.5, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=10.5, fontweight="bold")
        ax.set_title(title, fontsize=11.5, fontweight="bold", color="#1F4E79", pad=10)
        ax.grid(True, which="both", linestyle="--", alpha=0.35)
        ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9)

    fig.suptitle(
        "Step 2: ResNet-64 Performance Across 5 Optimisers × 3 Log-Spaced Learning Rates",
        fontsize=13,
        fontweight="bold",
        color="#0F172A",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_best_optimizer_curves(best_by_opt: Dict[str, Dict[str, Any]], out_path: Path) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2), dpi=200)
    fig.patch.set_facecolor("white")
    ax_tr_loss, ax_va_loss, ax_va_acc, ax_va_f1 = axes.flatten()

    for opt_key in OPT_ORDER:
        r = best_by_opt.get(opt_key)
        if not r or not r.get("history"):
            continue
        hist = r["history"]
        steps = [int(h["step"]) for h in hist]
        tr_loss = [float(h["train_loss"]) for h in hist]
        va_loss = [float(h["val_loss"]) for h in hist]
        va_acc = [float(h["val_acc"]) for h in hist]
        va_f1 = [float(h["val_f1"]) for h in hist]
        c = OPT_COLORS.get(opt_key, "#333333")
        lbl = f"{r['optimizer_display']} (lr={r['lr_label']}, best F1={r['val_f1']:.4f})"

        ax_tr_loss.plot(steps, tr_loss, color=c, linewidth=2.0, label=lbl)
        ax_va_loss.plot(steps, va_loss, color=c, linewidth=2.0, label=lbl)
        ax_va_acc.plot(steps, va_acc, color=c, linewidth=2.0, label=lbl)
        ax_va_f1.plot(steps, va_f1, color=c, linewidth=2.0, label=lbl)

        # Mark steps-to-90% of own best VAL acc
        s90 = r.get("steps_to_90pct_best_val_acc")
        if s90 is not None:
            pt = next((h for h in hist if int(h["step"]) == int(s90)), None)
            if pt:
                ax_va_acc.scatter([s90], [float(pt["val_acc"])], color=c, s=55, zorder=5, edgecolor="white", linewidth=1.0)

    specs = [
        (ax_tr_loss, "Training Loss", "Training Loss vs. Step"),
        (ax_va_loss, "Validation Loss", "Validation Loss vs. Step"),
        (ax_va_acc, "Validation Accuracy", "Validation Accuracy vs. Step (dots = 90% of own best)"),
        (ax_va_f1, "Validation Macro-F1", "Validation Macro-F1 vs. Step"),
    ]
    for ax, ylabel, title in specs:
        ax.set_xlabel("Training Step", fontsize=10, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=11, fontweight="bold", color="#1F4E79")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(fontsize=8.2, frameon=True, facecolor="white", edgecolor="#CBD5E1")

    fig.suptitle(
        "Step 2: Training & Validation Curves — Best Learning Rate per Optimiser (ResNet-64)",
        fontsize=13.5,
        fontweight="bold",
        color="#0F172A",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_convergence_and_seeds(
    best_by_opt: Dict[str, Dict[str, Any]],
    seeds_summary: Dict[str, Any],
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.0), dpi=200)
    fig.patch.set_facecolor("white")

    # Left: Steps to 90% of own best VAL accuracy
    labels, s90_vals, colors, f1_vals = [], [], [], []
    for k in OPT_ORDER:
        r = best_by_opt.get(k)
        if not r:
            continue
        labels.append(f"{r['optimizer_display']}\n(lr={r['lr_label']})")
        s90_vals.append(int(r.get("steps_to_90pct_best_val_acc") or 0))
        f1_vals.append(float(r.get("val_f1") or 0.0))
        colors.append(OPT_COLORS.get(k, "#1F4E79"))

    x = np.arange(len(labels))
    bars = axes[0].bar(x, s90_vals, color=colors, width=0.58, edgecolor="#1E293B", linewidth=0.7)
    for bar, val, f1 in zip(bars, s90_vals, f1_vals):
        axes[0].text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(s90_vals, default=100) * 0.025,
            f"{val} steps\n(F1={f1:.3f})",
            ha="center",
            va="bottom",
            fontsize=8.3,
            fontweight="bold",
        )
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.8)
    axes[0].set_ylabel("Steps to Reach 90% of Own Best VAL Acc", fontsize=10, fontweight="bold")
    axes[0].set_title("Convergence Speed (Best LR per Optimiser)", fontsize=11.2, fontweight="bold", color="#1F4E79")
    axes[0].set_ylim(0, max(s90_vals, default=1000) * 1.25)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    # Right: 3-Seed Stability of Winner + TEST
    per_seed = seeds_summary.get("per_seed", [])
    if per_seed:
        s_labels = [f"Seed {p['seed']}" for p in per_seed] + ["3-Seed Mean", "Best Seed\n(TEST)"]
        s_f1s = [float(p["val_f1"]) for p in per_seed] + [
            float(seeds_summary.get("val_f1_mean", 0.0)),
            float(seeds_summary.get("best_seed_test_f1") or 0.0),
        ]
        s_errs = [0.0] * len(per_seed) + [float(seeds_summary.get("val_f1_std", 0.0)), 0.0]
        bar_cols = ["#4B8BBE"] * len(per_seed) + ["#1F4E79", "#1B9E77"]
        x2 = np.arange(len(s_labels))
        bars2 = axes[1].bar(
            x2,
            s_f1s,
            yerr=s_errs,
            capsize=5,
            color=bar_cols,
            width=0.55,
            edgecolor="#1E293B",
            linewidth=0.7,
        )
        for bar, val, err in zip(bars2, s_f1s, s_errs):
            txt = f"{val:.4f}±{err:.4f}" if err > 0 else f"{val:.4f}"
            axes[1].text(
                bar.get_x() + bar.get_width() / 2.0,
                val + err + 0.012,
                txt,
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
            )
        axes[1].set_xticks(x2)
        axes[1].set_xticklabels(s_labels, fontsize=8.8)
        axes[1].set_ylim(max(0.0, min(s_f1s) - 0.10), min(1.0, max(s_f1s) + 0.08))
        axes[1].set_ylabel("Macro-F1 Score", fontsize=10, fontweight="bold")
        win_lbl = f"{seeds_summary.get('winning_optimizer_display')} @ lr={seeds_summary.get('winning_lr_label')}"
        axes[1].set_title(f"Winner 3-Seed Stability & Final TEST ({win_lbl})", fontsize=10.8, fontweight="bold", color="#1F4E79")
        axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    else:
        axes[1].axis("off")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _render_table_page(
    pdf: PdfPages,
    grid_runs: List[Dict[str, Any]],
    seeds_summary: Dict[str, Any],
    adamw_ver: Dict[str, Any],
) -> None:
    fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
    fig.patch.set_facecolor("white")

    fig.text(0.055, 0.945, "Step 2: Five Optimisers Study on ResNet-64 (Table 2.2)", fontsize=15.5, fontweight="bold", color="#2B547E")
    fig.text(
        0.055,
        0.922,
        "Selected classifier: ResNet-64 (2,797,610 params). 5 optimisers × 3 evenly log-spaced LRs (15 runs, seed=0) + 2 extra seeds on winner.",
        fontsize=8.3,
        fontweight="bold",
        color="#1E293B",
    )

    # Sort grid rows by OPT_ORDER then lr
    opt_rank = {k: i for i, k in enumerate(OPT_ORDER)}
    sorted_grid = sorted(grid_runs, key=lambda r: (opt_rank.get(str(r.get("optimizer_key")), 99), float(r.get("lr", 0.0))))

    win_key = seeds_summary.get("winning_optimizer_key")
    win_lr_label = seeds_summary.get("winning_lr_label")

    cols = ["Optimiser", "LR", "Steps", "Best\nStep", "VAL Acc", "VAL F1", "Steps to\n90% Acc", "Time (s)", "GPU (MB)"]
    rows = []
    bold_idx = []
    for i, r in enumerate(sorted_grid):
        is_win = (r.get("optimizer_key") == win_key and str(r.get("lr_label")) == str(win_lr_label))
        if is_win:
            bold_idx.append(i)
        rows.append(
            [
                str(r.get("optimizer_display", r.get("optimizer_key"))),
                str(r.get("lr_label", r.get("lr"))),
                str(r.get("steps", "—")),
                str(r.get("best_step", "—")),
                f"{float(r['val_acc']):.4f}" if r.get("val_acc") is not None else "FAILED",
                f"{float(r['val_f1']):.4f}" if r.get("val_f1") is not None else "FAILED",
                str(r.get("steps_to_90pct_best_val_acc") or "—"),
                f"{float(r['train_time_s']):.1f}" if r.get("train_time_s") is not None else "—",
                f"{float(r['peak_gpu_mem_MB']):.1f}" if r.get("peak_gpu_mem_MB") is not None else "—",
            ]
        )

    ax1 = fig.add_axes([0.05, 0.37, 0.90, 0.53])
    ax1.axis("off")
    tbl1 = ax1.table(
        cellText=rows,
        colLabels=cols,
        colWidths=[0.20, 0.09, 0.08, 0.08, 0.10, 0.10, 0.11, 0.11, 0.13],
        cellLoc="left",
        colLoc="left",
        loc="upper center",
    )
    tbl1.auto_set_font_size(False)
    tbl1.set_fontsize(7.8)
    for (r_i, c_i), cell in tbl1.get_celld().items():
        cell.set_edgecolor("#C4CDD5")
        cell.set_linewidth(0.65)
        if r_i == 0:
            cell.set_facecolor("#E8EDF2")
            cell.set_text_props(weight="bold", color="#0F172A")
            cell.set_height(0.068)
        else:
            is_b = (r_i - 1) in bold_idx
            cell.set_facecolor("#EFF6FF" if is_b else "#FFFFFF")
            cell.set_text_props(weight="bold" if is_b else "normal", color="#0F172A" if is_b else "#1E293B")
            cell.set_height(0.052)

    # Section 2: 3-seed winner summary + single TEST evaluation
    fig.text(0.055, 0.335, "Winning Setting — 3-Seed Repeat (mean ± std) & Single Final TEST Evaluation", fontsize=11.5, fontweight="bold", color="#2B547E")

    per_seed = seeds_summary.get("per_seed", [])
    s_cols = ["Run / Summary", "Seed", "VAL Acc", "VAL F1", "Steps to 90%", "TEST Acc", "TEST F1"]
    s_rows = []
    best_seed_run = seeds_summary.get("best_seed_run")
    s_bold = []
    for idx, p in enumerate(per_seed):
        if p.get("run") == best_seed_run:
            s_bold.append(idx)
        s_rows.append(
            [
                str(p.get("run")),
                str(p.get("seed")),
                f"{float(p['val_acc']):.4f}",
                f"{float(p['val_f1']):.4f}",
                str(p.get("steps_to_90pct_best_val_acc") or "—"),
                f"{float(p['test_acc']):.4f}" if p.get("test_acc") is not None else "—",
                f"{float(p['test_f1']):.4f}" if p.get("test_f1") is not None else "—",
            ]
        )
    s_bold.append(len(s_rows))
    s_rows.append(
        [
            f"3-Seed Mean ± Std ({seeds_summary.get('winning_optimizer_display')} @ {seeds_summary.get('winning_lr_label')})",
            "0,1,2",
            f"{seeds_summary.get('val_acc_mean', 0):.4f} ± {seeds_summary.get('val_acc_std', 0):.4f}",
            f"{seeds_summary.get('val_f1_mean', 0):.4f} ± {seeds_summary.get('val_f1_std', 0):.4f}",
            f"{seeds_summary.get('steps_to_90pct_mean', 0):.1f} ± {seeds_summary.get('steps_to_90pct_std', 0):.1f}",
            f"{float(seeds_summary['best_seed_test_acc']):.4f}" if seeds_summary.get("best_seed_test_acc") is not None else "—",
            f"{float(seeds_summary['best_seed_test_f1']):.4f}" if seeds_summary.get("best_seed_test_f1") is not None else "—",
        ]
    )

    ax2 = fig.add_axes([0.05, 0.14, 0.90, 0.18])
    ax2.axis("off")
    tbl2 = ax2.table(
        cellText=s_rows,
        colLabels=s_cols,
        colWidths=[0.34, 0.08, 0.14, 0.14, 0.12, 0.09, 0.09],
        cellLoc="left",
        colLoc="left",
        loc="upper center",
    )
    tbl2.auto_set_font_size(False)
    tbl2.set_fontsize(7.6)
    for (r_i, c_i), cell in tbl2.get_celld().items():
        cell.set_edgecolor("#C4CDD5")
        cell.set_linewidth(0.65)
        if r_i == 0:
            cell.set_facecolor("#E8EDF2")
            cell.set_text_props(weight="bold", color="#0F172A")
            cell.set_height(0.18)
        else:
            is_b = (r_i - 1) in s_bold
            cell.set_facecolor("#F0FDF4" if (r_i - 1) == len(s_rows) - 1 else ("#EFF6FF" if is_b else "#FFFFFF"))
            cell.set_text_props(weight="bold" if is_b else "normal", color="#0F172A")
            cell.set_height(0.16)

    # Footer: From-scratch AdamW verification + Library Defaults
    f32_diff = adamw_ver.get("max_param_abs_diff_float32", 0.0)
    f64_diff = adamw_ver.get("max_param_abs_diff_float64", 0.0)
    ver_ok = adamw_ver.get("verified", False)
    fig.text(
        0.055,
        0.095,
        f"From-Scratch AdamW Verification (10 steps vs torch.optim.AdamW): verified={ver_ok} | max_abs_diff(fp32)={f32_diff:.2e} | max_abs_diff(fp64)={f64_diff:.2e}",
        fontsize=8.0,
        fontweight="bold",
        color="#1B9E77" if ver_ok else "#B91C1C",
    )
    fig.text(
        0.055,
        0.068,
        "PyTorch Library Defaults: SGD+Nesterov(momentum=0.9, nesterov=True, wd=0) | RMSprop(alpha=0.99, eps=1e-8, momentum=0, wd=0) | "
        "Adam(betas=(0.9,0.999), eps=1e-8, wd=0)",
        fontsize=7.3,
        color="#475569",
    )
    fig.text(
        0.055,
        0.050,
        "NAdam(betas=(0.9,0.999), eps=1e-8, momentum_decay=0.004, wd=0) | AdamW(betas=(0.9,0.999), eps=1e-8, wd=0.01) | "
        "Scheduler: CosineAnnealingLR(T_max=6000, eta_min=1e-6) | Author: Youssef Ahmed",
        fontsize=7.3,
        color="#475569",
    )

    pdf.savefig(fig, dpi=220)
    plt.close(fig)


def _embed_image_page(pdf: PdfPages, img_path: Path, title: str) -> None:
    if not img_path.exists():
        return
    img = plt.imread(str(img_path))
    fig = plt.figure(figsize=(11.69, 8.27))  # A4 landscape for crisp wide plots
    fig.patch.set_facecolor("white")
    fig.text(0.04, 0.94, title, fontsize=13.5, fontweight="bold", color="#2B547E")
    ax = fig.add_axes([0.03, 0.04, 0.94, 0.87])
    ax.imshow(img)
    ax.axis("off")
    pdf.savefig(fig, dpi=220)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Generate Step 2 optimizer plots and multi-page PDF.")
    ap.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    ap.add_argument("--seeds-json", type=Path, default=Path("results/step2_best_3seeds.json"))
    ap.add_argument("--adamw-verify-json", type=Path, default=Path("results/adamw_verification.json"))
    ap.add_argument("--figures-dir", type=Path, default=Path("results/figures"))
    ap.add_argument("--out-pdf", type=Path, default=Path("results/step2_optimizer_study.pdf"))
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    all_runs = _load_step2_runs(args.runs_dir)
    grid_runs = [r for r in all_runs if r.get("stage") == "step2_grid"]
    best_by_opt = _best_per_optimizer(grid_runs)

    seeds_summary = (
        json.loads(args.seeds_json.read_text(encoding="utf-8"))
        if args.seeds_json.exists()
        else {}
    )
    adamw_ver = (
        json.loads(args.adamw_verify_json.read_text(encoding="utf-8"))
        if args.adamw_verify_json.exists()
        else {}
    )

    fig1 = plot_val_vs_lr(grid_runs, args.figures_dir / "step2_val_acc_vs_lr.png")
    fig2 = plot_best_optimizer_curves(best_by_opt, args.figures_dir / "step2_best_optimizer_curves.png")
    fig3 = plot_convergence_and_seeds(best_by_opt, seeds_summary, args.figures_dir / "step2_convergence_speed.png")

    args.out_pdf.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(args.out_pdf) as pdf:
        _render_table_page(pdf, grid_runs, seeds_summary, adamw_ver)
        _embed_image_page(pdf, fig1, "Figure 2A — VAL Accuracy & Macro-F1 vs. Learning Rate (5 Optimisers)")
        _embed_image_page(pdf, fig2, "Figure 2B — Training & Validation Curves (Best Learning Rate per Optimiser)")
        _embed_image_page(pdf, fig3, "Figure 2C — Convergence Speed (Steps to 90% Best VAL Acc) & 3-Seed Stability")

    print(f"Saved figures: {fig1}, {fig2}, {fig3}")
    print(f"Saved multi-page PDF: {args.out_pdf}")


if __name__ == "__main__":
    main()
