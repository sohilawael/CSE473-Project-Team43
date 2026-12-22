"""Generate the styled Milestone 1 vs. ResNet-64 comparison PDF (and HTML).

Produces a clean, publication-ready PDF matching Team T43's report styling:
  1. Comparison with Milestone 1 (Tables 1.3 & 1.4 layout: Params, VAL/TEST F1 100% & 10%)
  2. Table 2.1 format from Milestone 2 Brief Slide 39 (VAL/TEST Acc & F1, Params, Time, Peak GPU)
  3. ResNet-64 4-Trial Tuning Summary (Slide 14: all <= 4 trials reported)

Automatically loads the best completed ResNet-64 run from `results/runs/` (by VAL macro-F1).
If no runs exist yet, cleanly renders 'Pending' placeholders for ResNet-64 alongside all exact
Milestone 1 baseline figures.

Usage:
    python -m src.export_comparison_pdf \
        --runs-dir results/runs \
        --table-1-3 results/table_1_3.csv \
        --table-1-4 results/table_1_4.csv \
        --out-pdf results/milestone1_comparison_table.pdf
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


def _load_csv_by_model(path: Path) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    if not path.exists():
        return out
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = row.get("model", "").strip().lower()
            if key:
                out[key] = row
    return out


def _fmt_float(val: Any, decimals: int = 4, fallback: str = "Pending") -> str:
    if val is None or val == "":
        return fallback
    try:
        return f"{float(val):.{decimals}f}"
    except (TypeError, ValueError):
        return str(val)


def _fmt_int(val: Any, fallback: str = "—") -> str:
    if val is None or val == "":
        return fallback
    try:
        return f"{int(float(val)):,}"
    except (TypeError, ValueError):
        return str(val)


def _fmt_pm(mean_val: Any, std_val: Any, decimals: int = 4) -> str:
    if mean_val is None or std_val is None or mean_val == "" or std_val == "":
        return "—"
    return f"{float(mean_val):.{decimals}f} ± {float(std_val):.{decimals}f}"


def _load_resnet_runs(runs_dir: Path) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    runs: List[Dict[str, Any]] = []
    if runs_dir.exists():
        for p in sorted(runs_dir.glob("resnet64*.json")):
            try:
                rec = json.loads(p.read_text(encoding="utf-8"))
                runs.append(rec)
            except Exception:
                continue
    completed = [r for r in runs if r.get("status") == "completed" and r.get("val_f1") is not None]
    best = max(completed, key=lambda r: float(r["val_f1"])) if completed else None
    return runs, best


def _style_table(
    ax: plt.Axes,
    col_labels: List[str],
    rows: List[List[str]],
    col_widths: List[float],
    bold_row_indices: Optional[List[int]] = None,
    font_size: float = 9.0,
    row_height: float = 0.24,
) -> None:
    bold_rows = set(bold_row_indices or [])
    ax.axis("off")
    tbl = ax.table(
        cellText=rows,
        colLabels=col_labels,
        colWidths=col_widths,
        cellLoc="left",
        colLoc="left",
        loc="upper center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(font_size)

    for (r, c), cell in tbl.get_celld().items():
        cell.set_edgecolor("#C4CDD5")
        cell.set_linewidth(0.8)
        cell.PAD = 0.06
        if r == 0:
            cell.set_facecolor("#E8EDF2")
            cell.set_text_props(weight="bold", color="#1A202C")
            cell.set_height(row_height * 1.15)
        else:
            cell.set_facecolor("#F7FAFC" if (r - 1) in bold_rows else "#FFFFFF")
            cell.set_height(row_height)
            if (r - 1) in bold_rows:
                cell.set_text_props(weight="bold", color="#0F172A")
            else:
                cell.set_text_props(color="#1E293B")


def build_pdf(
    table_1_3_path: Path,
    table_1_4_path: Path,
    runs_dir: Path,
    out_pdf: Path,
) -> Path:
    t13 = _load_csv_by_model(table_1_3_path)
    t14 = _load_csv_by_model(table_1_4_path)
    runs, best = _load_resnet_runs(runs_dir)

    sup_13 = t13.get("supervised baseline", {})
    ft_13 = t13.get("fine-tuned encoder", {})
    rn18_13 = t13.get("resnet-18 (pretrained reference)", {})
    sup_14 = t14.get("supervised baseline", {})
    ft_14 = t14.get("fine-tuned encoder", {})

    rn64_params = _fmt_int(best.get("params") if best else 2797610)
    rn64_val_acc = _fmt_float(best.get("val_acc") if best else None)
    rn64_val_f1 = _fmt_float(best.get("val_f1") if best else None)
    rn64_test_acc = _fmt_float(best.get("test_acc") if best else None)
    rn64_test_f1 = _fmt_float(best.get("test_f1") if best else None)
    rn64_time = _fmt_float(best.get("train_time_s") if best else None, decimals=1)
    rn64_mem = _fmt_float(best.get("peak_gpu_mem_MB") if best else None, decimals=1)

    # Table 1: Screenshot-style Milestone 1 comparison
    t1_cols = [
        "Model",
        "Params",
        "VAL F1\n(100%)",
        "TEST F1\n(100%)",
        "VAL F1\n(10%)",
        "TEST F1\n(10%)",
    ]
    t1_rows = [
        [
            "Supervised baseline (M1)",
            _fmt_int(sup_13.get("params", 953002)),
            _fmt_float(sup_13.get("val_f1", 0.7144)),
            _fmt_float(sup_13.get("test_f1", 0.6457)),
            _fmt_pm(sup_14.get("val_f1_mean", 0.4894), sup_14.get("val_f1_std", 0.0033)),
            _fmt_pm(sup_14.get("test_f1_mean", 0.4632), sup_14.get("test_f1_std", 0.0365)),
        ],
        [
            "Fine-tuned VAE encoder (M1)",
            _fmt_int(ft_13.get("params", 953002)),
            _fmt_float(ft_13.get("val_f1", 0.6919)),
            _fmt_float(ft_13.get("test_f1", 0.6374)),
            _fmt_pm(ft_14.get("val_f1_mean", 0.4847), ft_14.get("val_f1_std", 0.0092)),
            _fmt_pm(ft_14.get("test_f1_mean", 0.4387), ft_14.get("test_f1_std", 0.0114)),
        ],
        [
            "Pretrained ResNet-18 (M1, TEST only)",
            _fmt_int(rn18_13.get("params", 11181642)),
            "— (TEST only)",
            _fmt_float(rn18_13.get("test_f1", 0.9416)),
            "—",
            "—",
        ],
        [
            "ResNet-64 (M2, from scratch)",
            rn64_params,
            rn64_val_f1,
            rn64_test_f1,
            "N/A (M2: 100%)",
            "N/A (M2: 100%)",
        ],
    ]

    # Table 2: Milestone 2 Brief Table 2.1 format (Slide 39)
    t2_cols = [
        "Model",
        "Params",
        "VAL Acc",
        "VAL F1",
        "TEST Acc",
        "TEST F1",
        "Time (s)",
        "GPU (MB)",
    ]
    t2_rows = [
        [
            "Supervised baseline (M1)",
            _fmt_int(sup_13.get("params", 953002)),
            _fmt_float(sup_13.get("val_acc", 0.7160)),
            _fmt_float(sup_13.get("val_f1", 0.7144)),
            _fmt_float(sup_13.get("test_acc", 0.6460)),
            _fmt_float(sup_13.get("test_f1", 0.6457)),
            _fmt_float(sup_13.get("train_time_s", 72.2), 1),
            _fmt_float(sup_13.get("peak_gpu_mem_MB", 269.7), 1),
        ],
        [
            "Fine-tuned VAE encoder (M1)",
            _fmt_int(ft_13.get("params", 953002)),
            _fmt_float(ft_13.get("val_acc", 0.6937)),
            _fmt_float(ft_13.get("val_f1", 0.6919)),
            _fmt_float(ft_13.get("test_acc", 0.6380)),
            _fmt_float(ft_13.get("test_f1", 0.6374)),
            _fmt_float(ft_13.get("train_time_s", 61.3), 1),
            _fmt_float(ft_13.get("peak_gpu_mem_MB", 269.7), 1),
        ],
        [
            "Pretrained ResNet-18 (M1, TEST only)",
            _fmt_int(rn18_13.get("params", 11181642)),
            "—",
            "—",
            _fmt_float(rn18_13.get("test_acc", 0.9420)),
            _fmt_float(rn18_13.get("test_f1", 0.9416)),
            _fmt_float(rn18_13.get("train_time_s", 302.0), 1),
            _fmt_float(rn18_13.get("peak_gpu_mem_MB", 1309.0), 1),
        ],
        [
            "ResNet-64 (M2, from scratch)",
            rn64_params,
            rn64_val_acc,
            rn64_val_f1,
            rn64_test_acc,
            rn64_test_f1,
            rn64_time,
            rn64_mem,
        ],
    ]

    # Table 3: 4-trial hyperparameter sweep summary
    t3_cols = ["Trial", "Optimizer", "LR", "Weight Decay", "Steps", "VAL Acc", "VAL F1"]
    if runs:
        t3_rows = []
        best_name = best.get("run") if best else None
        bold_t3 = []
        for idx, r in enumerate(runs[:4]):
            hp = r.get("hyperparameters", {})
            if r.get("run") == best_name:
                bold_t3.append(idx)
            t3_rows.append(
                [
                    str(r.get("run", f"t0{idx + 1}")),
                    str(hp.get("optimizer", "AdamW")),
                    f"{float(hp.get('lr', 0.0)):.0e}" if hp.get("lr") else "—",
                    f"{float(hp.get('weight_decay', 0.0)):.0e}" if hp.get("weight_decay") is not None else "—",
                    str(r.get("steps", "—")),
                    _fmt_float(r.get("val_acc")),
                    _fmt_float(r.get("val_f1")),
                ]
            )
    else:
        bold_t3 = []
        t3_rows = [
            ["t01 (baseline)", "AdamW + cos", "1e-3", "1e-4", "Pending", "Pending", "Pending"],
            ["t02 (higher LR)", "AdamW + cos", "3e-3", "1e-4", "Pending", "Pending", "Pending"],
            ["t03 (lower LR)", "AdamW + cos", "3e-4", "1e-4", "Pending", "Pending", "Pending"],
            ["t04 (stronger WD)", "AdamW + cos", "1e-3", "1e-3", "Pending", "Pending", "Pending"],
        ]

    fig = plt.figure(figsize=(8.27, 11.69))  # A4 portrait
    fig.patch.set_facecolor("white")

    # Section 1 header
    fig.text(0.06, 0.94, "Comparison with Milestone 1", fontsize=17, fontweight="bold", color="#2B547E")
    fig.text(
        0.06,
        0.912,
        "All M1 numbers come from the Milestone 1 report (Tables 1.3 and 1.4). Pretrained ResNet-18 is compared on TEST only (Brief Slide 14).",
        fontsize=8.8,
        fontweight="bold",
        color="#1E293B",
    )

    ax1 = fig.add_axes([0.055, 0.67, 0.89, 0.22])
    _style_table(
        ax1,
        t1_cols,
        t1_rows,
        col_widths=[0.30, 0.12, 0.12, 0.12, 0.17, 0.17],
        bold_row_indices=[3],
        font_size=8.6,
        row_height=0.19,
    )

    # Section 2 header (Table 2.1 Brief format)
    fig.text(
        0.06,
        0.635,
        "Table 2.1 Format — Milestone 2 Brief (Slide 39, 100% Labels)",
        fontsize=13.5,
        fontweight="bold",
        color="#2B547E",
    )
    fig.text(
        0.06,
        0.610,
        "Includes top-1 accuracy, macro-F1 (VAL & TEST), parameter count, training time, and peak GPU memory.",
        fontsize=8.5,
        color="#334155",
    )

    ax2 = fig.add_axes([0.055, 0.37, 0.89, 0.22])
    _style_table(
        ax2,
        t2_cols,
        t2_rows,
        col_widths=[0.28, 0.12, 0.095, 0.095, 0.10, 0.10, 0.105, 0.105],
        bold_row_indices=[3],
        font_size=8.4,
        row_height=0.19,
    )

    # Section 3 header (4-trial sweep)
    fig.text(
        0.06,
        0.335,
        "ResNet-64 Hyperparameter Trials (Max 4 Trials — Brief Slide 14)",
        fontsize=13.5,
        fontweight="bold",
        color="#2B547E",
    )
    fig.text(
        0.06,
        0.310,
        "All trials use 100% TRAIN labels, exact M1 augmentation, batch_size=128, max_steps=6000, early stopping on VAL macro-F1 (patience=10).",
        fontsize=8.2,
        color="#334155",
    )

    ax3 = fig.add_axes([0.055, 0.07, 0.89, 0.22])
    _style_table(
        ax3,
        t3_cols,
        t3_rows,
        col_widths=[0.26, 0.15, 0.10, 0.14, 0.11, 0.12, 0.12],
        bold_row_indices=bold_t3,
        font_size=8.5,
        row_height=0.18,
    )

    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_pdf, format="pdf", dpi=300)
    plt.close(fig)
    return out_pdf


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Export Milestone 1 vs. ResNet-64 comparison table as PDF.")
    ap.add_argument("--runs-dir", type=Path, default=Path("results/runs"))
    ap.add_argument("--table-1-3", type=Path, default=Path("results/table_1_3.csv"))
    ap.add_argument("--table-1-4", type=Path, default=Path("results/table_1_4.csv"))
    ap.add_argument("--out-pdf", type=Path, default=Path("results/milestone1_comparison_table.pdf"))
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    out = build_pdf(
        table_1_3_path=args.table_1_3,
        table_1_4_path=args.table_1_4,
        runs_dir=args.runs_dir,
        out_pdf=args.out_pdf,
    )
    print(f"Saved comparison PDF to: {out}")


if __name__ == "__main__":
    main()
