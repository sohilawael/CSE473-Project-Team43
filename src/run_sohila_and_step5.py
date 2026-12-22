"""Reproduce Sohila's VAE R1 & VAE-GAN weights, compute Classifier Agreement (Steps 3 & 4),
and run Milestone 2 Step 5 (Usefulness of Generated Images: Ratio 0 vs Ratio 1 x 3 seeds).

All model definitions and training recipes match Sohila Wael's notebooks verbatim:
  - `cse473-team43-vae-training.ipynb` (R1_default: z_dim=64, beta=1.0, 10-ep warmup, 40 epochs, seed=0)
  - `cse473-team43-m2-vae-gan.ipynb` (vaegan_lam10_reconly: lam=10, adv_start=10, prior_fakes=False, 40 epochs, seed=0)

And strictly follow Milestone 2 Slides Brief (Slides 25–27, 34–40):
  - Classifier Agreement evaluated with Team 43's Best Classifier (`step2_sgd_nesterov_lr3p16e-2_s0_best.pt`)
    on 10,000 class-conditional samples (1,000/class) from BOTH VAE R1 and VAE-GAN -> Table 2.3.
  - Step 5 uses the lower-FID generator (`VAE R1`, FID 235.29 < 246.19) with class Gaussians fitted
    STRICTLY on the saved 10% labelled subset (`train_10pct_idx.npy`, ~117 codes/class, diagonal covariance)
    to generate 1,170 balanced synthetic images (117/class) for Ratio 1.
  - Trains `ResNet-64` + `SGD + Nesterov` (`lr=3.16e-2`, `momentum=0.9`, `cosine`, M1 parity) across
    2 ratios x 3 seeds (0, 1, 2) = 6 runs, evaluates each final model ONCE on TEST -> Table 2.4 + Figure 8.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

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


# =============================================================================
# 1. Exact VAE & Discriminator architectures from Sohila Wael's notebooks
# =============================================================================
class VAE(nn.Module):
    def __init__(self, z_dim: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.ReLU(),
            nn.Conv2d(128, 256, 4, 2, 1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.fc_mu = nn.Linear(4096, z_dim)
        self.fc_logvar = nn.Linear(4096, z_dim)
        self.fc_dec = nn.Linear(z_dim, 4096)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, 2, 1),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.fc_dec(z).view(-1, 256, 4, 4))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(x)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        return self.decode(z), mu, logvar


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 64, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2),
            nn.Conv2d(256, 512, 4, 2, 1, bias=False),
            nn.LeakyReLU(0.2),
            nn.Flatten(),
            nn.Linear(512 * 4 * 4, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def sha256_path(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def vae_terms(xr: torch.Tensor, x: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    rec = F.binary_cross_entropy(xr, x, reduction="sum") / x.size(0)
    kl = -0.5 * torch.sum(1.0 + logvar - mu**2 - logvar.exp()) / x.size(0)
    return rec, kl


@torch.no_grad()
def compute_val_mse(model: VAE, Xva_t: torch.Tensor, device: torch.device) -> float:
    model.eval()
    se = 0.0
    for i in range(0, len(Xva_t), 512):
        xb = Xva_t[i : i + 512].to(device)
        mu, _ = model.encode(xb)
        se += ((model.decode(mu) - xb) ** 2).sum().item()
    return se / Xva_t.numel()


@torch.no_grad()
def encode_mu(model: VAE, X_t: torch.Tensor, device: torch.device) -> torch.Tensor:
    model.eval()
    chunks = []
    for i in range(0, len(X_t), 512):
        chunks.append(model.encode(X_t[i : i + 512].to(device))[0].cpu())
    return torch.cat(chunks, dim=0).double()


# =============================================================================
# 2. Reproduce R1_default.pt & vaegan_lam10_reconly.pt (if not already present)
# =============================================================================
def train_or_load_r1(
    ckpt_path: Path, Xtr_t: torch.Tensor, Xva_t: torch.Tensor, device: torch.device
) -> Tuple[VAE, Dict[str, Any]]:
    model = VAE(64).to(device)
    if ckpt_path.exists():
        c = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(c["model"])
        mse = compute_val_mse(model, Xva_t, device)
        sha = sha256_path(ckpt_path)
        print(f"[SKIP] Loaded existing {ckpt_path.name} | val_mse={mse:.6f} | sha256={sha[:12]}...")
        return model, {"val_mse": round(mse, 6), "train_time_s": round(float(c.get("train_time", 0.0)), 1), "sha256": sha}

    print("=== Training VAE R1_default (exact Sohila M1 recipe: 40 epochs, z=64, beta=1, 10-ep warmup, seed=0) ===")
    torch.manual_seed(0)
    model = VAE(64).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loader = DataLoader(
        TensorDataset(Xtr_t), batch_size=128, shuffle=True, generator=torch.Generator().manual_seed(0)
    )
    warmup_steps = 10 * len(loader)
    step, train_time = 0, 0.0
    history = []

    for epoch in range(40):
        model.train()
        t0 = time.perf_counter()
        rec_sum = kl_sum = 0.0
        for (x,) in loader:
            x = x.to(device, non_blocking=True)
            b = min(1.0, step / warmup_steps)
            xr, mu, logvar = model(x)
            rec, kl = vae_terms(xr, x, mu, logvar)
            loss = rec + b * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
            rec_sum += rec.item() * len(x)
            kl_sum += kl.item() * len(x)
            step += 1
        train_time += time.perf_counter() - t0
        val_mse = compute_val_mse(model, Xva_t, device)
        history.append({"epoch": epoch + 1, "train_rec": round(rec_sum / len(Xtr_t), 1), "train_kl": round(kl_sum / len(Xtr_t), 2), "val_mse": round(val_mse, 6)})
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"  [R1] ep {epoch+1:2d}/40 | rec={history[-1]['train_rec']:.1f} kl={history[-1]['train_kl']:.1f} | val_mse={val_mse:.6f}")

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": 40, "step": step, "train_time": train_time, "history": history}, ckpt_path)
    sha = sha256_path(ckpt_path)
    final_mse = history[-1]["val_mse"]
    print(f"[DONE] Saved {ckpt_path.name} | val_mse={final_mse:.6f} (Sohila ref: 0.018122) | time={train_time:.1f}s | sha256={sha[:12]}...")
    return model, {"val_mse": final_mse, "train_time_s": round(train_time, 1), "sha256": sha}


def train_or_load_vaegan(
    ckpt_path: Path, Xtr_t: torch.Tensor, Xva_t: torch.Tensor, device: torch.device
) -> Tuple[VAE, Dict[str, Any]]:
    G = VAE(64).to(device)
    if ckpt_path.exists():
        c = torch.load(ckpt_path, map_location=device, weights_only=False)
        G.load_state_dict(c["G"])
        mse = compute_val_mse(G, Xva_t, device)
        sha = sha256_path(ckpt_path)
        print(f"[SKIP] Loaded existing {ckpt_path.name} | val_mse={mse:.6f} | sha256={sha[:12]}...")
        return G, {"val_mse": round(mse, 6), "train_time_s": round(float(c.get("train_time", 0.0)), 1), "sha256": sha}

    print("=== Training VAE-GAN vaegan_lam10_reconly (exact Sohila Step 4 recipe: 40 ep, lam=10, adv_start=10, reconly, seed=0) ===")
    torch.manual_seed(0)
    G, D = VAE(64).to(device), Discriminator().to(device)
    optG = torch.optim.Adam(G.parameters(), lr=1e-3)
    optD = torch.optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))
    bce = nn.BCEWithLogitsLoss()
    loader = DataLoader(
        TensorDataset(Xtr_t), batch_size=128, shuffle=True, generator=torch.Generator().manual_seed(0)
    )
    warmup_steps, adv_start = 10 * len(loader), 10 * len(loader)
    step, train_time = 0, 0.0
    history = []

    for epoch in range(40):
        G.train()
        D.train()
        t0 = time.perf_counter()
        S = dict(rec=0.0, kl=0.0, g_adv=0.0, d_loss=0.0, p_real=0.0, p_fake=0.0)
        nb = nd = 0
        for (x,) in loader:
            x = x.to(device, non_blocking=True)
            b = min(1.0, step / warmup_steps)
            adv_on = step >= adv_start
            xr, mu, logvar = G(x)

            # Turn 1: Discriminator (reconstructions only, real label smoothing = 0.9)
            if adv_on:
                d_real, d_rec = D(x), D(xr.detach())
                d_loss = bce(d_real, torch.full_like(d_real, 0.9)) + bce(d_rec, torch.zeros_like(d_rec))
                optD.zero_grad()
                d_loss.backward()
                optD.step()
                S["d_loss"] += d_loss.item()
                S["p_real"] += torch.sigmoid(d_real).mean().item()
                S["p_fake"] += torch.sigmoid(d_rec).mean().item()
                nd += 1

            # Turn 2: Generator (VAE + lambda * adversarial, D frozen)
            rec, kl = vae_terms(xr, x, mu, logvar)
            loss = rec + b * kl
            if adv_on:
                for p in D.parameters():
                    p.requires_grad_(False)
                o_rec = D(xr)
                g_adv = bce(o_rec, torch.ones_like(o_rec))
                loss = loss + 10.0 * g_adv
                for p in D.parameters():
                    p.requires_grad_(True)
                S["g_adv"] += g_adv.item()
            optG.zero_grad()
            loss.backward()
            optG.step()
            S["rec"] += rec.item()
            S["kl"] += kl.item()
            nb += 1
            step += 1

        train_time += time.perf_counter() - t0
        val_mse = compute_val_mse(G, Xva_t, device)
        h = {"epoch": epoch + 1, "adv_on": adv_on, "rec": round(S["rec"] / nb, 1), "kl": round(S["kl"] / nb, 1), "val_mse": round(val_mse, 6)}
        if nd:
            h.update({k: round(S[k] / nd, 4) for k in ["g_adv", "d_loss", "p_real", "p_fake"]})
        history.append(h)
        if (epoch + 1) % 10 == 0 or epoch == 10:
            print(f"  [VAE-GAN] ep {epoch+1:2d}/40 | rec={h['rec']:.1f} kl={h['kl']:.1f} | val_mse={val_mse:.6f}" + (f" | p_real={h.get('p_real'):.3f} p_fake={h.get('p_fake'):.3f}" if nd else ""))

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"G": G.state_dict(), "D": D.state_dict(), "history": history, "train_time": train_time}, ckpt_path)
    sha = sha256_path(ckpt_path)
    final_mse = history[-1]["val_mse"]
    print(f"[DONE] Saved {ckpt_path.name} | val_mse={final_mse:.6f} (Sohila ref: 0.019563) | time={train_time:.1f}s | sha256={sha[:12]}...")
    return G, {"val_mse": final_mse, "train_time_s": round(train_time, 1), "sha256": sha}


# =============================================================================
# 3. Classifier Agreement (Steps 3 & 4 -> Table 2.3)
# =============================================================================
@torch.no_grad()
def evaluate_classifier_agreement(
    gen_model: VAE,
    gen_name: str,
    clf_model: nn.Module,
    Xtr_t: torch.Tensor,
    ytr: np.ndarray,
    device: torch.device,
    per_class: int = 1000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Fit full-covariance per-class Gaussians on TRAIN codes (exact Sohila Step 3/4 sampler),
    generate `per_class` samples per class (10,000 total), and measure agreement with Best Classifier."""
    gen_model.eval()
    clf_model.eval()
    mu_tr = encode_mu(gen_model, Xtr_t, device)  # [N_train, 64] double

    torch.manual_seed(seed)
    per_class_acc: Dict[str, float] = {}
    total_correct = 0
    total_samples = 0

    for c in range(10):
        mc = mu_tr[ytr == c]
        m_c = mc.mean(0)
        S_c = torch.cov(mc.T) + 1e-6 * torch.eye(64, dtype=torch.double)
        L_c = torch.linalg.cholesky(S_c)
        z = (m_c + torch.randn(per_class, 64, dtype=torch.double) @ L_c.T).float()

        preds_c = []
        for i in range(0, per_class, 256):
            imgs = gen_model.decode(z[i : i + 256].to(device)).clamp(0.0, 1.0)
            logits = clf_model(imgs)
            preds_c.append(logits.argmax(dim=1).cpu())
        preds = torch.cat(preds_c, dim=0)
        correct = int((preds == c).sum().item())
        per_class_acc[CLASS_NAMES[c]] = round(correct / per_class, 4)
        total_correct += correct
        total_samples += per_class

    overall = round(total_correct / total_samples, 4)
    print(f"[AGREEMENT] {gen_name}: overall={overall:.4f} ({total_correct}/{total_samples}) | per_class={per_class_acc}")
    return {
        "generator": gen_name,
        "n_samples": total_samples,
        "per_class_samples": per_class,
        "overall_agreement": overall,
        "per_class_agreement": per_class_acc,
        "seed": seed,
    }


# =============================================================================
# 4. Step 5 — Usefulness of Generated Images (Ratio 0 vs Ratio 1 x 3 seeds)
# =============================================================================
@torch.no_grad()
def generate_step5_10pct_synthetic(
    vae_model: VAE,
    X_train_10: torch.Tensor,
    y_train_10: torch.Tensor,
    device: torch.device,
    per_class: int = 117,
    seed: int = 42,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
    """Strict Brief Slide 37 compliance:
    Fit per-class Gaussians ONLY on the 10% labelled TRAIN codes (~117 per class),
    using diagonal covariance ('a simple covariance is used'), and generate equal
    numbers per class (`117 x 10 = 1,170` images ≈ 1 generated per labelled real image)."""
    vae_model.eval()
    mu_10 = encode_mu(vae_model, X_train_10, device)  # [1166, 64] double
    y_np = y_train_10.cpu().numpy()

    torch.manual_seed(seed)
    gen_imgs_list = []
    gen_lbls_list = []
    class_counts = {}

    for c in range(10):
        mc = mu_10[y_np == c]
        class_counts[CLASS_NAMES[c]] = int(len(mc))
        m_c = mc.mean(0)
        std_c = mc.std(0, unbiased=True).clamp_min(1e-4)  # diagonal covariance (Slide 37)
        z = (m_c + torch.randn(per_class, 64, dtype=torch.double) * std_c).float()
        imgs_c = vae_model.decode(z.to(device)).clamp(0.0, 1.0).cpu()
        gen_imgs_list.append(imgs_c)
        gen_lbls_list.append(torch.full((per_class,), c, dtype=torch.long))

    X_gen = torch.cat(gen_imgs_list, dim=0)
    y_gen = torch.cat(gen_lbls_list, dim=0)
    meta = {
        "generator": "VAE R1 (lower FID: 235.29 vs VAE-GAN 246.19)",
        "covariance_type": "diagonal (per-dimension std on 10% labelled TRAIN codes only, Slide 37)",
        "n_real_10pct": int(len(X_train_10)),
        "n_generated": int(len(X_gen)),
        "per_class_generated": per_class,
        "real_10pct_class_counts": class_counts,
        "seed": seed,
    }
    print(f"[STEP 5 GEN] Generated {len(X_gen)} synthetic images ({per_class}/class) strictly from 10% labelled codes!")
    return X_gen, y_gen, meta


def plot_figure8(summary: Dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=220)
    fig.patch.set_facecolor("white")

    r0 = summary["ratio_0"]
    r1 = summary["ratio_1"]
    ratios = ["Ratio 0\n(10% Real Only\nN=1,166)", "Ratio 1\n(10% Real + Gen\nN=2,336)"]
    x = np.arange(2)
    width = 0.34

    # Left: Accuracy (VAL & TEST, mean ± std)
    for ax, metric_key, ylabel, title in [
        (axes[0], "acc", "Top-1 Accuracy", "Step 5 (Figure 8): Accuracy at Ratio 0 vs. Ratio 1"),
        (axes[1], "f1", "Macro-F1 Score", "Step 5: Macro-F1 at Ratio 0 vs. Ratio 1"),
    ]:
        val_means = [r0[f"val_{metric_key}_mean"], r1[f"val_{metric_key}_mean"]]
        val_stds = [r0[f"val_{metric_key}_std"], r1[f"val_{metric_key}_std"]]
        tst_means = [r0[f"test_{metric_key}_mean"], r1[f"test_{metric_key}_mean"]]
        tst_stds = [r0[f"test_{metric_key}_std"], r1[f"test_{metric_key}_std"]]

        b1 = ax.bar(x - width / 2, val_means, width, yerr=val_stds, capsize=6, color="#2563EB", edgecolor="#0F172A", linewidth=0.7, label="VAL (3 seeds)")
        b2 = ax.bar(x + width / 2, tst_means, width, yerr=tst_stds, capsize=6, color="#1B9E77", edgecolor="#0F172A", linewidth=0.7, label="TEST (3 seeds)")

        # Overlay individual seed dots
        for idx, rdata in enumerate([r0, r1]):
            v_pts = [p[f"val_{metric_key}"] for p in rdata["per_seed"]]
            t_pts = [p[f"test_{metric_key}"] for p in rdata["per_seed"]]
            ax.scatter([x[idx] - width / 2] * len(v_pts), v_pts, color="#0F172A", s=24, zorder=5)
            ax.scatter([x[idx] + width / 2] * len(t_pts), t_pts, color="#0F172A", s=24, zorder=5)

        for bars, means, stds in [(b1, val_means, val_stds), (b2, tst_means, tst_stds)]:
            for bar, m, s in zip(bars, means, stds):
                ax.text(bar.get_x() + bar.get_width() / 2, m + s + 0.015, f"{m:.4f}\n±{s:.4f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

        ax.set_xticks(x)
        ax.set_xticklabels(ratios, fontsize=9.0, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=10, fontweight="bold")
        ax.set_title(title, fontsize=10.8, fontweight="bold", color="#1F4E79")
        ax.set_ylim(0.0, min(1.0, max(val_means + tst_means) + 0.16))
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.5)

    verdict = summary["slide38_verdict"]
    fig.suptitle(
        f"Milestone 2 Step 5 — ResNet-64 + SGD+Nesterov (10% Labels, 3 Seeds) | Verdict: {verdict}",
        fontsize=11.5,
        fontweight="bold",
        color="#0F172A",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resnet-repo", type=Path, required=True, help="Path to ResNet Classifier repo on Drive.")
    ap.add_argument("--npz", type=Path, required=True, help="Path to subset_64.npz.")
    ap.add_argument("--copy-to-local", type=Path, default=Path("/content/subset_64.npz"))
    ap.add_argument("--best-clf-ckpt", type=Path, required=True, help="Path to step2_sgd_nesterov_lr3p16e-2_s0_best.pt.")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output dir for sohila_files weights & Step 5 results.")
    ap.add_argument("--member", type=str, default="Youssef Ahmed")
    args = ap.parse_args()

    # Import ResNet Classifier modules cleanly
    sys.path.insert(0, str(args.resnet_repo))
    from src.data import M1_BATCH_SIZE, M1_EVAL_EVERY, M1_MAX_STEPS, M1_PATIENCE, augment, compute_train_stats, load_dataset_splits
    from src.models import ResNet64, build_model, count_parameters
    from src.train_resnet import _set_seeds, build_scheduler
    from src.utils.run_utils import evaluate_model, save_curves_csv, save_json_atomic, save_torch_atomic, sha256_file

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running on device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    out_dir = args.out_dir
    ckpt_dir = out_dir / "checkpoints"
    runs_dir = out_dir / "runs"
    figs_dir = out_dir / "figures"
    for d in [ckpt_dir, runs_dir, figs_dir]:
        d.mkdir(parents=True, exist_ok=True)

    # Load full TRAIN, VAL, TEST splits (exact M1 splits)
    splits_dir = args.resnet_repo / "data" / "splits"
    full_data = load_dataset_splits(
        npz_path=args.npz, splits_dir=splits_dir, include_test=True, use_10pct=False, copy_to_local=args.copy_to_local
    )
    Xtr_full, ytr_full = full_data["X_train"], full_data["y_train"]
    Xva_t, yva_t = full_data["X_val"], full_data["y_val"]
    Xte_t, yte_t = full_data["X_test"], full_data["y_test"]

    pct10_data = load_dataset_splits(
        npz_path=args.copy_to_local if args.copy_to_local.exists() else args.npz,
        splits_dir=splits_dir,
        include_test=False,
        use_10pct=True,
    )
    Xtr_10, ytr_10 = pct10_data["X_train"], pct10_data["y_train"]
    print(f"Splits loaded: FULL TRAIN={len(Xtr_full)}, 10% TRAIN={len(Xtr_10)}, VAL={len(Xva_t)}, TEST={len(Xte_t)}")

    # -------------------------------------------------------------------------
    # PART A: Reproduce R1_default.pt & vaegan_lam10_reconly.pt
    # -------------------------------------------------------------------------
    r1_ckpt = ckpt_dir / "R1_default.pt"
    vaegan_ckpt = ckpt_dir / "vaegan_lam10_reconly.pt"
    vae_r1, r1_info = train_or_load_r1(r1_ckpt, Xtr_full, Xva_t, device)
    vaegan_g, vaegan_info = train_or_load_vaegan(vaegan_ckpt, Xtr_full, Xva_t, device)

    # -------------------------------------------------------------------------
    # PART B: Classifier Agreement (Steps 3 & 4 -> Table 2.3)
    # -------------------------------------------------------------------------
    print("\n=== PART B: Computing Classifier Agreement with Best Classifier (ResNet-64 + SGD+Nesterov) ===")
    clf_ckpt = torch.load(args.best_clf_ckpt, map_location=device, weights_only=False)
    best_clf = build_model(clf_ckpt["arch"], **clf_ckpt["model_kwargs"]).to(device)
    best_clf.load_state_dict(clf_ckpt["model_state_dict"])
    best_clf.eval()
    clf_sha = sha256_file(args.best_clf_ckpt)
    print(f"Loaded Best Classifier: {args.best_clf_ckpt.name} | sha256={clf_sha[:12]}...")

    ytr_np = ytr_full.cpu().numpy()
    agr_vae = evaluate_classifier_agreement(vae_r1, "VAE R1", best_clf, Xtr_full, ytr_np, device, per_class=1000, seed=0)
    agr_vaegan = evaluate_classifier_agreement(vaegan_g, "VAE-GAN (vaegan_lam10_reconly)", best_clf, Xtr_full, ytr_np, device, per_class=1000, seed=0)

    agreement_payload = {
        "classifier_checkpoint": args.best_clf_ckpt.name,
        "classifier_sha256": clf_sha,
        "classifier_test_f1": 0.8715,
        "vae_r1_reproduced": r1_info,
        "vaegan_reproduced": vaegan_info,
        "vae_r1_agreement": agr_vae,
        "vaegan_agreement": agr_vaegan,
    }
    save_json_atomic(out_dir / "classifier_agreement.json", agreement_payload)

    # Table 2.3 CSV combining Sohila's FID/KID/time/MSE with our Classifier Agreement
    t23_rows = [
        {
            "generator": "VAE R1 (Step 3)",
            "fid_class_10k": 235.29,
            "kid_mean": 0.19723,
            "classifier_agreement": agr_vae["overall_agreement"],
            "val_recon_mse_sohila": 0.018122,
            "val_recon_mse_repro": r1_info["val_mse"],
            "train_time_s_sohila_t4": 120.4,
            "weights_sha256_repro": r1_info["sha256"],
        },
        {
            "generator": "VAE-GAN lam10_reconly (Step 4)",
            "fid_class_10k": 246.19,
            "kid_mean": 0.21313,
            "classifier_agreement": agr_vaegan["overall_agreement"],
            "val_recon_mse_sohila": 0.019563,
            "val_recon_mse_repro": vaegan_info["val_mse"],
            "train_time_s_sohila_t4": 515.1,
            "weights_sha256_repro": vaegan_info["sha256"],
        },
    ]
    with open(out_dir / "table_2_3_generation.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t23_rows[0].keys()))
        w.writeheader()
        w.writerows(t23_rows)

    # -------------------------------------------------------------------------
    # PART C: Step 5 — Usefulness of Generated Images (Ratio 0 vs Ratio 1 x 3 seeds)
    # -------------------------------------------------------------------------
    print("\n=== PART C: Step 5 — Usefulness of Generated Images (6 runs: Ratio 0 & Ratio 1 x 3 seeds) ===")
    X_gen_10, y_gen_10, gen_meta = generate_step5_10pct_synthetic(vae_r1, Xtr_10, ytr_10, device, per_class=117, seed=42)
    # Save generated 10% synthetic dataset for full reproducibility
    np.savez_compressed(
        out_dir / "step5_gen_10pct_vae_r1.npz",
        images=(X_gen_10.permute(0, 2, 3, 1).numpy() * 255.0).round().clip(0, 255).astype(np.uint8),
        labels=y_gen_10.numpy().astype(np.int64),
    )

    # Also measure Classifier Agreement on the 10%-fitted synthetic set (useful diagnostic!)
    with torch.no_grad():
        preds_g10 = torch.cat([best_clf(X_gen_10[i : i + 256].to(device)).argmax(1).cpu() for i in range(0, len(X_gen_10), 256)])
    gen_meta["best_clf_agreement_on_step5_synth"] = round(float((preds_g10 == y_gen_10).float().mean().item()), 4)
    print(f"Best classifier agreement on Step 5 synthetic set: {gen_meta['best_clf_agreement_on_step5_synth']:.4f}")

    datasets = {
        "ratio_0": (Xtr_10, ytr_10),
        "ratio_1": (torch.cat([Xtr_10, X_gen_10], dim=0), torch.cat([ytr_10, y_gen_10], dim=0)),
    }

    # Winning Step 2 optimiser settings fixed verbatim: SGD + Nesterov, lr=0.03162278, momentum=0.9, cosine
    WIN_LR = 0.03162278
    WIN_MOMENTUM = 0.9
    SEEDS = [0, 1, 2]
    all_step5_recs: List[Dict[str, Any]] = []

    for ratio_name, (X_tr, y_tr) in datasets.items():
        for seed in SEEDS:
            run_name = f"step5_{ratio_name}_s{seed}"
            run_json = runs_dir / f"{run_name}.json"
            best_ckpt = ckpt_dir / f"{run_name}_best.pt"

            if run_json.exists() and best_ckpt.exists():
                existing = json.loads(run_json.read_text(encoding="utf-8"))
                if existing.get("status") == "completed" and existing.get("test_f1") is not None:
                    print(f"[SKIP] {run_name} already completed (val_f1={existing['val_f1']}, test_f1={existing['test_f1']}).")
                    all_step5_recs.append(existing)
                    continue

            _set_seeds(seed)
            train_mean, train_std = compute_train_stats(X_tr)
            model_kwargs = {
                "num_classes": 10,
                "channels": [32, 64, 128, 256],
                "blocks_per_stage": [2, 2, 2, 2],
                "dropout": 0.0,
                "input_mean": train_mean,
                "input_std": train_std,
            }
            model = build_model("resnet64", **model_kwargs).to(device)
            opt = torch.optim.SGD(model.parameters(), lr=WIN_LR, momentum=WIN_MOMENTUM, nesterov=True, weight_decay=0.0)
            sched = build_scheduler("cosine", opt, max_steps=M1_MAX_STEPS, min_lr=1e-6)
            bgen = torch.Generator().manual_seed(seed + 5000)

            best_f1 = -1.0
            best_acc = 0.0
            best_step = 0
            bad_evals = 0
            history = []
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()

            for step in range(1, M1_MAX_STEPS + 1):
                model.train()
                idx = torch.randint(0, len(X_tr), (M1_BATCH_SIZE,), generator=bgen)
                xb = augment(X_tr[idx]).to(device, non_blocking=True)
                yb = y_tr[idx].to(device, non_blocking=True)

                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(xb), yb)
                loss.backward()
                opt.step()
                if sched is not None:
                    sched.step()

                if step % M1_EVAL_EVERY == 0 or step == M1_MAX_STEPS:
                    vres = evaluate_model(model, Xva_t, yva_t, device=device, batch_size=256)
                    va_acc, va_f1 = float(vres["acc"]), float(vres["f1"])
                    history.append({"step": step, "val_loss": vres["loss"], "val_acc": va_acc, "val_f1": va_f1})
                    if va_f1 > best_f1:
                        best_f1, best_acc, best_step, bad_evals = va_f1, va_acc, step, 0
                        save_torch_atomic(
                            best_ckpt,
                            {
                                "arch": "resnet64",
                                "model_kwargs": model_kwargs,
                                "model_state_dict": model.state_dict(),
                                "step": step,
                                "val_acc": best_acc,
                                "val_f1": best_f1,
                                "seed": seed,
                                "ratio": ratio_name,
                            },
                        )
                    else:
                        bad_evals += 1
                    if bad_evals >= M1_PATIENCE:
                        break

            train_time_s = round(time.perf_counter() - t0, 1)
            peak_mem = round(torch.cuda.max_memory_allocated(device) / 1e6, 1) if device.type == "cuda" else 0.0

            # Single final TEST evaluation on best checkpoint (SHA-256 recorded)
            best_payload = torch.load(best_ckpt, map_location=device, weights_only=False)
            model.load_state_dict(best_payload["model_state_dict"])
            tres = evaluate_model(model, Xte_t, yte_t, device=device, batch_size=256)
            sha = sha256_file(best_ckpt)

            rec = {
                "run": run_name,
                "status": "completed",
                "member": args.member,
                "ratio": ratio_name,
                "n_train": int(len(X_tr)),
                "seed": seed,
                "optimizer": "SGD + Nesterov",
                "lr": WIN_LR,
                "steps": int(history[-1]["step"]),
                "best_step": int(best_step),
                "val_acc": round(best_acc, 4),
                "val_f1": round(best_f1, 4),
                "test_acc": round(float(tres["acc"]), 4),
                "test_f1": round(float(tres["f1"]), 4),
                "train_time_s": train_time_s,
                "peak_gpu_mem_MB": peak_mem,
                "checkpoint_file": best_ckpt.name,
                "checkpoint_sha256": sha,
                "history": history,
            }
            save_json_atomic(run_json, rec)
            all_step5_recs.append(rec)
            print(
                f"[DONE] {run_name} (N={len(X_tr)}) | steps={rec['steps']} (best@{best_step}) | "
                f"VAL acc={rec['val_acc']:.4f} f1={rec['val_f1']:.4f} | "
                f"TEST acc={rec['test_acc']:.4f} f1={rec['test_f1']:.4f} | time={train_time_s}s"
            )

    # Summarize Ratio 0 vs Ratio 1 (mean ± std over 3 seeds + Slide 38 verdict)
    def _agg(ratio_key: str) -> Dict[str, Any]:
        sub = [r for r in all_step5_recs if r["ratio"] == ratio_key]
        out: Dict[str, Any] = {"n_seeds": len(sub), "n_train": sub[0]["n_train"], "per_seed": sub}
        for k in ["val_acc", "val_f1", "test_acc", "test_f1"]:
            vals = [float(r[k]) for r in sub]
            out[f"{k}_mean"] = round(float(np.mean(vals)), 4)
            out[f"{k}_std"] = round(float(np.std(vals, ddof=1)), 4) if len(vals) > 1 else 0.0
        return out

    s_r0, s_r1 = _agg("ratio_0"), _agg("ratio_1")
    val_f1_gap = round(s_r1["val_f1_mean"] - s_r0["val_f1_mean"], 4)
    larger_std = max(s_r0["val_f1_std"], s_r1["val_f1_std"])
    if abs(val_f1_gap) > larger_std:
        verdict = f"REAL DIFFERENCE ({'+' if val_f1_gap > 0 else ''}{val_f1_gap:.4f} > max_std {larger_std:.4f})"
    else:
        verdict = f"TIE (|gap| {abs(val_f1_gap):.4f} <= max_std {larger_std:.4f})"

    step5_summary = {
        "generator_meta": gen_meta,
        "classifier": "ResNet-64 + SGD + Nesterov (lr=3.16e-2, momentum=0.9, cosine)",
        "ratio_0": s_r0,
        "ratio_1": s_r1,
        "val_f1_gap_r1_minus_r0": val_f1_gap,
        "larger_val_f1_std": larger_std,
        "slide38_verdict": verdict,
    }
    save_json_atomic(out_dir / "step5_summary.json", step5_summary)

    # Table 2.4 CSV
    t24_rows = [
        {
            "condition": "Ratio 0 (10% real only, N=1,166)",
            "val_acc_mean": s_r0["val_acc_mean"],
            "val_acc_std": s_r0["val_acc_std"],
            "val_f1_mean": s_r0["val_f1_mean"],
            "val_f1_std": s_r0["val_f1_std"],
            "test_acc_mean": s_r0["test_acc_mean"],
            "test_acc_std": s_r0["test_acc_std"],
            "test_f1_mean": s_r0["test_f1_mean"],
            "test_f1_std": s_r0["test_f1_std"],
        },
        {
            "condition": "Ratio 1 (10% real + 1,170 VAE R1 gen, N=2,336)",
            "val_acc_mean": s_r1["val_acc_mean"],
            "val_acc_std": s_r1["val_acc_std"],
            "val_f1_mean": s_r1["val_f1_mean"],
            "val_f1_std": s_r1["val_f1_std"],
            "test_acc_mean": s_r1["test_acc_mean"],
            "test_acc_std": s_r1["test_acc_std"],
            "test_f1_mean": s_r1["test_f1_mean"],
            "test_f1_std": s_r1["test_f1_std"],
        },
    ]
    with open(out_dir / "table_2_4_step5.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t24_rows[0].keys()))
        w.writeheader()
        w.writerows(t24_rows)

    plot_figure8(step5_summary, figs_dir / "figure8_step5_usefulness.png")
    print("\n=== ALL DONE: PART A + PART B (AGREEMENT) + PART C (STEP 5) ===")
    print(f"Table 2.3 saved: {out_dir / 'table_2_3_generation.csv'}")
    print(f"Table 2.4 saved: {out_dir / 'table_2_4_step5.csv'}")
    print(f"Figure 8 saved : {figs_dir / 'figure8_step5_usefulness.png'}")
    print(f"Slide 38 Verdict: {verdict}")


if __name__ == "__main__":
    main()
