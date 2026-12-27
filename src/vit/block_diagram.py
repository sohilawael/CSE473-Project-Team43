"""Block diagram of the small ViT (Figure 1 requires one per classifier). Run: python block_diagram.py"""
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import sys; sys.path.insert(0, ".")

def box(ax, x, y, w, h, text, fc="#e8eef7", ec="#1f3a68", fs=8.5, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")

def arrow(ax, x1, y1, x2, y2, c="#444"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10, color=c, lw=1.2))

def main(out="vit_block_diagram.png", dim=192, depth=6, heads=3, hidden=384, params=None):
    fig, ax = plt.subplots(figsize=(13, 4.6)); ax.set_xlim(0, 13); ax.set_ylim(0, 4.6); ax.axis("off")
    y = 2.0
    box(ax, 0.1, y, 1.3, 1.0, "Image\n64×64×3", "#f6f0e6", "#8a6d3b")
    box(ax, 1.9, y, 1.5, 1.0, "Cut into\n64 patches\n(8×8 px)")
    box(ax, 3.9, y, 1.7, 1.0, f"Linear layer\n192 numbers\nper patch")
    box(ax, 6.0, y, 1.6, 1.0, "+ class token\n+ position\n(65 tokens)")
    # encoder stack
    ax.add_patch(FancyBboxPatch((8.0, 0.6), 3.0, 3.4, boxstyle="round,pad=0.02,rounding_size=0.1", fc="#fdf3ec", ec="#c4531a", lw=1.6, ls="--"))
    ax.text(9.5, 3.8, f"Transformer encoder layer  × {depth}", ha="center", fontsize=9, fontweight="bold", color="#c4531a")
    box(ax, 8.25, 2.95, 1.15, 0.5, "LayerNorm", fs=8); box(ax, 9.6, 2.95, 1.2, 0.5, f"Self-attention\n{heads} heads", "#fbd9c6", "#c4531a", fs=8)
    box(ax, 8.25, 1.35, 1.15, 0.5, "LayerNorm", fs=8); box(ax, 9.6, 1.35, 1.2, 0.5, f"MLP\n{dim}→{hidden}→{dim}", "#fbd9c6", "#c4531a", fs=8)
    arrow(ax, 9.4, 3.2, 9.6, 3.2); arrow(ax, 9.4, 1.6, 9.6, 1.6)
    arrow(ax, 9.5, 2.95, 9.5, 2.45, "#c4531a"); ax.text(9.55, 2.2, "+ skip", color="#c4531a", fontsize=8)
    ax.text(9.5, 0.8, "each sub-block has a skip connection (x + F(x))", ha="center", fontsize=7.5, color="#c4531a")
    box(ax, 11.4, y, 1.4, 1.0, "Class token\nLN + linear\n192 → 10", "#e6f2ea", "#1f6b3a")
    ax.text(12.1, 1.7, "softmax\n10 probabilities", ha="center", fontsize=8)
    for a, b in [(1.4, 1.9), (3.4, 3.9), (5.6, 6.0), (7.6, 8.0), (11.0, 11.4)]: arrow(ax, a, y + 0.5, b, y + 0.5)
    ax.set_title("Vision transformer (trained from scratch)" + (f" – {params:,} parameters" if params else ""), fontsize=11)
    fig.tight_layout(); fig.savefig(out, dpi=170); plt.close(fig)

if __name__ == "__main__":
    from vit import SmallViT
    m = SmallViT(); main(params=sum(p.numel() for p in m.parameters()))
