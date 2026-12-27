"""Small vision transformer for 64x64 images, trained from scratch (Milestone 2, classifier 3).

Layout follows the slides: image -> 8x8 patches -> one token per patch (linear layer) + class token
+ position -> 6 x [LN, self-attention, skip | LN, MLP, skip] -> LN + linear on the class token only.
Self-attention is written out by hand (q, k, v, softmax(q.k/sqrt(d)), weighted sum) so every line
can be explained in the oral.
"""
import torch
import torch.nn as nn


class SelfAttention(nn.Module):
    def __init__(self, dim, heads, attn_drop=0.0):
        super().__init__()
        assert dim % heads == 0, "dim must be divisible by the number of heads"
        self.heads, self.dk = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)      # the three learned layers W_Q, W_K, W_V in one matrix
        self.proj = nn.Linear(dim, dim)         # mixes the heads back together
        self.attn_drop = nn.Dropout(attn_drop)

    def forward(self, x, return_weights=False):
        B, N, D = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.heads, self.dk).permute(2, 0, 3, 1, 4)
        w = (q @ k.transpose(-2, -1)) / self.dk ** 0.5      # score of every token with every token
        w = w.softmax(dim=-1)                               # each row adds up to 1
        out = self.attn_drop(w) @ v                         # new token = weighted sum of the values
        out = self.proj(out.transpose(1, 2).reshape(B, N, D))
        return (out, w) if return_weights else out


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio, drop):
        super().__init__()
        self.ln1, self.attn = nn.LayerNorm(dim), SelfAttention(dim, heads, drop)
        self.ln2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(drop),
                                 nn.Linear(hidden, dim), nn.Dropout(drop))

    def forward(self, x, return_weights=False):
        if return_weights:
            a, w = self.attn(self.ln1(x), True)
        else:
            a, w = self.attn(self.ln1(x)), None
        x = x + a                                   # skip connection around attention
        x = x + self.mlp(self.ln2(x))               # skip connection around the MLP
        return (x, w) if return_weights else x


class SmallViT(nn.Module):
    def __init__(self, img=64, patch=8, dim=192, depth=6, heads=3, mlp_ratio=2.0,
                 drop=0.1, num_classes=10):
        super().__init__()
        assert img % patch == 0
        self.n_patches = (img // patch) ** 2                       # 64 patches of 8x8 pixels
        # a conv with kernel = stride = patch is exactly "flatten each patch, then one linear layer"
        self.patch_embed = nn.Conv2d(3, dim, kernel_size=patch, stride=patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, self.n_patches + 1, dim))
        self.drop = nn.Dropout(drop)
        self.blocks = nn.ModuleList([Block(dim, heads, mlp_ratio, drop) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            nn.init.zeros_(m.bias)

    def forward(self, x, return_attention=False):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)         # (B, 64, dim): one token per patch
        x = torch.cat([self.cls_token.expand(x.size(0), -1, -1), x], dim=1) + self.pos_embed
        x = self.drop(x)
        maps = []
        for blk in self.blocks:
            if return_attention:
                x, w = blk(x, True); maps.append(w)
            else:
                x = blk(x)
        logits = self.head(self.norm(x)[:, 0])                     # class token only
        return (logits, maps) if return_attention else logits
"""Milestone 2 training helper: same rules as Milestone 1's train_clf (Adam, batch 128, same augmentation,
VAL macro-F1 every 100 steps, patience 10, max 6000 steps) but it also records the curves that
Figure 1 needs (train loss and VAL accuracy/F1 at every check) and writes the JSON run record."""
import json, os, time
import numpy as np, torch, torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score

dev = "cuda" if torch.cuda.is_available() else "cpu"


def augment(x):                                   # identical to Milestone 1
    flip = torch.rand(x.size(0), device=x.device) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    x = F.pad(x, (4, 4, 4, 4), mode="reflect")
    i, j = np.random.randint(0, 9, 2)
    return x[:, :, i:i + 64, j:j + 64]


@torch.no_grad()
def predict(model, X, bs=512):
    model.eval()
    out = torch.cat([model(X[i:i + bs].to(dev)).cpu() for i in range(0, len(X), bs)])
    model.train()
    return out


def scores(logits, y):
    p = logits.argmax(1).numpy()
    return accuracy_score(y.numpy(), p), f1_score(y.numpy(), p, average="macro")


def train_clf2(name, make_model, X, Y, Xva, yva, lr, seed=0, max_steps=6000, eval_every=100,
               patience=10, bs=128, optimiser="adam", member="TODO", out_dir=".", opt_kwargs=None):
    os.makedirs(f"{out_dir}/runs", exist_ok=True); os.makedirs(f"{out_dir}/checkpoints", exist_ok=True)
    torch.manual_seed(seed); np.random.seed(seed)
    model = make_model().to(dev)
    if optimiser == "adam":
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    else:                                           # Step 2 will pass SGD, RMSprop, NAdam, AdamW here
        opt = {"sgd": lambda: torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, nesterov=True),
               "rmsprop": lambda: torch.optim.RMSprop(model.parameters(), lr=lr),
               "nadam": lambda: torch.optim.NAdam(model.parameters(), lr=lr),
               "adamw": lambda: torch.optim.AdamW(model.parameters(), lr=lr, **(opt_kwargs or {}))}[optimiser]()
    g = torch.Generator().manual_seed(seed)
    if dev == "cuda": torch.cuda.reset_peak_memory_stats()
    ckpt = f"{out_dir}/checkpoints/{name}.pt"
    best_f1, bad, t0, eval_time, run_loss, n_loss, hist = -1, 0, time.time(), 0.0, 0.0, 0, []
    for step in range(1, max_steps + 1):
        i = torch.randint(0, len(X), (bs,), generator=g)
        loss = F.cross_entropy(model(augment(X[i].to(dev))), Y[i].to(dev))
        opt.zero_grad(); loss.backward(); opt.step()
        run_loss += loss.item(); n_loss += 1
        if step % eval_every == 0:
            te = time.time()
            acc, f1 = scores(predict(model, Xva), yva)
            hist.append({"step": step, "train_loss": run_loss / n_loss, "val_acc": acc, "val_f1": f1})
            run_loss, n_loss = 0.0, 0
            if f1 > best_f1:
                best_f1, bad = f1, 0; torch.save(model.state_dict(), ckpt)
            else:
                bad += 1
            eval_time += time.time() - te
            if bad >= patience: break
    train_time = time.time() - t0 - eval_time
    model.load_state_dict(torch.load(ckpt, map_location=dev))        # best VAL version
    if dev == "cuda": torch.cuda.synchronize()
    t1 = time.time(); logits = predict(model, Xva)
    if dev == "cuda": torch.cuda.synchronize()
    acc, f1 = scores(logits, yva)
    best90 = 0.9 * max(h["val_acc"] for h in hist)                    # for Table 2.2 (steps to 90 %)
    steps90 = next(h["step"] for h in hist if h["val_acc"] >= best90)
    rec = {"run": name, "member": member, "optimiser": optimiser, "lr": lr, "seed": seed,
           "n_train": len(X), "steps": step, "steps_to_90pct": steps90,
           "params": sum(p.numel() for p in model.parameters()), "train_time_s": round(train_time, 1),
           "infer_ms_per_img": round((time.time() - t1) / len(Xva) * 1000, 4),
           "peak_gpu_mem_MB": round(torch.cuda.max_memory_allocated() / 1e6, 1) if dev == "cuda" else None,
           "gpu": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu",
           "val_acc": round(acc, 4), "val_f1": round(f1, 4), "history": hist}
    json.dump(rec, open(f"{out_dir}/runs/{name}.json", "w"), indent=2)
    return model, rec

import glob, sys, os, json
import numpy as np, pandas as pd, torch
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = os.environ.get("VIT_OUT", "/kaggle/working/vit_final"); STEPS = int(os.environ.get("VIT_STEPS", "6000"))
EVERY = int(os.environ.get("VIT_EVERY", "100")); MEMBER = "Nouran Mohamed Shaker"
npz = os.environ.get("VIT_NPZ") or glob.glob("/kaggle/working/**/subset_64.npz", recursive=True)[0]
d = np.load(npz); X, y, s = d["images"], d["labels"], d["split"]
to_t = lambda a: torch.from_numpy(a).permute(0, 3, 1, 2).float() / 255.0
Xtr, ytr = to_t(X[s == 0]), torch.from_numpy(y[s == 0]).long()
Xva, yva = to_t(X[s == 1]), torch.from_numpy(y[s == 1]).long()      # TEST (s == 2) is loaded only after the best lr is chosen on VAL
print("data", Xtr.shape, Xva.shape, "device", dev, flush=True)
trials = []
for lr in [float(v) for v in os.environ.get("VIT_LRS", "1e-3,5e-4,3e-4,1e-4").split(",")]:
    _, r = train_clf2(f"vit_lr{lr}", lambda: SmallViT(), Xtr, ytr, Xva, yva, lr, max_steps=STEPS,
                      eval_every=EVERY, member=MEMBER, out_dir=OUT)
    trials.append(r)
    print({k: v for k, v in r.items() if k != "history"}, flush=True)
os.makedirs(OUT, exist_ok=True)
tb = pd.DataFrame([{k: v for k, v in r.items() if k != "history"} for r in trials])
tb.to_csv(f"{OUT}/vit_trials.csv", index=False)
print(tb[["run", "steps", "params", "train_time_s", "peak_gpu_mem_MB", "val_acc", "val_f1"]].to_string(index=False))
best = max(trials, key=lambda r: r["val_f1"]); print("BEST", best["run"], best["val_acc"], best["val_f1"])
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for r in trials:
    h = pd.DataFrame(r["history"]); ax[0].plot(h["step"], h["train_loss"], label=f"lr {r['lr']}"); ax[1].plot(h["step"], h["val_f1"], label=f"lr {r['lr']}")
ax[0].set(title="ViT: training loss", xlabel="step"); ax[1].set(title="ViT: VAL macro-F1", xlabel="step"); ax[1].legend()
plt.tight_layout(); plt.savefig(f"{OUT}/vit_curves.png", dpi=150)

# ---- TEST, once, for the lr chosen on VAL ----
import torch.nn.functional as F
guard = f"{OUT}/vit_test_once.json"
assert not os.path.exists(guard), "TEST was already used for this model; do not repeat"
Xte, yte = to_t(X[s == 2]), torch.from_numpy(y[s == 2]).long()
m = SmallViT().to(dev); m.load_state_dict(torch.load(f"{OUT}/checkpoints/{best['run']}.pt", map_location=dev))
acc_te, f1_te = scores(predict(m, Xte), yte)
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(yte.numpy(), predict(m, Xte).argmax(1).numpy()).tolist()
rec = {"run": best["run"], "lr": best["lr"], "n_test": len(Xte), "val_acc": best["val_acc"], "val_f1": best["val_f1"],
       "test_acc": round(acc_te, 4), "test_f1": round(f1_te, 4), "confusion_matrix": cm,
       "note": "TEST evaluated once, lr chosen on VAL"}
json.dump(rec, open(guard, "w"), indent=2)
print("TEST_ONCE", {k: v for k, v in rec.items() if k != "confusion_matrix"}, flush=True)
