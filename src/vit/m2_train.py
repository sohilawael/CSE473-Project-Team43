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
