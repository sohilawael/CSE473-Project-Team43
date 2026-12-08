"""Complete the run records in results/runs/ (run from the repo root of a real clone).

 - adds `commit_added` (the commit that added the file), `member` (that commit's author)
   and `config` where they are missing; existing values are never overwritten
 - creates JSON files for the 7 probe trials (from results/probe_trials.csv)
 - copies TEST metrics of the chosen 100 %-label models from results/table_1_3.csv
"""
import glob, json, os, subprocess
import pandas as pd

RUNS = "results/runs"
AUG = "random left-right flip + 4 px reflect pad + random 64x64 crop"


def git_added(path):
    r = subprocess.run(["git", "log", "--diff-filter=A", "--format=%h|%an", "--", path],
                       capture_output=True, text=True)
    lines = r.stdout.strip().splitlines()
    return tuple(lines[-1].split("|", 1)) if lines else (None, None)   # oldest = the adding commit


def clf_config(name, lr):
    init = ("VAE R1 encoder" if name.startswith("finetune") else
            "ImageNet-pretrained ResNet-18, input upscaled to 112x112" if name.startswith("resnet")
            else "random")
    return dict(optimizer="Adam", lr=lr, batch_size=128, max_steps=6000, eval_every=100,
                patience=10, early_stop_metric="val macro-F1", augmentation=AUG, init=init,
                train_labels="10%" if "10pct" in name else "100%")


def probe_config(kind, lr, hidden):
    return dict(optimizer="Adam", lr=lr, hidden=hidden, batch_size=128, max_steps=6000,
                eval_every=100, patience=10, early_stop_metric="val macro-F1", augmentation="none",
                features="R1 encoder mean, standardised with TRAIN mean/std",
                train_labels="10%" if kind.endswith("10pct") else "100%")


def update(path, extra):
    r = json.load(open(path))
    for k, v in extra.items():
        if v is not None and k not in r:
            r[k] = v
    json.dump(r, open(path, "w"), indent=2)


def main():
    # 1) probe trials -> JSON
    pt = pd.read_csv("results/probe_trials.csv")
    for _, t in pt.iterrows():
        h = None if pd.isna(t.hidden) else int(t.hidden)
        name = f"probe_{t.kind}_lr{t.lr}" + (f"_h{h}" if h else "")
        p = f"{RUNS}/{name}.json"
        if not os.path.exists(p):
            rec = {k: (None if pd.isna(v) else (int(v) if k in ("seed", "steps", "params") else v))
                   for k, v in t.items() if k != "hidden"}
            rec.update(run=name, config=probe_config(t.kind, t.lr, h))
            json.dump(rec, open(p, "w"), indent=2)
    # 2) fill gaps in every record
    for p in sorted(glob.glob(f"{RUNS}/*.json")):
        r = json.load(open(p)); name = r.get("run", os.path.basename(p)[:-5])
        commit, author = git_added(p)
        extra = {"commit_added": commit, "member": author}
        if "config" not in r:
            lr = r.get("lr")
            extra["config"] = (probe_config(name, lr, r.get("hidden")) if name.startswith(("linear", "probe"))
                               else clf_config(name, lr))
        update(p, extra)
    # 3) TEST metrics of the chosen 100 % models (from Table 1.3)
    t13 = pd.read_csv("results/table_1_3.csv").set_index("model")
    for model, run in {"fine-tuned encoder": "finetune_lr0.001", "supervised baseline": "baseline_lr0.001",
                       "ResNet-18 (pretrained reference)": "resnet18_lr3e-05",
                       "linear probe": "probe_linear_lr0.003", "mlp probe": "probe_mlp_lr0.001_h256"}.items():
        update(f"{RUNS}/{run}.json", {"test_acc": float(t13.loc[model, "test_acc"]),
                                      "test_f1": float(t13.loc[model, "test_f1"])})


if __name__ == "__main__":
    main()
