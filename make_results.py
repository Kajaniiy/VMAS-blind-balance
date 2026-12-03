import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

csv_path, out_dir = sys.argv[1], sys.argv[2]
df = pd.read_csv(csv_path).drop_duplicates(subset=["ckpt", "p", "k"], keep="last")

def label(path):
    if "b2mix" in path: return "B2-mix"
    if "/v1_" in path: return "V1"
    if "/b0_" in path: return "B0"
    return None

df["method"] = df["ckpt"].map(label)
df["seed"] = df["ckpt"].str.extract(r"seed(\d)")[0]
df["train_p"] = df["ckpt"].str.extract(r"b2p([0-9.]+)_seed")[0].astype(float)
df.loc[df["method"] == "B0", "train_p"] = 0.0

print("start distance per method (should be identical):")
print(df.groupby(df["method"].fillna("per-p"))["start_dist"].agg(["min", "max"]))

methods = ["B0", "B2-mix", "V1"]
colors = {"B0": "tab:gray", "B2-mix": "tab:blue", "V1": "tab:red"}
styles = {"0": "-", "1": "--", "2": ":"}
ks = sorted(df["k"].unique())
ps = sorted(df["p"].unique())
idx = {p: i for i, p in enumerate(ps)}
metrics = [("drop", "drop rate"), ("ret", "mean return")]

fig, axes = plt.subplots(2, len(ks), figsize=(5 * len(ks), 7), squeeze=False)
for j, k in enumerate(ks):
    for i, (col, name) in enumerate(metrics):
        ax = axes[i][j]
        for m in methods:
            for s in ("0", "1", "2"):
                d = df[(df["method"] == m) & (df["seed"] == s) & (df["k"] == k)].sort_values("p")
                if len(d):
                    ax.plot(d["p"].map(idx), d[col], styles[s], color=colors[m],
                            marker="o", markersize=3, label=f"{m} seed {s}")
        ax.set_xticks(range(len(ps)))
        ax.set_xticklabels([str(p) for p in ps], rotation=45)
        ax.set_xlabel("blind probability p")
        ax.set_ylabel(name)
        ax.set_title(f"k = {int(k)}")
axes[0][0].legend(fontsize=7)
fig.tight_layout()
fig.savefig(f"{out_dir}/main.png", dpi=150)

for col, name in metrics:
    fig, axes = plt.subplots(1, len(ks), figsize=(5.5 * len(ks), 4), squeeze=False)
    for j, k in enumerate(ks):
        ax = axes[0][j]
        sub = df[df["train_p"].notna() & (df["seed"] == "0") & (df["k"] == k)]
        if sub.empty:
            continue
        rows = sorted(sub["train_p"].unique())
        cols = sorted(sub["p"].unique())
        M = [[sub[(sub["train_p"] == r) & (sub["p"] == c)][col].mean() for c in cols] for r in rows]
        mix = df[(df["method"] == "B2-mix") & (df["seed"] == "0") & (df["k"] == k)].set_index("p")[col]
        M.append([mix.get(c, np.nan) for c in cols])
        M = np.array(M)
        im = ax.imshow(M, aspect="auto")
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([str(c) for c in cols], rotation=45)
        ax.set_yticks(range(len(rows) + 1))
        ax.set_yticklabels(["B0 (no faults)" if r == 0 else f"train p={r}" for r in rows] + ["B2-mix"])
        ax.set_xlabel("test p")
        ax.set_title(f"{name}, k = {int(k)} (seed 0)")
        for a in range(M.shape[0]):
            for b in range(M.shape[1]):
                ax.text(b, a, f"{M[a, b]:.3f}" if col == "drop" else f"{M[a, b]:.1f}",
                        ha="center", va="center", fontsize=7, color="w")
        fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/heatmap_{col}.png", dpi=150)

print("\nKey cells (values listed for seeds 0, 1, 2 in that order):")
for p, k in [(0.0, 10), (0.05, 10), (0.05, 20), (0.2, 10), (0.2, 20)]:
    for m in methods:
        d = df[(df["method"] == m) & (df["p"] == p) & (df["k"] == k)].sort_values("seed")
        print(f"p={p} k={int(k)} {m:7s} drop {list(d['drop'].round(3))} return {list(d['ret'].round(1))}")