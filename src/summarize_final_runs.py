"""
Summary of the final U-Net runs and the kernel x learning-rate sensitivity grid
==============================================================================
Reads the runs made by src/run_final_and_grid.sh:
    experiments/*_unet_final_s<seed>                    all 20 folds, fixed epochs
    experiments/*_unet_grid_k<K>_lr<LR>_s<seed>         5 folds, fixed epochs

Writes to experiments/final_summary/:
    final_per_participant.csv   metrics per participant and seed
    final_table.csv             per metric: mean, median and std over participants (seeds averaged first),
                                and the std of the per-seed means (seed-to-seed spread)
    grid_table.csv              per K, LR, seed: metrics averaged over the 5 participants
    grid_heatmap.pdf            mean R^2 (x, z, magnitude) per K and LR

Run from the repo root:
    PROJECT_ROOT=$PWD PYTHONPATH=$PWD python src/summarize_final_runs.py
"""

import os
import re
import glob

import numpy as np
import pandas as pd
import catppuccin
import matplotlib as mpl
mpl.use("Agg")
mpl.style.use(catppuccin.PALETTE.mocha.identifier)
import matplotlib.pyplot as plt

OUT_DIR = os.path.join("experiments", "final_summary")
METRICS = [f"{m}_{a}" for a in ["x", "y", "z", "mag"] for m in ["r2", "nrmse", "corr", "rmse"]]


def load_run(run_dir):
    rows = []
    for csv in sorted(glob.glob(os.path.join(run_dir, "evaluation", "*", "evaluation_benchmarks.csv"))):
        row = pd.read_csv(csv).iloc[-1]
        rows.append({"participant": os.path.basename(os.path.dirname(csv)), **row[METRICS].to_dict()})
    return pd.DataFrame(rows)


def summarize_final():
    frames = []
    for run_dir in sorted(glob.glob(os.path.join("experiments", "*_unet_final_s*"))):
        seed = int(re.search(r"_s(\d+)$", run_dir).group(1))
        run = load_run(run_dir)
        if not run.empty:
            frames.append(run.assign(seed=seed))
    if not frames:
        print("No final runs found")
        return
    runs = pd.concat(frames)
    runs.to_csv(os.path.join(OUT_DIR, "final_per_participant.csv"), index=False)

    per_participant = runs.groupby("participant")[METRICS].mean()
    per_seed = runs.groupby("seed")[METRICS].mean()
    table = pd.DataFrame({"mean": per_participant.mean(), "median": per_participant.median(),
                          "std": per_participant.std(ddof=0), "seed_std": per_seed.std(ddof=0)})
    table.index.name = "metric"
    table.to_csv(os.path.join(OUT_DIR, "final_table.csv"))
    print(f"Final runs: seeds {sorted(runs.seed.unique())}, {runs.participant.nunique()} participants")
    print(table.round(3).to_string())


def summarize_grid():
    rows = []
    for run_dir in sorted(glob.glob(os.path.join("experiments", "*_unet_grid_*"))):
        k, lr, seed = re.search(r"grid_k(\d+)_lr([\de.-]+)_s(\d+)$", run_dir).groups()
        run = load_run(run_dir)
        if run.empty:
            continue
        rows.append({"kernel_size": int(k), "learning_rate": float(lr), "seed": int(seed),
                     "n_participants": len(run), **run[METRICS].mean().to_dict()})
    if not rows:
        print("No grid runs found")
        return
    grid = pd.DataFrame(rows).sort_values(["kernel_size", "learning_rate", "seed"])
    grid = grid[grid.n_participants == grid.n_participants.max()]  # skip runs that are still training
    grid.to_csv(os.path.join(OUT_DIR, "grid_table.csv"), index=False)
    mean = grid.groupby(["kernel_size", "learning_rate"])[METRICS].mean()
    spread = grid.groupby(["kernel_size", "learning_rate"])[METRICS].std(ddof=0)
    print("\nGrid (mean over participants and seeds):")
    print(mean[["r2_x", "r2_z", "r2_mag", "corr_mag"]].round(3).to_string())
    print("Seed spread (std of the two seeds), mean over grid points:")
    print(spread[["r2_x", "r2_z", "r2_mag"]].mean().round(3).to_string())

    kernels = sorted(grid.kernel_size.unique())
    rates = sorted(grid.learning_rate.unique())
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, (metric, title) in zip(axes, [("r2_x", "R² x"), ("r2_z", "R² z"), ("r2_mag", "R² magnitude")]):
        values = np.array([[mean.loc[(k, lr), metric] for lr in rates] for k in kernels])
        image = ax.imshow(values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
        for i in range(len(kernels)):
            for j in range(len(rates)):
                ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center",
                        color="black" if values[i, j] > 0.5 else "white", fontsize=11)
        ax.set_xticks(range(len(rates)), [f"{lr:g}" for lr in rates])
        ax.set_yticks(range(len(kernels)), kernels)
        ax.set_xlabel("Learning rate")
        ax.set_title(title)
        ax.grid(False)
    axes[0].set_ylabel("Kernel size")
    fig.colorbar(image, ax=axes, shrink=0.85)
    fig.savefig(os.path.join(OUT_DIR, "grid_heatmap.pdf"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    summarize_final()
    summarize_grid()
