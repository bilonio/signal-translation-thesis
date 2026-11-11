"""
Xsens-trained U-Net (RightForeArm -> RightLowerLeg) tested directly on SENS recordings
======================================================================================
No training on SENS data: every fold model of a u_net.py run (each trained on 19 Xsens
participants) translates the SENS forearm signal, and the result is compared with the
real SENS lower-leg signal. Reported for the ensemble (mean of all fold models) and as
mean/std over the individual fold models, on all windows and on walking windows only.

Run from the repo root:
    PROJECT_ROOT=$PWD PYTHONPATH=$PWD python sens-motion/src/test_unet.py
"""

import os
import glob
import json

import numpy as np
import pandas as pd
import catppuccin
import matplotlib as mpl
from matplotlib import pyplot as plt
from keras.models import load_model

from src.utils import load_config, physical_metrics
from src.compare_event_routes import translate

mpl.style.use(catppuccin.PALETTE.mocha.identifier)

# ─────────────────────────────────────────────
# Settings
# ─────────────────────────────────────────────
UNET_RUN = None  # e.g. "experiments/2026-10-08_204050_unet"; None = most recent *_unet run
PARTICIPANT = "bill"
SESSIONS = ["2026-03-16T160000", "2026-03-17T090000", "2026-03-19T154500"]
EVAL_WINDOW = 256         # metrics are computed on non-overlapping windows of this length
WALKING_LEG_STD = 2.0     # a window counts as walking if the leg z acceleration std exceeds this (m/s^2)
MAX_LAG = 10              # lag diagnostic: largest time shift tried, in samples (about one stride)

INPUT = [f"sensorFreeAcceleration_RightForeArm_{a}" for a in "xyz"]
OUTPUT = [f"sensorFreeAcceleration_RightLowerLeg_{a}" for a in "xyz"]

project_root = os.getenv("PROJECT_ROOT")
sens_data_dir = os.path.join(project_root, "sens-motion", "data", PARTICIPANT)
results_dir = os.path.join(project_root, "sens-motion", "test_results")
plot_dir = os.path.join(project_root, "sens-motion", "test_plots")


def fold_scalers(unet_run, cfg):
    """
    MinMax scalers of every fold. Newer u_net.py runs save them; for older runs they are
    recomputed as u_net.py fitted them (min/max over the windows of the other participants).
    """
    participants = cfg["study_metadata"]["all_participants"]
    saved = {pid: os.path.join(unet_run, "model_weights", pid, "scalers.json") for pid in participants}
    if all(os.path.exists(path) for path in saved.values()):
        return {pid: json.load(open(path)) for pid, path in saved.items()}

    size, step = cfg["dataset"]["parameters"]["window_size"], cfg["dataset"]["parameters"]["step_size"]
    per_participant = {}
    for pid in participants:
        mins, maxs = [], []
        for course in cfg["study_metadata"]["courses"]:
            path = os.path.join(project_root, "data", pid, course, "preprocessed_xsens.csv")
            if not os.path.exists(path):
                continue
            values = pd.read_csv(path, usecols=INPUT + OUTPUT)[INPUT + OUTPUT].values
            covered = values[:(len(values) - size) // step * step + size]  # samples inside full windows
            mins.append(covered.min(0))
            maxs.append(covered.max(0))
        per_participant[pid] = (np.min(mins, 0), np.max(maxs, 0))

    scalers = {}
    for pid in participants:
        lo = np.min([per_participant[p][0] for p in participants if p != pid], 0)
        hi = np.max([per_participant[p][1] for p in participants if p != pid], 0)
        scalers[pid] = {"X_min": lo[:3].tolist(), "X_max": hi[:3].tolist(),
                        "Y_min": lo[3:].tolist(), "Y_max": hi[3:].tolist(), "feature_range": [-1, 1]}
    return scalers


def to_windows(signal, size=EVAL_WINDOW):
    n = len(signal) // size
    return signal[:n * size].reshape(n, size, signal.shape[-1])


def axis_correlation(true, pred):
    """Waveform correlation between every true axis (rows) and every predicted axis (columns)."""
    true = to_windows(true); pred = to_windows(pred)
    true = (true - true.mean(1, keepdims=True)).reshape(-1, 3)
    pred = (pred - pred.mean(1, keepdims=True)).reshape(-1, 3)
    return np.array([[np.corrcoef(true[:, i], pred[:, j])[0, 1] for j in range(3)] for i in range(3)])


def best_lag(true, pred, max_lag=MAX_LAG):
    """
    Diagnostic for a timing offset between the SENS forearm and leg sensors: shifts the
    prediction by -max_lag..max_lag samples and returns the lag (prediction delayed by `lag`)
    with the highest waveform correlation of the acceleration magnitude.
    Gait is periodic, so lags one stride apart give similar correlations.
    """
    results = {}
    for lag in range(-max_lag, max_lag + 1):
        t, p = shift(true, pred, lag)
        results[lag] = physical_metrics(to_windows(t), to_windows(p))["corr_mag"]
    lag = max(results, key=results.get)
    return lag, results[lag], results[0]


def shift(true, pred, lag):
    """Pairs true[t] with pred[t - lag]."""
    return (true[lag:], pred[:len(pred) - lag]) if lag >= 0 else (true[:lag], pred[-lag:])


def plot_session(session, true, pred):
    # Most active walking window
    windows_true, windows_pred = to_windows(true), to_windows(pred)
    idx = int(np.argmax(windows_true[:, :, 2].std(axis=1)))
    plt.figure(figsize=(12, 8))
    labels = ["x", "y", "z", "magnitude"]
    for i, label in enumerate(labels):
        plt.subplot(4, 1, i + 1)
        if i == 0:
            plt.title(f"Xsens U-Net ensemble on SENS {session} (window {idx})")
        t = np.linalg.norm(windows_true[idx], axis=1) if i == 3 else windows_true[idx, :, i]
        p = np.linalg.norm(windows_pred[idx], axis=1) if i == 3 else windows_pred[idx, :, i]
        plt.plot(t, label=f"True RLL {label}")
        plt.plot(p, label=f"Predicted RLL {label}")
        plt.legend(loc="upper right")
    plt.tight_layout()
    os.makedirs(plot_dir, exist_ok=True)
    plt.savefig(os.path.join(plot_dir, f"xsens_unet_on_sens_{session}.pdf"))
    plt.close()


def main():
    unet_run = UNET_RUN or sorted(glob.glob(os.path.join(project_root, "experiments", "*_unet")))[-1]
    cfg = load_config(os.path.join(unet_run, "config_used.yaml"))
    if (cfg["features"]["input_features"], cfg["features"]["output_features"]) != (INPUT, OUTPUT):
        raise ValueError(f"{unet_run} is not a RightForeArm -> RightLowerLeg U-Net run")
    size, step = cfg["dataset"]["parameters"]["window_size"], cfg["dataset"]["parameters"]["step_size"]
    print(f"U-Net run: {unet_run}")

    participants = [pid for pid in cfg["study_metadata"]["all_participants"]
                    if os.path.exists(os.path.join(unet_run, "model_weights", pid, "unet_model.h5"))]
    models = {pid: load_model(os.path.join(unet_run, "model_weights", pid, "unet_model.h5"), compile=False)
              for pid in participants}
    scalers = fold_scalers(unet_run, cfg)
    print(f"Loaded {len(models)} fold models")

    rows = []
    for session in SESSIONS:
        df = pd.read_csv(os.path.join(sens_data_dir, session, "merged_with_magnitude.csv"))
        fs = 1000 / np.median(np.diff(df["time"].values))
        x_forearm, y_leg = df[INPUT].values.astype(np.float32), df[OUTPUT].values.astype(np.float32)

        predictions = {pid: translate(models[pid], scalers[pid], x_forearm, size, step) for pid in participants}
        ensemble = np.mean(list(predictions.values()), axis=0)

        true_windows = to_windows(y_leg)
        walking = true_windows[:, :, 2].std(axis=1) > WALKING_LEG_STD
        for subset, mask in (("all", np.ones(len(true_windows), bool)), ("walking", walking)):
            ensemble_metrics = physical_metrics(true_windows[mask], to_windows(ensemble)[mask])
            rows.append({"session": session, "subset": subset, "model": "ensemble", "windows": int(mask.sum()),
                         **ensemble_metrics})
            fold_metrics = pd.DataFrame([physical_metrics(true_windows[mask], to_windows(p)[mask])
                                         for p in predictions.values()])
            rows.append({"session": session, "subset": subset, "model": "fold_mean", "windows": int(mask.sum()),
                         **fold_metrics.mean().to_dict()})
            rows.append({"session": session, "subset": subset, "model": "fold_std", "windows": int(mask.sum()),
                         **fold_metrics.std().to_dict()})

        # Diagnostic only: metrics after removing the best time shift between prediction and truth
        lag, corr_best, corr_zero = best_lag(y_leg, ensemble)
        t_shifted, p_shifted = shift(y_leg, ensemble, lag)
        rows.append({"session": session, "subset": "all", "model": f"ensemble_shifted_{lag:+d}",
                     "windows": len(to_windows(t_shifted)), "lag_samples": lag, "lag_ms": lag * 1000 / fs,
                     **physical_metrics(to_windows(t_shifted), to_windows(p_shifted))})

        print(f"\n{session}: {len(df) / fs / 60:.0f} min at {fs:.1f} Hz, {walking.sum()}/{len(walking)} walking windows")
        print("  Waveform correlation, true axis (rows) vs ensemble-predicted axis (columns), all windows:")
        print("  " + np.array2string(axis_correlation(y_leg, ensemble), precision=2).replace("\n", "\n  "))
        print(f"  Lag diagnostic: magnitude corr {corr_zero:.2f} at lag 0, {corr_best:.2f} with the prediction "
              f"shifted by {lag:+d} samples ({lag * 1000 / fs:+.0f} ms)")
        plot_session(session, y_leg, ensemble)

    results = pd.DataFrame(rows)
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, "xsens_unet_on_sens.csv")
    results.to_csv(results_path, index=False)

    key = ["windows", "r2_x", "r2_y", "r2_z", "r2_mag", "corr_x", "corr_y", "corr_z", "corr_mag", "rmse", "rmse_mag"]
    pd.set_option("display.width", 220)
    print("\nEnsemble of Xsens fold models on SENS:")
    print(results[results.model == "ensemble"].set_index(["session", "subset"])[key].round(2).to_string())
    print("\nIndividual fold models (mean over folds), walking windows:")
    print(results[(results.model == "fold_mean") & (results.subset == "walking")].set_index("session")[key].round(2).to_string())
    print("\nDiagnostic: ensemble after the best time shift (not a valid result, shows the effect of a sensor timing offset):")
    print(results[results.model.str.startswith("ensemble_shifted")].set_index(["session", "model"])[key].round(2).to_string())

    # Reference: U-Net trained on SENS itself (train_unet.py), if available
    reference = os.path.join(project_root, "sens-motion", "train_plots", "unet_fold_metrics.csv")
    if os.path.exists(reference):
        ref = pd.read_csv(reference).set_index("val_session")
        cols = [c for c in ("r2_x", "r2_y", "r2_z", "corr_x", "corr_y", "corr_z") if c in ref.columns]
        print("\nReference, U-Net trained on SENS (train_unet.py, all windows):")
        print(ref[cols].round(2).to_string())
    print(f"\nResults saved to: {results_path}")


if __name__ == "__main__":
    main()
