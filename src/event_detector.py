"""
Gait event detection (initial contact / toe off) from tri-axial acceleration
============================================================================
A per-sample detector: the U-Net from core.py maps an acceleration window to two
likelihood curves (IC, TO). It is trained on Gaussian-smoothed insole events with an
MSE loss, and events are extracted from the curves with peak detection.

Evaluation is leave-one-subject-out on the continuous recordings of the held-out
participant, against the insole events (insoles_<side>Foot_is_step / _is_lifted).
Models are trained for a fixed number of epochs (no epoch selection on the test participant).

Run from the repo root:
    PROJECT_ROOT=$PWD PYTHONPATH=$PWD python src/event_detector.py
"""

import os
import json
import shutil
from datetime import datetime

import numpy as np
import pandas as pd
import tensorflow as tf
from scipy.signal import find_peaks

from src.utils import load_config, load_data_from_csv, save_metrics
from src.core import build_unet

# ─────────────────────────────────────────────
# Settings
# ─────────────────────────────────────────────
SEGMENT = "RightForeArm"   # sensor used as input, e.g. "RightLowerLeg" or "RightForeArm"
SIDE = "Right"              # foot whose events are detected
SIGMA_S = 0.08              # width of the Gaussian event targets, in seconds
PEAK_HEIGHT = 0.3           # minimum likelihood for a peak to count as an event
MIN_EVENT_DISTANCE_S = 0.5  # minimum time between two events of the same type
TOLERANCE_MS = 80           # a detected event matches a true event if within this time

EVENTS = {"IC": f"insoles_{SIDE}Foot_is_step", "TO": f"insoles_{SIDE}Foot_is_lifted"}


# ─────────────────────────────────────────────
# 1. DATA
# ─────────────────────────────────────────────

def sampling_rate(df):
    # From the time column (ms), so it always matches the preprocessed data
    return 1000 / np.median(np.diff(df["time"].values))


def load_recordings(participant_id, courses, segment=SEGMENT):
    """
    Loads the continuous recordings of one participant.

    Returns:
        list of (x, events, fs): x (n, 3) acceleration, events (n, 2) bool [IC, TO], fs in Hz
    """
    acc_cols = [f"sensorFreeAcceleration_{segment}_{axis}" for axis in "xyz"]
    recordings = []
    for course in courses:
        df = load_data_from_csv(participant_id, course, "preprocessed_xsens.csv")
        if df is None:
            continue
        x = df[acc_cols].values.astype(np.float32)
        events = df[list(EVENTS.values())].values.astype(bool)
        recordings.append((x, events, sampling_rate(df)))
    return recordings


def events_to_targets(events, fs, sigma_s=SIGMA_S):
    """Turns binary event columns (n, 2) into Gaussian likelihood targets (n, 2)."""
    t = np.arange(len(events))
    sigma = sigma_s * fs
    targets = np.zeros(events.shape, dtype=np.float32)
    for channel in range(events.shape[1]):
        for e in np.where(events[:, channel])[0]:
            targets[:, channel] = np.maximum(targets[:, channel], np.exp(-0.5 * ((t - e) / sigma) ** 2))
    return targets


def make_windows(recordings, window_size, step_size):
    """Cuts every recording into windows; windows never cross recording boundaries."""
    X, Y = [], []
    for x, events, fs in recordings:
        y = events_to_targets(events, fs)
        for start in range(0, len(x) - window_size + 1, step_size):
            X.append(x[start:start + window_size])
            Y.append(y[start:start + window_size])
    return np.array(X), np.array(Y)


# ─────────────────────────────────────────────
# 2. MODEL
# ─────────────────────────────────────────────

def build_detector(window_size, kernel_size, learning_rate):
    model = build_unet((window_size, 3), kernel_size=kernel_size, output_channels=2)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate), loss="mse")
    return model


def predict_continuous(model, x, scaler, window_size, step_size):
    """
    Event likelihoods for a whole recording: predicts overlapping windows and
    averages them where they overlap.

    Args:
        x: (n, 3) acceleration in physical units
        scaler: {"mean": [...], "std": [...]} from the training data
    Returns:
        (n, 2) likelihood curves [IC, TO]
    """
    n = len(x)
    if n < window_size:
        return np.zeros((n, 2))
    x = (x - np.array(scaler["mean"])) / np.array(scaler["std"])
    starts = list(range(0, n - window_size + 1, step_size))
    if starts[-1] != n - window_size:
        starts.append(n - window_size)  # cover the end of the recording
    predictions = model.predict(np.stack([x[s:s + window_size] for s in starts]), verbose=0)

    summed, counts = np.zeros((n, 2)), np.zeros((n, 1))
    for start, prediction in zip(starts, predictions):
        summed[start:start + window_size] += prediction
        counts[start:start + window_size] += 1
    return summed / counts


def detect_events(likelihood, fs, height=PEAK_HEIGHT, min_distance_s=MIN_EVENT_DISTANCE_S):
    """Sample indices of IC and TO events from the likelihood curves."""
    distance = max(1, int(min_distance_s * fs))
    return {name: find_peaks(likelihood[:, channel], height=height, distance=distance)[0]
            for channel, name in enumerate(EVENTS)}


# ─────────────────────────────────────────────
# 3. EVALUATION
# ─────────────────────────────────────────────

def match_events(predicted, true, tolerance):
    """
    One-to-one matching of predicted to true events (nearest within the tolerance, in samples).

    Returns:
        dict true index -> matched predicted index
    """
    matches, used = {}, set()
    for t in true:
        candidates = [p for p in predicted if abs(p - t) <= tolerance and p not in used]
        if candidates:
            p = min(candidates, key=lambda p: abs(p - t))
            matches[t] = p
            used.add(p)
    return matches


def evaluate_recording(detected, events, fs, tolerance_ms=TOLERANCE_MS):
    """
    Compares detected events with the true events of one recording.

    Returns:
        dict with counts and signed errors (ms) per event type, plus stance and stride time errors (ms)
    """
    tolerance = max(1, int(round(tolerance_ms / 1000 * fs)))
    result, matches = {}, {}
    for channel, name in enumerate(EVENTS):
        true = np.where(events[:, channel])[0]
        matches[name] = match_events(detected[name], true, tolerance)
        result[name] = {"tp": len(matches[name]), "n_pred": len(detected[name]), "n_true": len(true),
                        "errors_ms": [(p - t) / fs * 1000 for t, p in matches[name].items()]}

    # Stance (IC -> next TO) and stride (IC -> next IC) time, for strides whose events were all detected
    true_ic, true_to = np.where(events[:, 0])[0], np.where(events[:, 1])[0]
    stance_errors, stride_errors = [], []
    for ic, next_ic in zip(true_ic[:-1], true_ic[1:]):
        to = true_to[(true_to > ic) & (true_to < next_ic)]
        if len(to) and ic in matches["IC"] and to[0] in matches["TO"]:
            stance_errors.append(((matches["TO"][to[0]] - matches["IC"][ic]) - (to[0] - ic)) / fs * 1000)
        if ic in matches["IC"] and next_ic in matches["IC"]:
            stride_errors.append(((matches["IC"][next_ic] - matches["IC"][ic]) - (next_ic - ic)) / fs * 1000)
    result["stance_errors_ms"] = stance_errors
    result["stride_errors_ms"] = stride_errors
    return result


def summarize(results, fs):
    """Detection and timing metrics for one participant, from the results of all its recordings."""
    metrics = {}
    for name in EVENTS:
        tp = sum(r[name]["tp"] for r in results)
        n_pred = sum(r[name]["n_pred"] for r in results)
        n_true = sum(r[name]["n_true"] for r in results)
        errors = np.concatenate([r[name]["errors_ms"] for r in results]) if tp else np.array([np.nan])
        recall = tp / n_true if n_true else np.nan
        precision = tp / n_pred if n_pred else np.nan
        metrics[f"{name}_recall"] = recall
        metrics[f"{name}_precision"] = precision
        metrics[f"{name}_f1"] = 2 * recall * precision / (recall + precision) if recall + precision else 0.0
        metrics[f"{name}_mean_abs_error_ms"] = float(np.mean(np.abs(errors)))
        metrics[f"{name}_mean_error_ms"] = float(np.mean(errors))  # + = detected late
        # At low sampling rates errors come in whole samples: share detected on exactly the right sample
        metrics[f"{name}_exact_sample_%"] = float(100 * np.mean(np.abs(errors) < 0.5 * 1000 / fs))
    for name in ("stance", "stride"):
        errors = np.concatenate([r[f"{name}_errors_ms"] for r in results])
        metrics[f"{name}_time_mean_abs_error_ms"] = float(np.mean(np.abs(errors))) if len(errors) else np.nan
        metrics[f"{name}_time_mean_error_ms"] = float(np.mean(errors)) if len(errors) else np.nan
    return metrics


# ─────────────────────────────────────────────
# 4. LEAVE-ONE-SUBJECT-OUT
# ─────────────────────────────────────────────

def main():
    cfg = load_config()
    participants = cfg["study_metadata"]["all_participants"]
    courses = cfg["study_metadata"]["courses"]
    window_size = cfg["dataset"]["parameters"]["window_size"]
    step_size = cfg["dataset"]["parameters"]["step_size"]
    epochs = cfg["training"]["epochs"]
    batch_size = cfg["training"]["batch_size"]
    learning_rate = cfg["training"]["learning_rate"]
    kernel_size = cfg["model"]["parameters"]["kernel_size"]

    run_dir = os.path.join("experiments", f"{datetime.now().strftime('%Y-%m-%d_%H%M%S')}_event_detector_{SEGMENT}")
    os.makedirs(run_dir, exist_ok=True)

    recordings = {pid: load_recordings(pid, courses) for pid in participants}

    all_metrics = []
    for participant_id in participants:
        train = [r for pid in participants if pid != participant_id for r in recordings[pid]]
        X_train, Y_train = make_windows(train, window_size, step_size)

        # Standardize each axis with the training data only
        scaler = {"mean": X_train.mean(axis=(0, 1)).tolist(), "std": X_train.std(axis=(0, 1)).tolist()}
        X_train = (X_train - np.array(scaler["mean"])) / np.array(scaler["std"])

        model = build_detector(window_size, kernel_size, learning_rate)
        history = model.fit(X_train, Y_train, epochs=epochs, batch_size=batch_size, verbose=2)

        # Evaluate on the continuous recordings of the held-out participant
        results = []
        for x, events, fs in recordings[participant_id]:
            likelihood = predict_continuous(model, x, scaler, window_size, step_size)
            results.append(evaluate_recording(detect_events(likelihood, fs), events, fs))
        metrics = summarize(results, fs)
        print(f"{participant_id}: " + ", ".join(f"{k}={v:.3f}" for k, v in metrics.items()))
        all_metrics.append({"pid": participant_id, **metrics})

        # Save the model, its scaler and training history so it can be applied to other signals
        weights_dir = os.path.join(run_dir, "model_weights", participant_id)
        os.makedirs(weights_dir, exist_ok=True)
        model.save(os.path.join(weights_dir, "event_detector.h5"))
        with open(os.path.join(weights_dir, "scaler.json"), "w") as f:
            json.dump(scaler, f)
        pd.DataFrame(history.history).to_csv(os.path.join(weights_dir, "history.csv"), index=False)

    # Per-participant metrics and summary over participants
    df = pd.DataFrame(all_metrics)
    os.makedirs(os.path.join(run_dir, "evaluation"), exist_ok=True)
    df.to_csv(os.path.join(run_dir, "evaluation", "per_participant.csv"), index=False)

    values = df.drop(columns="pid")
    summary = {"metric": list(values.columns),
               "mean": values.mean().tolist(), "median": values.median().tolist(), "std": values.std().tolist(),
               "q1": values.quantile(0.25).tolist(), "q3": values.quantile(0.75).tolist()}
    save_metrics(summary, f"event_detector_{SEGMENT}", run_dir)
    print(values.describe().loc[["mean", "50%", "std"]].round(3).T.to_string())

    shutil.copy("./src/config.yaml", os.path.join(run_dir, "config_used.yaml"))
    with open(os.path.join(run_dir, "detector_settings.json"), "w") as f:
        json.dump({"segment": SEGMENT, "side": SIDE, "sigma_s": SIGMA_S, "peak_height": PEAK_HEIGHT,
                   "min_event_distance_s": MIN_EVENT_DISTANCE_S, "tolerance_ms": TOLERANCE_MS}, f, indent=2)


if __name__ == "__main__":
    main()
