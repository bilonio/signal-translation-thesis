"""
Three-way comparison of gait event detection routes (Xsens, leave-one-subject-out)
==================================================================================
For every held-out participant, using only the models of that participant's fold:

    A. true_leg        leg acceleration                      -> leg event detector
    B. translated_leg  forearm -> U-Net -> translated leg     -> leg event detector
    C. forearm         forearm acceleration                  -> forearm event detector

All routes are scored against the insole events with the metrics of event_detector.py.
Nothing is retrained: the script needs three finished runs in experiments/:
    - event_detector.py with SEGMENT = "RightLowerLeg"
    - event_detector.py with SEGMENT = "RightForeArm"
    - u_net.py with RightForeArm -> RightLowerLeg

Run from the repo root:
    PROJECT_ROOT=$PWD PYTHONPATH=$PWD python src/compare_event_routes.py
"""

import os
import glob
import json
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from keras.models import load_model

from src.utils import load_config, load_data_from_csv, save_metrics
from src.event_detector import load_recordings, predict_continuous, detect_events, evaluate_recording, summarize

# ─────────────────────────────────────────────
# Settings: runs to use (None = the most recent matching run in experiments/)
# ─────────────────────────────────────────────
LEG_DETECTOR_RUN = None
FOREARM_DETECTOR_RUN = None
UNET_RUN = None

ROUTES = ["true_leg", "translated_leg", "forearm"]
# Metrics compared between routes with a paired Wilcoxon test across participants
TEST_METRICS = ["IC_f1", "TO_f1", "IC_mean_abs_error_ms", "TO_mean_abs_error_ms",
                "stance_time_mean_abs_error_ms", "stride_time_mean_abs_error_ms"]


def latest_run(pattern):
    runs = sorted(glob.glob(os.path.join("experiments", pattern)))
    if not runs:
        raise FileNotFoundError(f"No run matching experiments/{pattern}")
    return runs[-1]


def load_detector(run_dir, participant_id):
    weights_dir = os.path.join(run_dir, "model_weights", participant_id)
    model = load_model(os.path.join(weights_dir, "event_detector.h5"), compile=False)
    with open(os.path.join(weights_dir, "scaler.json")) as f:
        scaler = json.load(f)
    return model, scaler


# ─────────────────────────────────────────────
# Translation (U-Net) on continuous recordings
# ─────────────────────────────────────────────

def unet_scalers(unet_run, unet_cfg, participant_id):
    """
    MinMax scalers of the U-Net fold. Newer u_net.py runs save them; for older runs they are
    recomputed exactly as u_net.py fitted them: on all windows of the other participants.
    """
    path = os.path.join(unet_run, "model_weights", participant_id, "scalers.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)

    params = unet_cfg["dataset"]["parameters"]
    size, step = params["window_size"], params["step_size"]
    inp, out = unet_cfg["features"]["input_features"], unet_cfg["features"]["output_features"]
    samples = []
    for pid in unet_cfg["study_metadata"]["all_participants"]:
        if pid == participant_id:
            continue
        for course in unet_cfg["study_metadata"]["courses"]:
            df = load_data_from_csv(pid, course, "preprocessed_xsens.csv")
            if df is None:
                continue
            values = df[inp + out].values
            starts = range(0, len(values) - size + 1, step)  # same windows as windowing.create_windows
            samples.append(np.concatenate([values[s:s + size] for s in starts]))
    samples = np.concatenate(samples)
    n = len(inp)
    return {"X_min": samples[:, :n].min(0).tolist(), "X_max": samples[:, :n].max(0).tolist(),
            "Y_min": samples[:, n:].min(0).tolist(), "Y_max": samples[:, n:].max(0).tolist(),
            "feature_range": [-1, 1]}


def translate(unet, scalers, x_forearm, window_size, step_size):
    """Forearm acceleration (n, 3) in m/s^2 -> translated leg acceleration (n, 3) in m/s^2."""
    lo, hi = scalers["feature_range"]
    x_min, x_max = np.array(scalers["X_min"]), np.array(scalers["X_max"])
    y_min, y_max = np.array(scalers["Y_min"]), np.array(scalers["Y_max"])
    x = lo + (x_forearm - x_min) / (x_max - x_min) * (hi - lo)

    # Overlapping windows, averaged where they overlap
    n = len(x)
    starts = list(range(0, n - window_size + 1, step_size))
    if starts[-1] != n - window_size:
        starts.append(n - window_size)
    predictions = unet.predict(np.stack([x[s:s + window_size] for s in starts]), verbose=0)
    summed, counts = np.zeros((n, predictions.shape[-1])), np.zeros((n, 1))
    for start, prediction in zip(starts, predictions):
        summed[start:start + window_size] += prediction
        counts[start:start + window_size] += 1
    y = summed / counts
    return y_min + (y - lo) / (hi - lo) * (y_max - y_min)


# ─────────────────────────────────────────────
# Comparison
# ─────────────────────────────────────────────

def main():
    leg_run = LEG_DETECTOR_RUN or latest_run("*_event_detector_RightLowerLeg")
    forearm_run = FOREARM_DETECTOR_RUN or latest_run("*_event_detector_RightForeArm")
    unet_run = UNET_RUN or latest_run("*_unet")
    print(f"Leg detector:     {leg_run}\nForearm detector: {forearm_run}\nU-Net:            {unet_run}")

    leg_cfg = load_config(os.path.join(leg_run, "config_used.yaml"))
    forearm_cfg = load_config(os.path.join(forearm_run, "config_used.yaml"))
    unet_cfg = load_config(os.path.join(unet_run, "config_used.yaml"))
    expected = ([f"sensorFreeAcceleration_RightForeArm_{a}" for a in "xyz"],
                [f"sensorFreeAcceleration_RightLowerLeg_{a}" for a in "xyz"])
    if (unet_cfg["features"]["input_features"], unet_cfg["features"]["output_features"]) != expected:
        raise ValueError(f"{unet_run} is not a RightForeArm -> RightLowerLeg U-Net run")

    courses = load_config()["study_metadata"]["courses"]
    participants = [pid for pid in load_config()["study_metadata"]["all_participants"]
                    if all(os.path.isdir(os.path.join(run, "model_weights", pid)) for run in (leg_run, forearm_run, unet_run))]

    run_dir = os.path.join("experiments", f"{datetime.now().strftime('%Y-%m-%d_%H%M%S')}_event_routes")
    os.makedirs(run_dir, exist_ok=True)

    rows = []
    for participant_id in participants:
        leg_detector, leg_scaler = load_detector(leg_run, participant_id)
        forearm_detector, forearm_scaler = load_detector(forearm_run, participant_id)
        unet = load_model(os.path.join(unet_run, "model_weights", participant_id, "unet_model.h5"), compile=False)
        scalers = unet_scalers(unet_run, unet_cfg, participant_id)

        legs = load_recordings(participant_id, courses, "RightLowerLeg")
        forearms = load_recordings(participant_id, courses, "RightForeArm")

        results = {route: [] for route in ROUTES}
        for (x_leg, events, fs), (x_forearm, _, _) in zip(legs, forearms):
            x_translated = translate(unet, scalers, x_forearm, unet_cfg["dataset"]["parameters"]["window_size"],
                                     unet_cfg["dataset"]["parameters"]["step_size"])
            inputs = {"true_leg": (x_leg, leg_detector, leg_scaler, leg_cfg),
                      "translated_leg": (x_translated, leg_detector, leg_scaler, leg_cfg),
                      "forearm": (x_forearm, forearm_detector, forearm_scaler, forearm_cfg)}
            for route, (x, detector, scaler, cfg) in inputs.items():
                params = cfg["dataset"]["parameters"]
                likelihood = predict_continuous(detector, x, scaler, params["window_size"], params["step_size"])
                results[route].append(evaluate_recording(detect_events(likelihood, fs), events, fs))

        for route in ROUTES:
            rows.append({"pid": participant_id, "route": route, **summarize(results[route], fs)})
        print(participant_id + "  " + "  ".join(
            f"{route}: IC_f1={rows[-3 + i]['IC_f1']:.3f} TO_f1={rows[-3 + i]['TO_f1']:.3f}" for i, route in enumerate(ROUTES)))

    df = pd.DataFrame(rows)
    os.makedirs(os.path.join(run_dir, "evaluation"), exist_ok=True)
    df.to_csv(os.path.join(run_dir, "evaluation", "per_participant.csv"), index=False)

    # Summary per route
    for route in ROUTES:
        values = df[df.route == route].drop(columns=["pid", "route"])
        summary = {"metric": list(values.columns),
                   "mean": values.mean().tolist(), "median": values.median().tolist(), "std": values.std().tolist(),
                   "q1": values.quantile(0.25).tolist(), "q3": values.quantile(0.75).tolist()}
        save_metrics(summary, route, run_dir)
    print("\nMean over participants:")
    print(df.groupby("route")[TEST_METRICS].mean().loc[ROUTES].round(3).T.to_string())

    # Paired Wilcoxon signed-rank tests across participants
    tests = []
    pivot = {route: df[df.route == route].set_index("pid") for route in ROUTES}
    for a, b in [("translated_leg", "forearm"), ("translated_leg", "true_leg"), ("true_leg", "forearm")]:
        for metric in TEST_METRICS:
            diff = (pivot[a][metric] - pivot[b][metric]).dropna()
            p = wilcoxon(diff).pvalue if len(diff) > 0 and np.any(diff != 0) else np.nan
            tests.append({"comparison": f"{a} vs {b}", "metric": metric,
                          "median_difference": diff.median(), "p_value": p, "n": len(diff)})
    tests = pd.DataFrame(tests)
    tests.to_csv(os.path.join(run_dir, "evaluation", "wilcoxon_tests.csv"), index=False)
    print("\nPaired Wilcoxon tests:")
    print(tests.round(4).to_string(index=False))

    with open(os.path.join(run_dir, "runs_used.json"), "w") as f:
        json.dump({"leg_detector": leg_run, "forearm_detector": forearm_run, "unet": unet_run,
                   "participants": participants}, f, indent=2)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--unet-run", default=None, help="U-Net run folder (default: most recent experiments/*_unet)")
    UNET_RUN = parser.parse_args().unet_run or UNET_RUN
    main()
