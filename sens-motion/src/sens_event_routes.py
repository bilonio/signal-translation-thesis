"""
Gait event detection routes on SENS free-living data
====================================================
SENS has no insoles, so the reference are the events detected on the real SENS leg signal.
For every session:

    reference   real SENS leg                                   -> Xsens leg event detector
    translated  SENS forearm -> fine-tuned U-Net -> translated leg -> Xsens leg event detector
    forearm     SENS forearm                                    -> Xsens forearm event detector

The event detectors are the 20 fold models of the Xsens event_detector.py runs; their likelihood
curves are averaged (ensemble), as none of them has seen SENS data. The fine-tuned U-Net of a session
is the one that held out that session in finetune_unet.py (leave-one-session-out).

Because the SENS forearm and leg sensors may be offset in time (~320 ms, see test_unet.py), the
comparison reports offset-robust measures: detection with a wide tolerance, the timing bias separately
from its spread, stance and stride times (both events from the same route, so a constant offset
cancels) and session-level gait parameters. Plausibility of every route is checked with gait
parameters (cadence, valid strides, stance %, stride-time variability).

Run from the repo root:
    PROJECT_ROOT=$PWD PYTHONPATH=$PWD python sens-motion/src/sens_event_routes.py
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

from src.utils import load_config
from src.event_detector import predict_continuous, detect_events, match_events
from src.compare_event_routes import translate
from test_unet import fold_scalers, INPUT, OUTPUT

mpl.style.use(catppuccin.PALETTE.mocha.identifier)

# ─────────────────────────────────────────────
# Settings
# ─────────────────────────────────────────────
LEG_DETECTOR_RUN = None      # None = most recent experiments/*_event_detector_RightLowerLeg
FOREARM_DETECTOR_RUN = None  # None = most recent experiments/*_event_detector_RightForeArm
PARTICIPANT = "bill"
SESSIONS = ["2026-03-16T160000", "2026-03-17T090000", "2026-03-19T154500"]

TOLERANCE_MS = 80            # strict matching (one sample at 12.5 Hz)
WIDE_TOLERANCE_MS = 400      # offset-robust matching; events of one type are ~1 s apart, so still unambiguous
STRIDE_RANGE_S = (0.7, 1.6)  # IC-to-IC intervals in this range count as walking strides
PLOT_SECONDS = 20

ROUTES = ["reference", "translated", "forearm"]

project_root = os.getenv("PROJECT_ROOT")
sens_data_dir = os.path.join(project_root, "sens-motion", "data", PARTICIPANT)
finetuned_dir = os.path.join(project_root, "sens-motion", "models", "finetuned")
results_dir = os.path.join(project_root, "sens-motion", "test_results")
plot_dir = os.path.join(project_root, "sens-motion", "test_plots")


# ─────────────────────────────────────────────
# Models
# ─────────────────────────────────────────────

def latest_run(pattern):
    runs = sorted(glob.glob(os.path.join(project_root, "experiments", pattern)))
    if not runs:
        raise FileNotFoundError(f"No run matching experiments/{pattern}")
    return runs[-1]


def load_detectors(run_dir):
    """All fold models of an event_detector.py run, with their scalers and window settings."""
    cfg = load_config(os.path.join(run_dir, "config_used.yaml"))
    detectors = []
    for weights_dir in sorted(glob.glob(os.path.join(run_dir, "model_weights", "*"))):
        model = load_model(os.path.join(weights_dir, "event_detector.h5"), compile=False)
        with open(os.path.join(weights_dir, "scaler.json")) as f:
            detectors.append((model, json.load(f)))
    params = cfg["dataset"]["parameters"]
    return detectors, params["window_size"], params["step_size"]


def ensemble_events(detectors, window_size, step_size, x, fs):
    """Averages the likelihood curves of all fold detectors, then extracts IC and TO events."""
    likelihood = np.mean([predict_continuous(model, x, scaler, window_size, step_size)
                          for model, scaler in detectors], axis=0)
    return detect_events(likelihood, fs)


def finetune_setup():
    """U-Net run, pretrained fold and forearm delay used by finetune_unet.py."""
    path = os.path.join(results_dir, "finetune_results.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found: run finetune_unet.py first")
    settings = pd.read_csv(path).iloc[0]
    unet_run = settings["unet_run"] if "unet_run" in settings else latest_run("*_unet")
    return unet_run, settings["pretrained_fold"], int(settings.get("forearm_delay_samples", 0))


# ─────────────────────────────────────────────
# Gait parameters and comparison
# ─────────────────────────────────────────────

def gait_parameters(events, fs):
    """
    Plausibility of a set of events: valid walking strides are IC-to-IC intervals within
    STRIDE_RANGE_S that contain exactly one TO.
    """
    ic, to = np.sort(events["IC"]), np.sort(events["TO"])
    stride_times, stance_fractions, candidate = [], [], 0
    for start, end in zip(ic[:-1], ic[1:]):
        duration = (end - start) / fs
        if not STRIDE_RANGE_S[0] <= duration <= STRIDE_RANGE_S[1]:
            continue
        candidate += 1
        inside = to[(to > start) & (to < end)]
        if len(inside) == 1:
            stride_times.append(duration)
            stance_fractions.append((inside[0] - start) / (end - start))
    stride_times = np.array(stride_times)
    intervals = np.diff(ic) / fs
    return {"n_IC": len(ic), "n_TO": len(to),
            # IC-to-IC intervals shorter than a stride: events on both feet or double detections
            "short_IC_interval_%": float(100 * np.mean(intervals < STRIDE_RANGE_S[0])) if len(intervals) else np.nan,
            "walking_strides": candidate,
            "valid_stride_%": 100 * len(stride_times) / candidate if candidate else np.nan,
            # From the mean stride time: at low sampling rates single strides come in whole samples
            "cadence_steps_per_min": float(120 / stride_times.mean()) if len(stride_times) else np.nan,
            "stride_time_ms": float(1000 * stride_times.mean()) if len(stride_times) else np.nan,
            "stride_time_cv_%": float(100 * stride_times.std() / stride_times.mean()) if len(stride_times) else np.nan,
            "stance_%": float(100 * np.mean(stance_fractions)) if stance_fractions else np.nan}


def compare_to_reference(events, reference, fs):
    """Detection, timing bias/spread and stride-level errors of a route against the reference events."""
    strict = max(1, int(round(TOLERANCE_MS / 1000 * fs)))
    wide = max(1, int(round(WIDE_TOLERANCE_MS / 1000 * fs)))
    metrics, wide_matches = {}, {}
    for name in ("IC", "TO"):
        ref = np.sort(reference[name])
        for label, tolerance in (("strict", strict), ("wide", wide)):
            matches = match_events(np.sort(events[name]), ref, tolerance)
            recall = len(matches) / len(ref) if len(ref) else np.nan
            precision = len(matches) / len(events[name]) if len(events[name]) else np.nan
            metrics[f"{name}_f1_{label}"] = 2 * recall * precision / (recall + precision) if recall + precision else 0.0
            if label == "wide":
                wide_matches[name] = matches
                errors = np.array([(p - t) / fs * 1000 for t, p in matches.items()])
                # Bias: constant shift (e.g. a sensor timing offset); spread: timing precision without the shift
                metrics[f"{name}_bias_ms"] = float(errors.mean()) if len(errors) else np.nan
                metrics[f"{name}_spread_ms"] = float(errors.std()) if len(errors) else np.nan

    # Stance and stride time per reference stride: both events come from the same route,
    # so a constant time offset between the sensors cancels out
    ref_ic, ref_to = np.sort(reference["IC"]), np.sort(reference["TO"])
    stride_errors, stance_errors = [], []
    m_ic, m_to = wide_matches["IC"], wide_matches["TO"]
    for start, end in zip(ref_ic[:-1], ref_ic[1:]):
        if not STRIDE_RANGE_S[0] <= (end - start) / fs <= STRIDE_RANGE_S[1]:
            continue
        if start in m_ic and end in m_ic:
            stride_errors.append(((m_ic[end] - m_ic[start]) - (end - start)) / fs * 1000)
        to = ref_to[(ref_to > start) & (ref_to < end)]
        if start in m_ic and len(to) == 1 and to[0] in m_to:
            stance_errors.append(((m_to[to[0]] - m_ic[start]) - (to[0] - start)) / fs * 1000)
    metrics["stride_time_mean_abs_error_ms"] = float(np.mean(np.abs(stride_errors))) if stride_errors else np.nan
    metrics["stance_time_mean_abs_error_ms"] = float(np.mean(np.abs(stance_errors))) if stance_errors else np.nan
    metrics["stance_time_mean_error_ms"] = float(np.mean(stance_errors)) if stance_errors else np.nan
    return metrics


def plot_session(session, leg, events, fs):
    """Leg acceleration magnitude with the events of every route, for the most active stretch."""
    n = int(PLOT_SECONDS * fs)
    magnitude = np.linalg.norm(leg, axis=1)
    starts = range(0, len(leg) - n, n)
    start = max(starts, key=lambda s: magnitude[s:s + n].std())
    t = np.arange(n) / fs
    plt.figure(figsize=(14, 5))
    plt.plot(t, magnitude[start:start + n], color="grey", label="SENS leg |a|")
    markers = {"IC": "v", "TO": "^"}
    offsets = {"reference": 0, "translated": 1.5, "forearm": 3}
    top = magnitude[start:start + n].max()
    for route in ROUTES:
        for name, marker in markers.items():
            idx = events[route][name]
            idx = idx[(idx >= start) & (idx < start + n)] - start
            plt.scatter(idx / fs, np.full(len(idx), top + 1 + offsets[route]), marker=marker,
                        label=f"{route} {name}")
    plt.xlabel("time (s)")
    plt.ylabel("m/s²")
    plt.title(f"SENS {session}: detected events ({PLOT_SECONDS} s of walking)")
    plt.legend(ncol=3, fontsize=7, loc="lower right")
    plt.tight_layout()
    os.makedirs(plot_dir, exist_ok=True)
    plt.savefig(os.path.join(plot_dir, f"sens_events_{session}.pdf"))
    plt.close()


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    leg_run = LEG_DETECTOR_RUN or latest_run("*_event_detector_RightLowerLeg")
    forearm_run = FOREARM_DETECTOR_RUN or latest_run("*_event_detector_RightForeArm")
    unet_run, pretrained_fold, delay = finetune_setup()
    print(f"Leg detector:     {leg_run}\nForearm detector: {forearm_run}\n"
          f"Fine-tuned U-Nets from {unet_run} (fold {pretrained_fold}), forearm delay {delay} samples")

    leg_detectors, leg_window, leg_step = load_detectors(leg_run)
    forearm_detectors, forearm_window, forearm_step = load_detectors(forearm_run)
    unet_cfg = load_config(os.path.join(unet_run, "config_used.yaml"))
    unet_window, unet_step = unet_cfg["dataset"]["parameters"]["window_size"], unet_cfg["dataset"]["parameters"]["step_size"]
    scalers = fold_scalers(unet_run, unet_cfg)[pretrained_fold]
    print(f"{len(leg_detectors)} leg and {len(forearm_detectors)} forearm detector fold models")

    plausibility, comparison = [], []
    for session in SESSIONS:
        df = pd.read_csv(os.path.join(sens_data_dir, session, "merged_with_magnitude.csv"))
        fs = 1000 / np.median(np.diff(df["time"].values))
        forearm, leg = df[INPUT].values.astype(np.float32), df[OUTPUT].values.astype(np.float32)
        # Same pairing as in finetune_unet.py: forearm[t - delay] translates to leg[t]
        unet_input = forearm[:len(forearm) - delay]
        forearm, leg = forearm[delay:], leg[delay:]

        unet = load_model(os.path.join(finetuned_dir, session, "unet_model.h5"), compile=False)
        translated = translate(unet, scalers, unet_input, unet_window, unet_step)

        events = {"reference": ensemble_events(leg_detectors, leg_window, leg_step, leg, fs),
                  "translated": ensemble_events(leg_detectors, leg_window, leg_step, translated, fs),
                  "forearm": ensemble_events(forearm_detectors, forearm_window, forearm_step, forearm, fs)}

        for route in ROUTES:
            plausibility.append({"session": session, "route": route, **gait_parameters(events[route], fs)})
            if route != "reference":
                comparison.append({"session": session, "route": route,
                                   **compare_to_reference(events[route], events["reference"], fs)})
        plot_session(session, leg, events, fs)
        print(f"{session}: " + ", ".join(f"{route} {len(events[route]['IC'])} IC / {len(events[route]['TO'])} TO"
                                         for route in ROUTES))

    plausibility, comparison = pd.DataFrame(plausibility), pd.DataFrame(comparison)
    os.makedirs(results_dir, exist_ok=True)
    plausibility.to_csv(os.path.join(results_dir, "sens_event_plausibility.csv"), index=False)
    comparison.to_csv(os.path.join(results_dir, "sens_event_routes.csv"), index=False)

    pd.set_option("display.width", 220)
    print("\nPlausibility (gait parameters per route; walking cadence ~100-120 steps/min, stance ~60%):")
    print(plausibility.set_index(["session", "route"]).round(1).to_string())
    print("\nAgreement with the reference (events on the real SENS leg):")
    print(comparison.set_index(["session", "route"]).round(3).to_string())
    print("\nMean over sessions:")
    print(comparison.groupby("route").mean(numeric_only=True).round(3).T.to_string())
    print(f"\nResults saved to: {results_dir}")


if __name__ == "__main__":
    main()
