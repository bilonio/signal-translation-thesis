"""
Fine-tuning the Xsens-trained U-Net on SENS data (leave-one-session-out)
=======================================================================
For every held-out SENS session, three models are evaluated on that session:
    zero_shot  the pretrained Xsens U-Net, no SENS training
    scratch    the same U-Net architecture trained from random weights on the other SENS sessions
    finetuned  the pretrained Xsens U-Net trained further on the other SENS sessions

All three use the same scaling (the MinMax scalers of the pretrained Xsens fold), the same
training windows, a fixed number of epochs (no epoch selection on the held-out session) and
the same evaluation as test_unet.py (continuous translation, non-overlapping windows,
physical_metrics on all and on walking windows).

Run from the repo root:
    PROJECT_ROOT=$PWD PYTHONPATH=$PWD python sens-motion/src/finetune_unet.py
"""

import os
import glob

import numpy as np
import pandas as pd
import tensorflow as tf
import catppuccin
import matplotlib as mpl
from matplotlib import pyplot as plt
from keras.models import load_model

from src.utils import load_config, physical_metrics
from src.core import build_unet
from src.compare_event_routes import translate
from test_unet import fold_scalers, to_windows, INPUT, OUTPUT, WALKING_LEG_STD

mpl.style.use(catppuccin.PALETTE.mocha.identifier)

# ─────────────────────────────────────────────
# Settings
# ─────────────────────────────────────────────
UNET_RUN = None            # Xsens u_net.py run; None = most recent *_unet run
PRETRAINED_FOLD = None     # fold model to start from; None = fold with the lowest Xsens MSE
PARTICIPANT = "bill"
SESSIONS = ["2026-03-16T160000", "2026-03-17T090000", "2026-03-19T154500"]

EPOCHS = 100               # fixed; held-out R2 plateaus from about 50 epochs for scratch training
BATCH_SIZE = 32
LR_SCRATCH = 1e-3
LR_FINETUNE = 1e-4         # smaller, to adapt the pretrained weights instead of overwriting them
FREEZE_ENCODER = False     # True = only the decoder is fine-tuned
TRAIN_FRACTION = 1.0       # use only the first part of every training session (e.g. 0.25) to test less SENS data
SEEDS = [0, 1, 2]
FOREARM_DELAY_SAMPLES = 0  # pair forearm[t - d] with leg[t]; 4 tests the ~320 ms SENS timing offset found by test_unet.py

project_root = os.getenv("PROJECT_ROOT")
sens_data_dir = os.path.join(project_root, "sens-motion", "data", PARTICIPANT)
results_dir = os.path.join(project_root, "sens-motion", "test_results")
plot_dir = os.path.join(project_root, "sens-motion", "test_plots")
model_dir = os.path.join(project_root, "sens-motion", "models", "finetuned")


def load_session(session):
    """Forearm input and leg target (m/s^2) of one SENS session, with the optional forearm delay."""
    df = pd.read_csv(os.path.join(sens_data_dir, session, "merged_with_magnitude.csv"))
    x, y = df[INPUT].values.astype(np.float32), df[OUTPUT].values.astype(np.float32)
    d = FOREARM_DELAY_SAMPLES
    if d > 0:
        x, y = x[:-d], y[d:]
    return x, y


def scale(values, lo, hi, feature_range):
    a, b = feature_range
    return a + (values - np.array(lo)) / (np.array(hi) - np.array(lo)) * (b - a)


def training_windows(sessions, scalers, size, step):
    """Scaled training windows from the first TRAIN_FRACTION of every training session."""
    X, Y = [], []
    for session in sessions:
        x, y = load_session(session)
        n = int(len(x) * TRAIN_FRACTION)
        x = scale(x[:n], scalers["X_min"], scalers["X_max"], scalers["feature_range"])
        y = scale(y[:n], scalers["Y_min"], scalers["Y_max"], scalers["feature_range"])
        for start in range(0, n - size + 1, step):
            X.append(x[start:start + size])
            Y.append(y[start:start + size])
    return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32)


def evaluate(model, scalers, session, size, step):
    """physical_metrics of the model on a held-out session, on all and on walking windows."""
    x, y = load_session(session)
    prediction = translate(model, scalers, x, size, step)
    true_windows, pred_windows = to_windows(y), to_windows(prediction)
    walking = true_windows[:, :, 2].std(axis=1) > WALKING_LEG_STD
    metrics = {"all": physical_metrics(true_windows, pred_windows),
               "walking": physical_metrics(true_windows[walking], pred_windows[walking])}
    return metrics, y, prediction


def pretrained_fold(unet_run):
    if PRETRAINED_FOLD is not None:
        return PRETRAINED_FOLD
    # Chosen on Xsens results only, so no SENS information is used to pick the model
    mse = {path.split(os.sep)[-2]: pd.read_csv(path).iloc[-1]["mse"]
           for path in glob.glob(os.path.join(unet_run, "evaluation", "*", "evaluation_benchmarks.csv"))}
    return min(mse, key=mse.get)


def plot_session(session, y_true, predictions):
    windows_true = to_windows(y_true)
    idx = int(np.argmax(windows_true[:, :, 2].std(axis=1)))
    plt.figure(figsize=(12, 8))
    for i, label in enumerate(["x", "y", "z", "magnitude"]):
        plt.subplot(4, 1, i + 1)
        if i == 0:
            plt.title(f"SENS {session}, held out (window {idx})")
        values = (lambda w: np.linalg.norm(w, axis=1)) if i == 3 else (lambda w: w[:, i])
        plt.plot(values(windows_true[idx]), label="True RLL", linewidth=2)
        for method, prediction in predictions.items():
            plt.plot(values(to_windows(prediction)[idx]), label=method)
        plt.ylabel(label)
        plt.legend(loc="upper right", fontsize=7)
    plt.tight_layout()
    os.makedirs(plot_dir, exist_ok=True)
    plt.savefig(os.path.join(plot_dir, f"finetune_{session}.pdf"))
    plt.close()


def main():
    unet_run = UNET_RUN or sorted(glob.glob(os.path.join(project_root, "experiments", "*_unet")))[-1]
    cfg = load_config(os.path.join(unet_run, "config_used.yaml"))
    size, step = cfg["dataset"]["parameters"]["window_size"], cfg["dataset"]["parameters"]["step_size"]
    kernel_size = cfg["model"]["parameters"]["kernel_size"]
    fold = pretrained_fold(unet_run)
    pretrained_path = os.path.join(unet_run, "model_weights", fold, "unet_model.h5")
    scalers = fold_scalers(unet_run, cfg)[fold]
    print(f"Pretrained model: {pretrained_path}")

    rows, histories = [], []
    for session in SESSIONS:
        train_sessions = [s for s in SESSIONS if s != session]
        X_train, Y_train = training_windows(train_sessions, scalers, size, step)
        print(f"\nHeld out {session}: {len(X_train)} training windows from {train_sessions}")

        zero_shot = load_model(pretrained_path, compile=False)
        metrics, y_true, prediction = evaluate(zero_shot, scalers, session, size, step)
        predictions = {"zero_shot": prediction}
        for subset, values in metrics.items():
            rows.append({"val_session": session, "method": "zero_shot", "seed": None, "subset": subset,
                         "n_train_windows": 0, **values})

        for seed in SEEDS:
            for method in ("scratch", "finetuned"):
                tf.keras.utils.set_random_seed(seed)
                if method == "scratch":
                    model = build_unet((size, 3), kernel_size=kernel_size, output_channels=3)
                    learning_rate = LR_SCRATCH
                else:
                    model = load_model(pretrained_path, compile=False)
                    if FREEZE_ENCODER:
                        # The first four Sequential blocks of core.build_unet are the encoder
                        for block in [layer for layer in model.layers if isinstance(layer, tf.keras.Sequential)][:4]:
                            block.trainable = False
                    learning_rate = LR_FINETUNE
                # Cosine decay to 0 over the fixed number of epochs, as for the NEWBEE models
                steps = EPOCHS * int(np.ceil(len(X_train) / BATCH_SIZE))
                schedule = tf.keras.optimizers.schedules.CosineDecay(learning_rate, decay_steps=steps)
                model.compile(optimizer=tf.keras.optimizers.Adam(schedule), loss="mse")
                history = model.fit(X_train, Y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, verbose=0)
                histories.append(pd.DataFrame({"val_session": session, "method": method, "seed": seed,
                                               "epoch": np.arange(1, EPOCHS + 1), "train_loss": history.history["loss"]}))

                metrics, _, prediction = evaluate(model, scalers, session, size, step)
                predictions[f"{method} (seed {seed})"] = prediction
                for subset, values in metrics.items():
                    rows.append({"val_session": session, "method": method, "seed": seed, "subset": subset,
                                 "n_train_windows": len(X_train), **values})
                print(f"  {method:9s} seed {seed}: R2 x/y/z/mag = "
                      + "/".join(f"{metrics['all'][k]:.2f}" for k in ("r2_x", "r2_y", "r2_z", "r2_mag"))
                      + ", corr x/y/z/mag = "
                      + "/".join(f"{metrics['all'][k]:.2f}" for k in ("corr_x", "corr_y", "corr_z", "corr_mag")))

                if method == "finetuned" and seed == SEEDS[0]:
                    os.makedirs(os.path.join(model_dir, session), exist_ok=True)
                    model.save(os.path.join(model_dir, session, "unet_model.h5"))

        plot_session(session, y_true, predictions)

    results = pd.DataFrame(rows)
    for name, value in (("unet_run", unet_run), ("pretrained_fold", fold), ("train_fraction", TRAIN_FRACTION), ("epochs", EPOCHS),
                        ("lr_finetune", LR_FINETUNE), ("freeze_encoder", FREEZE_ENCODER),
                        ("forearm_delay_samples", FOREARM_DELAY_SAMPLES)):
        results[name] = value
    os.makedirs(results_dir, exist_ok=True)
    results_path = os.path.join(results_dir, "finetune_results.csv")
    results.to_csv(results_path, index=False)
    pd.concat(histories).to_csv(os.path.join(results_dir, "finetune_histories.csv"), index=False)

    key = ["r2_x", "r2_y", "r2_z", "r2_mag", "corr_x", "corr_y", "corr_z", "corr_mag", "rmse"]
    summary = results[results.subset == "all"].groupby(["method", "val_session"])[key].mean()
    pd.set_option("display.width", 200)
    print("\nPer held-out session (all windows, mean over seeds):")
    print(summary.round(2).to_string())
    print("\nMean over held-out sessions:")
    print(summary.groupby("method").mean().loc[["zero_shot", "scratch", "finetuned"]].round(2).to_string())
    print(f"\nResults saved to: {results_path}")


if __name__ == "__main__":
    main()
