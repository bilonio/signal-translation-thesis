import os 
import catppuccin
import matplotlib as mpl
from matplotlib import pyplot as plt
mpl.style.use(catppuccin.PALETTE.mocha.identifier)
from sens_utils import load_data_from_csv, load_data
import tensorflow as tf
import numpy as np
import pandas as pd
from src.loss import combined_loss, mse_x, mse_y, mse_z, mae_x, mae_y, mae_z
from src.core import build_unet

def setup_callbacks(model_name: str, course_id):
    weight_dir = f"./sens-motion/models/weights/{course_id}"

    # exist_ok=True prevents errors if the folder already exists
    os.makedirs(weight_dir, exist_ok=True)

    weight_path = os.path.join(weight_dir, f"{model_name}_model.h5")


    # Setup Model Checkpointing
    checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
        filepath=weight_path,
        save_best_only=True,
        monitor="val_loss",
        mode="min",
        verbose=0,
        save_weights_only=False,
        save_freq="epoch",
    )

    return [checkpoint_callback]

WINDOW, STEP, DT = 256, 128, 0.08  # window length, hop (samples) and sample period (s, 12.5 Hz)


def evaluate(true, pred):
    """MSE, R2 and waveform correlation (per-window mean removed) per axis."""
    mse = ((true - pred) ** 2).mean(axis=(0, 1))
    r2 = 1 - mse / true.var(axis=(0, 1))
    true_dyn = true - true.mean(axis=1, keepdims=True)
    pred_dyn = pred - pred.mean(axis=1, keepdims=True)
    corr = [np.corrcoef(true_dyn[..., i].ravel(), pred_dyn[..., i].ravel())[0, 1] for i in range(3)]
    out = {"n_windows": len(true)}
    for i, axis in enumerate("xyz"):
        out[f"mse_{axis}"] = mse[i]
        out[f"r2_{axis}"] = r2[i]
        out[f"corr_{axis}"] = corr[i]
    return out


def plot_halves(true, pred, first, course, path):
    """Most active window of each half of the held-out session, side by side."""
    fig, axes = plt.subplots(3, 2, figsize=(16, 8), sharey="row")
    for col, (name, mask) in enumerate([("first half", first), ("second half", ~first)]):
        if not mask.any():
            continue
        cand = np.flatnonzero(mask)
        idx = int(cand[np.argmax(true[cand, :, 2].std(axis=1))])
        t_min = (idx * STEP + WINDOW / 2) * DT / 60
        for i, axis in enumerate("xyz"):
            ax = axes[i, col]
            ax.plot(true[idx, :, i], label=f"True RLL {axis}")
            ax.plot(pred[idx, :, i], label=f"Predicted RLL {axis}")
            ax.legend(loc="upper right", fontsize=8)
            if i == 0:
                ax.set_title(f"{name}: window {idx} (~{t_min:.0f} min)")
    fig.suptitle(f"True vs Predicted RLL per half (validation: {course})")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_timeline(true, pred, course, path):
    """Per-window error and waveform correlation across the held-out session."""
    t_min = (np.arange(len(true)) * STEP + WINDOW / 2) * DT / 60
    mid = t_min[-1] / 2
    mse_w = ((true - pred) ** 2).mean(axis=(1, 2))
    true_dyn = true - true.mean(axis=1, keepdims=True)
    pred_dyn = pred - pred.mean(axis=1, keepdims=True)
    corr_w = [np.corrcoef(true_dyn[k].ravel(), pred_dyn[k].ravel())[0, 1] for k in range(len(true))]
    activity = np.linalg.norm(true, axis=2).std(axis=1)

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    for ax, y, label in [(axes[0], mse_w, "MSE per window"),
                         (axes[1], corr_w, "waveform corr per window"),
                         (axes[2], activity, "leg |a| std (activity)")]:
        ax.plot(t_min, y, marker=".", linewidth=1)
        ax.axvline(mid, color="gray", linestyle="--", linewidth=1)
        ax.set_ylabel(label)
    axes[0].set_title(f"Per-window performance over time (validation: {course}); dashed = half split")
    axes[2].set_xlabel("Time in session (min)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# Train the model
def train_model(X_train, Y_train, X_val, Y_val, epochs=10, batch_size=32, course_id = '2026'):
   # Define and Create Directory Paths
    weights_dir = f"./sens-motion/models/weights/{course_id}"
    
    # exist_ok=True prevents errors if the folder already exists
    os.makedirs(weights_dir, exist_ok=True)
    
    # Define File Paths
    checkpoint_path = os.path.join(weights_dir, "unet_model.h5") 

    generator = build_unet((256, 3), kernel_size=5, output_channels=3)

    # Build the model
    optimizer = tf.keras.optimizers.Adam(learning_rate=1e-3)
    generator.compile(optimizer=optimizer, loss='mse', metrics=['mse', mae_x, mae_y, mae_z, mse_x, mse_y, mse_z])

    checkpoint_path = f"./sens-motion/models/weights/{course_id}/unet_model.h5"
    my_callbacks = setup_callbacks('unet', course_id)
    # Train the model
    history = generator.fit(
        X_train, Y_train,
        validation_data=(X_val, Y_val),
        callbacks=my_callbacks,
        epochs=epochs,
        batch_size=batch_size
    )
    generator.load_weights(checkpoint_path)

    return history

# Define participants and courses
participants = ["bill"]
# courses = ["2025-10-16T160000", "2025-10-19T200000", "2025-10-20T180000", "2025-10-26T193000", "2025-10-27T203000", "2025-10-28T180000"]
courses = ["2026-03-16T160000","2026-03-17T090000", "2026-03-19T154500", "2026-10-10T183000"]

global_best_loss = float('inf') 
global_best_model = None
fold_metrics = []
project_root = os.getenv('PROJECT_ROOT')
plot_dir = os.path.join(project_root, 'sens-motion', 'train_plots')
os.makedirs(plot_dir, exist_ok=True)
for course in courses:
    # Load data 
    train_data, val_data = load_data(course, participants, courses)


    # Map column names to integer indices
    df = load_data_from_csv("bill", course, "merged_with_magnitude.csv") 
    # Extact only accelerometer data
    df_acc = df[[col for col in df.columns if "acc" in col.lower()]]
    # Create a mapping of column names to indices
    column_mapping = {col: idx for idx, col in enumerate(df_acc.columns)}
    print(f"Column mapping: {column_mapping}")


    # Get the input and output segments by column names
    inp_seg = [column_mapping["sensorFreeAcceleration_RightForeArm_x"], column_mapping["sensorFreeAcceleration_RightForeArm_y"], column_mapping["sensorFreeAcceleration_RightForeArm_z"]]  # Example input channels
    out_seg = [column_mapping["sensorFreeAcceleration_RightLowerLeg_x"], column_mapping["sensorFreeAcceleration_RightLowerLeg_y"], column_mapping["sensorFreeAcceleration_RightLowerLeg_z"]]  # Example output channels
    print(f"Input segment: {inp_seg}, Output segment: {out_seg}")

    X_train = train_data[:, :, inp_seg]
    Y_train = train_data[:, :, out_seg]
    X_val = val_data[:, :, inp_seg]
    Y_val = val_data[:, :, out_seg]

    # Train the model for a specific course
    history = train_model(X_train, Y_train, X_val, Y_val, epochs=20, batch_size=32, course_id=course)
    if history is not None:
        print("Model trained successfully.")
    else:
        print("Model training failed due to insufficient data.")
        


    # Test the model on the validation set and plot results
    if history is not None:
        save_loss_path = os.path.join(plot_dir, f'unet_loss_mse_{course}.pdf')
        # Plot training history
        plt.figure(figsize=(10, 6))
        plt.plot(history.history['loss'], label='train_loss')
        plt.plot(history.history['val_loss'], label='val_loss')
        plt.xlabel('Epochs')
        plt.ylabel('MSE loss')
        plt.legend()
        plt.title(f'Training and Validation Loss for U-Net (validation: {course})')
        plt.savefig(save_loss_path)
        plt.close()

        # Evaluate on the held-out session: whole session and each half
        # (a window belongs to the half that contains its centre)
        true_output = Y_val
        predicted_output = history.model.predict(X_val)
        centres = np.arange(len(true_output)) * STEP + WINDOW / 2
        first = centres < (centres[-1] + WINDOW / 2) / 2
        for part, mask in [("all", np.ones_like(first)), ("first_half", first), ("second_half", ~first)]:
            if not mask.any():
                continue
            metrics = {"val_session": course, "part": part, "n_train_windows": len(X_train),
                       "best_val_loss": min(history.history['val_loss'])}
            metrics.update(evaluate(true_output[mask], predicted_output[mask]))
            fold_metrics.append(metrics)
            print(f"{course} [{part}]: R2 x/y/z = {np.round([metrics[f'r2_{a}'] for a in 'xyz'], 2)}, "
                  f"waveform corr x/y/z = {np.round([metrics[f'corr_{a}'] for a in 'xyz'], 2)}")

        # Plot generator output for the most active (walking) validation window
        idx = int(np.argmax(true_output[:, :, 2].std(axis=1)))
        save_plot_path = os.path.join(plot_dir, f'unet_predictions_{course}.pdf')
        plt.figure(figsize=(12, 6))
        for i, axis in enumerate("xyz"):
            plt.subplot(3, 1, i + 1)
            if i == 0:
                plt.title(f'True vs Predicted RLL for U-Net (validation: {course}, window {idx})')
            plt.plot(true_output[idx, :, i], label=f'True RLL {axis}')
            plt.plot(predicted_output[idx, :, i], label=f'Predicted RLL {axis}')
            plt.legend()
        plt.tight_layout()
        plt.savefig(save_plot_path)
        plt.close()

        plot_halves(true_output, predicted_output, first, course,
                    os.path.join(plot_dir, f'unet_predictions_halves_{course}.pdf'))
        plot_timeline(true_output, predicted_output, course,
                      os.path.join(plot_dir, f'unet_timeline_{course}.pdf'))

# Save per-fold metrics (whole session and per half) and a summary across folds
fold_metrics = pd.DataFrame(fold_metrics)
metrics_path = os.path.join(plot_dir, 'unet_fold_metrics.csv')
fold_metrics.to_csv(metrics_path, index=False)
print(fold_metrics.round(3).to_string(index=False))
print("Mean over folds:")
print(fold_metrics.drop(columns=["val_session"]).groupby("part").mean().round(3).T.to_string())
print(f"Metrics saved to: {metrics_path}")

# Summary plot: first vs second half per fold, for R2 and waveform correlation
halves = fold_metrics[fold_metrics["part"] != "all"]
fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharey="row")
for row, metric in enumerate(["r2", "corr"]):
    for i, axis in enumerate("xyz"):
        ax = axes[row, i]
        table = halves.pivot(index="val_session", columns="part", values=f"{metric}_{axis}")
        x = np.arange(len(table))
        ax.bar(x - 0.2, table["first_half"], width=0.4, label="first half")
        ax.bar(x + 0.2, table["second_half"], width=0.4, label="second half")
        ax.set_xticks(x)
        ax.set_xticklabels([c[:10] for c in table.index], rotation=30)
        ax.set_title(f"{metric} {axis}")
        if i == 0:
            ax.set_ylabel(metric)
axes[0, 0].legend()
fig.suptitle("U-Net per held-out session: first vs second half")
fig.tight_layout()
fig.savefig(os.path.join(plot_dir, 'unet_halves_summary.pdf'))
plt.close(fig)
