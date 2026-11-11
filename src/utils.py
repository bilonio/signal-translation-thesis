import os
import pandas as pd
from src.windowing import create_windows
import numpy as np
import tensorflow as tf
import datetime
from pathlib import Path
import yaml


def load_config(config_path="./src/config.yaml"):
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_data_from_csv(participant_id, course_name, filename, base_data_dir=None):
    """
    Loads a CSV file from a flexible base directory.
    If base_data_dir is None, it defaults to a 'data' folder in the current workspace.
    """
    # 1. Fallback logic: Use an environment variable or a default string
    if base_data_dir is None:
        project_root = os.getenv("PROJECT_ROOT")
        base_data_dir = os.path.join(project_root, "data")

    # 2. Construct the path
    csv_file = os.path.join(base_data_dir, participant_id, course_name, filename)

    # 3. Validation
    if not os.path.exists(csv_file):
        print(f"Error: File not found at {csv_file}")
        return None

    return pd.read_csv(csv_file, low_memory=False)


# Leave out one participant for validation
def leave_one_out(participant_id, participants, courses):
    cfg = load_config()
    window_size = cfg["dataset"]["parameters"]["window_size"]
    step_size = cfg["dataset"]["parameters"]["step_size"]
    train_data = []
    val_data = []

    for p in participants:
        for course in courses:
            if p == participant_id:
                # Load validation data for the participant
                df = load_data_from_csv(p, course, "preprocessed_xsens.csv")
                val_windows = create_windows(df, size=window_size, step=step_size)
                if val_windows is not None:
                    val_data.extend(val_windows)
            else:
                # Load training data for other participants
                df = load_data_from_csv(p, course, "preprocessed_xsens.csv")
                train_windows = create_windows(df, size=window_size, step=step_size)
                if train_windows is not None:
                    train_data.extend(train_windows)

    return train_data, val_data


# Load data and create training and validation sets
def load_data(participant_id, participants, courses):
    train_data, val_data = leave_one_out(participant_id, participants, courses)

    if not train_data or not val_data:
        raise ValueError("No data available for training or validation.")

    return np.array(train_data), np.array(val_data)


def save_eval_results(metrics: dict, model: str, participant_id: str, run_dir: Path):
    """
    Function for saving evaluation results as csv file

    Args:
        metrics (dict): Dictionary containing the metrics data
        model (str): The name of the model that is being tested
        participant_id (str): The name of the participant that is being used for validation
    """
    # 2. Add metadata (Model Name, Date, etc.)

    eval_results = {"model_name": model, "timestamp": pd.Timestamp.now(), **metrics}
    # 3. Save/Append to a CSV file
    df = pd.DataFrame([eval_results])
    savedir = f"{run_dir}/evaluation/{participant_id}"
    os.makedirs(savedir, exist_ok=True)
    csv_path = f"{savedir}/evaluation_benchmarks.csv"
    # Append to existing file or create new one
    df.to_csv(csv_path, mode="a", header=not os.path.exists(csv_path), index=False)


def physical_metrics(true_output: np.ndarray, predicted_output: np.ndarray, axes=("x", "y", "z")) -> dict:
    """
    Error metrics in physical units (m/s^2 for acceleration), computed on unscaled signals.

    Args:
        true_output (np.ndarray): Ground truth, shape (windows, window_size, channels)
        predicted_output (np.ndarray): Model output in the same units and shape
        axes (tuple): Names of the channels, used as metric suffixes

    Returns:
        dict: Over all channels and per channel (suffix _<axis>), and on the acceleration magnitude (suffix _mag):
            mse, rmse, mae  - errors in physical units
            r2              - 1 - MSE / variance of the true signal (0 = no better than predicting the mean)
            nrmse           - RMSE / standard deviation of the true signal, in %
            corr            - waveform correlation: Pearson r after removing each window's mean
    """
    def waveform_corr(true, pred):
        true = true - true.mean(axis=1, keepdims=True)
        pred = pred - pred.mean(axis=1, keepdims=True)
        return float(np.corrcoef(true.ravel(), pred.ravel())[0, 1])

    def channel_metrics(true, pred):
        error = pred - true
        mse = float((error ** 2).mean())
        return {"mse": mse, "rmse": float(np.sqrt(mse)), "mae": float(np.abs(error).mean()),
                "r2": float(1 - mse / true.var()), "nrmse": float(100 * np.sqrt(mse) / true.std()),
                "corr": waveform_corr(true, pred)}

    per_axis = {axis: channel_metrics(true_output[..., i], predicted_output[..., i]) for i, axis in enumerate(axes)}

    error = predicted_output - true_output
    metrics = {"mse": float((error ** 2).mean()),
               "rmse": float(np.sqrt((error ** 2).mean())),
               "mae": float(np.abs(error).mean()),
               # Scale-free metrics averaged over the axes
               "r2": float(np.mean([m["r2"] for m in per_axis.values()])),
               "nrmse": float(np.mean([m["nrmse"] for m in per_axis.values()])),
               "corr": float(np.mean([m["corr"] for m in per_axis.values()]))}
    for axis, axis_metrics in per_axis.items():
        for name, value in axis_metrics.items():
            metrics[f"{name}_{axis}"] = value

    # Magnitude of the acceleration vector: independent of how the sensor is oriented
    if true_output.shape[-1] == 3:
        mag_metrics = channel_metrics(np.linalg.norm(true_output, axis=-1), np.linalg.norm(predicted_output, axis=-1))
        for name, value in mag_metrics.items():
            metrics[f"{name}_mag"] = value
    return metrics


def save_metrics(metrics: dict, model: str, run_dir: str):
    """
    Function for saving metric results after all participants have been tested

    Args:
        metrics (dict): Dictionary containing the metrics results
        model (str): The name of the model
        run_dir (str): The directory where the results should be saved
    """
    df = pd.DataFrame(metrics)
    
    # Add metadata (these will repeat for every row in the dataframe)
    df["model_name"] = model
    df["timestamp"] = pd.Timestamp.now()

    # Reorder columns so the metadata is on the left (optional but cleaner)
    cols = ["model_name", "timestamp", "metric"] + [c for c in df.columns if c not in ["model_name", "timestamp", "metric"]]
    df = df[cols]
    # results = {"model_name": model, "timestamp": pd.Timestamp.now(), **metrics}
    # # Save/Append to a CSV file
    # df = pd.DataFrame([results])
    savedir = f"{run_dir}/metrics"
    os.makedirs(savedir, exist_ok=True)
    csv_path = f"{savedir}/metrics_benchmarks.csv"
    # Append to existing file or create new one
    df.to_csv(csv_path, mode="a", header=not os.path.exists(csv_path), index=False)


def mu_law_encode(signal, mu=255):
    """
    Applies mu-law companding and 8-bit quantization.
    Input signal must be normalized between -1 and 1.
    """
    # 1. μ-law companding transformation
    magnitude = np.log1p(mu * np.abs(signal)) / np.log1p(mu)
    signal_companded = np.sign(signal) * magnitude

    # 2. Quantize to 256 possible values [0, 255]
    # Shift from [-1, 1] to [0, mu]
    quantized = ((signal_companded + 1) / 2 * mu + 0.5).astype(np.float32)

    return quantized


def mu_law_decode(quantized, mu=255):
    """
    Reverses mu-law companding and quantization.
    Input quantized should be in the range [0, mu].
    """
    # 1. Reverse the quantization shift: [0, mu] -> [-1, 1]
    # We undo: ((signal + 1) / 2 * mu)
    signal_companded = 2 * (quantized / mu) - 1

    # 2. Inverse mu-law transformation
    # We undo: sign(x) * ln(1 + mu*|x|) / ln(1 + mu)
    magnitude = (1 / mu) * ((1 + mu) ** np.abs(signal_companded) - 1)
    signal_recovered = np.sign(signal_companded) * magnitude

    return signal_recovered


def setup_callbacks(model_name: str, run_dir: Path, participant_id):
    history_dir = os.path.join(run_dir, "training_history", participant_id)
    weight_dir = os.path.join(run_dir, "model_weights", participant_id)

    # exist_ok=True prevents errors if the folder already exists
    os.makedirs(history_dir, exist_ok=True)
    os.makedirs(weight_dir, exist_ok=True)

    history_path = os.path.join(history_dir, f"{model_name}_history.csv")
    weight_path = os.path.join(weight_dir, f"{model_name}_model.h5")

    # Set up TensorBoard logging
    log_dir = (
        f"logs/fit/{model_name}_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    )
    tensorboard_callback = tf.keras.callbacks.TensorBoard(
        log_dir=log_dir, histogram_freq=1, write_graph=True, write_images=True
    )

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

    # Setup CSV Logger
    csv_logger = tf.keras.callbacks.CSVLogger(
        filename=history_path,
        append=False,
    )

    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss', 
    factor=0.5, 
    patience=3, 
    verbose=1, # This will print a message when the LR drops
    min_lr=1e-6 # Prevents the LR from dropping to zero
    
    )
    return [tensorboard_callback, checkpoint_callback, csv_logger, reduce_lr]


def prepare_training(participant_id):
    # Load configuration
    cfg = load_config()
    metadata = cfg["study_metadata"]
    participants = metadata["all_participants"]
    courses = metadata["courses"]
    features = cfg["features"]
    input_features = features["input_features"]
    output_features = features["output_features"]

    # Load data
    train_data, val_data = load_data(participant_id, participants, courses)

    # Map column names to integer indices
    df = load_data_from_csv("id01", "courseA", "preprocessed_xsens.csv")
    # Extact only accelerometer data
    df_acc = df[[col for col in df.columns if "acc" in col.lower() or "insole" in col.lower() or "label" in col.lower()]]
    # Create a mapping of column names to indices
    column_mapping = {col: idx for idx, col in enumerate(df_acc.columns)}

    # Print training and validation data shapes
    print(f"Training data shape: {train_data.shape}")
    print(f"Validation data shape: {val_data.shape}")

    # Get the input and output segments by column names
    inp_seg = [column_mapping[feat] for feat in input_features]
    out_seg = [column_mapping[feat] for feat in output_features]

    print(f"Input segment: {inp_seg}, Output segment: {out_seg}")

    # Prepare training and validation data
    Y_train = np.array(train_data[:, :, out_seg].tolist(), dtype=np.float32)
    Y_val = np.array(val_data[:, :, out_seg].tolist(), dtype=np.float32)
    X_train = np.array(train_data[:, :, inp_seg].tolist(), dtype=np.float32)
    X_val = np.array(val_data[:, :, inp_seg].tolist(), dtype=np.float32)

    return X_train, Y_train, X_val, Y_val
