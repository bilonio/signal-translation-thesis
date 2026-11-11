import os
import pandas as pd
from src.windowing import create_windows
import numpy as np
import tensorflow as tf
import datetime

def load_data_from_csv(participant_id, course_name, filename, base_data_dir=None):
    """
    Loads a CSV file from a flexible base directory.
    If base_data_dir is None, it defaults to a 'data' folder in the current workspace.
    """
    # 1. Fallback logic: Use an environment variable or a default string
    if base_data_dir is None:
        project_root = os.getenv('PROJECT_ROOT')
        base_data_dir = os.path.join(project_root, 'sens-motion', 'data')

    # 2. Construct the path
    csv_file = os.path.join(base_data_dir, participant_id, course_name, filename)

    # 3. Validation
    if not os.path.exists(csv_file):
        print(f"Error: File not found at {csv_file}")
        return None

    return pd.read_csv(csv_file, low_memory=False)

# Leave out one participant for validation
def leave_one_out(course_id, participants, courses):
    train_data = []
    val_data = []

    for p in participants:
        for course in courses:
            if course == course_id:
                # Load validation data for the participant
                df = load_data_from_csv(p, course, 'merged_with_magnitude.csv')
                val_windows = create_windows(df, size=256, step=128)
                if val_windows is not None:
                    val_data.extend(val_windows)
            else:
                # Load training data for other participants
                df = load_data_from_csv(p, course, "merged_with_magnitude.csv")
                train_windows = create_windows(df, size=256, step=128)
                if train_windows is not None:
                    train_data.extend(train_windows)

    return train_data, val_data


# Load data and create training and validation sets
def load_data(participant_id, participants, courses):
    train_data, val_data = leave_one_out(participant_id, participants, courses)

    if not train_data or not val_data:
        raise ValueError("No data available for training or validation.")

    return np.array(train_data), np.array(val_data)


def save_eval_results(metrics: dict, model: str):
    # 2. Add metadata (Model Name, Date, etc.)

    eval_results = {"model_name": model, "timestamp": pd.Timestamp.now(), **metrics}
    # 3. Save/Append to a CSV file
    df = pd.DataFrame([eval_results])
    csv_path = "./models/evaluation/evaluation_benchmarks.csv"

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


def setup_callbacks(model_name: str):
    # Set up TensorBoard logging
    log_dir = (
        f"logs/fit/{model_name}_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}"
    )
    tensorboard_callback = tf.keras.callbacks.TensorBoard(
        log_dir=log_dir, histogram_freq=1, write_graph=True, write_images=True
    )

    # Setup Model Checkpointing
    checkpoint_callback = tf.keras.callbacks.ModelCheckpoint(
        filepath=f"./models/{model_name}_model.h5",
        save_best_only=True,
        monitor="val_loss",
        mode="min",
        verbose=0,
        save_weights_only=False,
        save_freq="epoch",
    )

    # Setup CSV Logger
    csv_logger = tf.keras.callbacks.CSVLogger(
        filename=f"./models/training_history/{model_name}_history.csv",
        append=False,
    )

    return [tensorboard_callback, checkpoint_callback, csv_logger]

def prepare_training():
    # Load data and create training and validation sets
    participants = [f"id{str(i).zfill(2)}" for i in range(1, 26)]  # id01 to id25
    courses = ["courseA", "courseB", "courseC"]

    # Load data 
    X_train, X_val = load_data("id01", participants, courses)

    # Map column names to integer indices
    df = load_data_from_csv("id01", "courseA", "preprocessed_xsens.csv") 
    # Extact only accelerometer data
    df_acc = df[[col for col in df.columns if "acc" in col.lower()]]
    # Create a mapping of column names to indices
    column_mapping = {col: idx for idx, col in enumerate(df_acc.columns)}   

    # Print training and validation data shapes
    print(f"Training data shape: {X_train.shape}")
    print(f"Validation data shape: {X_val.shape}")

    # Get the input and output segments by column names
    inp_seg = [column_mapping["sensorFreeAcceleration_RightForeArm_x"], column_mapping["sensorFreeAcceleration_RightForeArm_y"], column_mapping["sensorFreeAcceleration_RightForeArm_z"]]  # Example input channels
    out_seg = [column_mapping["sensorFreeAcceleration_RightLowerLeg_x"], column_mapping["sensorFreeAcceleration_RightLowerLeg_y"], column_mapping["sensorFreeAcceleration_RightLowerLeg_z"]]
    print(f"Input segment: {inp_seg}, Output segment: {out_seg}")

    # Prepare training and validation data
    Y_train = X_train[:, :, out_seg]
    Y_val = X_val[:, :, out_seg]
    X_train = X_train[:, :, inp_seg]
    X_val = X_val[:, :, inp_seg]

    return X_train, Y_train, X_val, Y_val


def augment_with_noise(X_train_full, inp_seg, out_seg, num_augmentations=2, noise_std=0.05):
    """
    X_train_full: original combined array (n_windows, window_size, n_features)
    inp_seg: input feature indices
    out_seg: output feature indices
    """
    augmented = [X_train_full]
    
    for _ in range(num_augmentations):
        X_train_full_aug = X_train_full.copy()
        
        # Only add noise to input segments
        noise_scale = noise_std * X_train_full[:, :, inp_seg].std(axis=(0,1), keepdims=True)
        noise = np.random.normal(0, noise_scale, X_train_full[:, :, inp_seg].shape)
        
        X_train_full_aug[:, :, inp_seg] += noise
        # out_seg stays unchanged
        
        augmented.append(X_train_full_aug)
    
    X_train_full_aug = np.concatenate(augmented, axis=0)
    
    # Shuffle
    idx = np.random.permutation(len(X_train_full_aug))
    X_train_full_aug = X_train_full_aug[idx]
    
    # Split after augmentation
    Y_train = X_train_full_aug[:, :, out_seg]
    X_train = X_train_full_aug[:, :, inp_seg]
    
    return X_train_full_aug
