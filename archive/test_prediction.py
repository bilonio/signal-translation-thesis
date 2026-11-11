from src.utils import prepare_training, load_data_from_csv
from src.rnn import segment_by_strides, get_pairs, resample_windows, constrained_peak_detection, evaluate_detection, scale_per_example
import numpy as np
import tensorflow as tf
import pandas as pd

model_path = "experiments/2026-05-15_221354_unet/model_weights/id01/unet_model.h5"
model = tf.keras.models.load_model(model_path, compile=False) # Load the trained model
X_train, y_train, X_val, y_val = prepare_training("id01") # Load and prepare the data
y_pred = model.predict(X_val) # Get predictions on the validation set
print("Predictions shape:", y_pred.shape) # Should be (n_samples, seq_len, 3)

acc_lowerleg = y_pred.reshape(-1, 3) # Reshape to (n_samples * seq_len, 3)

def calculate_magnitude(x, y, z):
    return np.sqrt(x**2 + y**2 + z**2)

def calculate_jerk(acc_x, acc_y, acc_z, acc_magnitude):
    jerk_x = np.gradient(acc_x)
    jerk_y = np.gradient(acc_y)
    jerk_z = np.gradient(acc_z)
    jerk_magnitude = np.sqrt(jerk_x**2 + jerk_y**2 + jerk_z**2)
    magnitude_jerk = np.gradient(acc_magnitude)
    return jerk_x, jerk_y, jerk_z, jerk_magnitude, magnitude_jerk

def calculate_roll_pitch(acc_x, acc_y, acc_z):
    roll = np.arctan2(acc_y, -acc_x) 
    pitch = np.arctan2(acc_z, np.sqrt(acc_y**2 + acc_x**2))
    return roll, pitch

acc_x = acc_lowerleg[:, 0]
acc_y = acc_lowerleg[:, 1]
acc_z = acc_lowerleg[:, 2]
acc_magnitude = calculate_magnitude(acc_x, acc_y, acc_z)
jerk_x, jerk_y, jerk_z, jerk_magnitude, magnitude_jerk = calculate_jerk(acc_x, acc_y, acc_z, acc_magnitude)
roll, pitch = calculate_roll_pitch(acc_x, acc_y, acc_z)
# Combine all features into a single array
features = np.column_stack((acc_x, acc_y, acc_z, acc_magnitude, jerk_x, jerk_y, jerk_z, jerk_magnitude, magnitude_jerk, roll, pitch)) # (n_samples * seq_len, 11)

# Scale features per example
features = features.reshape(-1, 256, 11) # Reshape back to (n_samples, seq_len, n_features)
features = scale_per_example(features) # Scale each window independently
features = features.reshape(-1, 11) # Reshape back to (n_samples * seq_len, n_features) for further processing

# Extract labels from the original data
df_A = load_data_from_csv("id01", "courseA", "preprocessed_xsens.csv") # Load the original data to get labels
df_B = load_data_from_csv("id01", "courseB", "preprocessed_xsens.csv")
df_C = load_data_from_csv("id01", "courseC", "preprocessed_xsens.csv")
df = pd.concat([df_A, df_B, df_C], ignore_index=True) # Combine data from all courses
labels = df[["insoles_RightFoot_is_step", "insoles_RightFoot_is_lifted"]].values # (n_samples, 2)

# convert labels to numpy array 
labels = np.array(labels) # (n_samples, 2) (IC, TO)

# Get TO-IC pairs from the labels
pairs = get_pairs(labels)

# Segment the features and labels into windows around TO-IC pairs
windows_x, windows_y, window_starts = segment_by_strides(features, pairs, pre_samples=23, post_samples=23)

# Resample to target length (e.g., 64 samples)
resampled_x, resampled_y = resample_windows(windows_x, windows_y, target_len=64) # (n_windows, 64, 11), (n_windows, 64, 2)

# Load gait detection model (RNN)
gait_model = tf.keras.models.load_model("gait_model.keras")

# Predict on the resampled windows
likelihoods = gait_model.predict(resampled_x, batch_size=128) # (n_windows, 64, 2)

# Apply constrained peak detection to find IC and TO events
detections = [
        constrained_peak_detection(likelihoods[i, :, 0], likelihoods[i, :, 1], fs=60)
        for i in range(len(resampled_x))
    ]

# Extract predicted IC and TO sample indices 
ic_preds = np.array([d[0] for d in detections], dtype=np.int32)
to_preds = np.array([d[1] for d in detections], dtype=np.int32)
valid    = np.array([d[2] for d in detections], dtype=bool)

# Extract true IC and TO sample indices from the resampled labels
ic_trues = np.argmax(resampled_y[:, :, 0], axis=1)
to_trues = np.argmax(resampled_y[:, :, 1], axis=1)

# Calculate errors in milliseconds (assuming 60 Hz sampling rate)
errors_ic = np.abs(ic_preds - ic_trues) / 60 * 1000   # ms
errors_to = np.abs(to_preds - to_trues) / 60 * 1000

print(f"\nIC  mean error: {np.mean(errors_ic):.1f} ms  ±  {np.std(errors_ic):.1f} ms")
print(f"TO  mean error: {np.mean(errors_to):.1f} ms  ±  {np.std(errors_to):.1f} ms")

print(f"IC  median error: {np.median(np.abs(ic_preds - ic_trues))/60*1000:.1f} ms")
print(f"TO  median error: {np.median(np.abs(to_preds - to_trues))/60*1000:.1f} ms")

# Single example inspection
print(f"\n--- Single example ---")
ic_pred, to_pred = ic_preds[0], to_preds[0]
ic_true, to_true = ic_trues[0], to_trues[0]
print(f"IC  — predicted: {ic_pred:3d}  true: {ic_true:3d}  error: {abs(ic_pred-ic_true)/60*1000:.1f} ms")
print(f"TO  — predicted: {to_pred:3d}  true: {to_true:3d}  error: {abs(to_pred-to_true)/60*1000:.1f} ms")


print("── IC detection ──")
ic_results = evaluate_detection(ic_preds, ic_trues, tolerance_ms=50, fs=60)

print("\n── TO detection ──")
to_results = evaluate_detection(to_preds, to_trues, tolerance_ms=50, fs=60)