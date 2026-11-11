"""
Structured RNN for Gait Event Detection
========================================
Architecture: 2x Bidirectional LSTM (50 units, dropout 0.2)
Loss: Structural hinge loss on IC and TO event timings
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from src.utils import prepare_training


# ─────────────────────────────────────────────
# 1. MODEL
# ─────────────────────────────────────────────

def build_structured_rnn(seq_len, n_features=3, hidden_units=50, dropout=0.2):
    """
    Builds the Bi-LSTM encoder that outputs per-timestep event likelihoods.

    Input:  (batch, seq_len, n_features)  — 3D tibial acceleration
    Output: (batch, seq_len, 2)           — [IC_likelihood, TO_likelihood]
    """
    inputs = keras.Input(shape=(seq_len, n_features), name="acceleration")

    # ── Bi-LSTM layer 1 ──
    x = layers.Bidirectional(
        layers.LSTM(hidden_units, return_sequences=True, dropout=dropout),
        name="bilstm_1"
    )(inputs)

    # ── Bi-LSTM layer 2 ──
    x = layers.Bidirectional(
        layers.LSTM(hidden_units, return_sequences=True, dropout=dropout),
        name="bilstm_2"
    )(x)

    # ── Per-timestep projection → event likelihoods ──
    # Sigmoid squashes output to [0, 1] — interpreted as event probability
    outputs = layers.TimeDistributed(
        layers.Dense(2, activation="sigmoid"),
        name="event_likelihoods"
    )(x)   # shape: (batch, seq_len, 2)  — channel 0=IC, channel 1=TO

    model = keras.Model(inputs, outputs, name="StructuredRNN")
    return model


# ─────────────────────────────────────────────
# 2. STRUCTURED HINGE LOSS
# ─────────────────────────────────────────────
#
# The paper defines:
#   l(w, x, y) = max(0, Δ(y, y*) + score(x, y*) − score(x, y))
#
# where Δ(y, y*) = |y_IC − y*_IC| + |y_TO − y*_TO|   (timing error in samples)
#
# We implement a differentiable approximation:
#   • The "score" for a sequence is the sum of predicted likelihoods at the
#     event positions — higher likelihood at the true IC/TO = better score.
#   • The "most violated constraint" y* is approximated by the argmax of
#     the predicted likelihoods (the model's current best guess).
#   • Δ is the sample-distance between true and predicted event positions.
#
# This gives a fully differentiable loss that can be trained with SGD/Adam.

def predicted_event_positions(likelihoods):
    """
    Returns the argmax position for IC (channel 0) and TO (channel 1).
    Shape in: (batch, seq_len, 2)
    Shape out: ic_pos (batch,), to_pos (batch,)  — integer indices
    """
    ic_pos = tf.argmax(likelihoods[:, :, 0], axis=1)  # (batch,)
    to_pos = tf.argmax(likelihoods[:, :, 1], axis=1)  # (batch,)
    return ic_pos, to_pos


def structural_hinge_loss(y_true_ic, y_true_to, likelihoods, margin_scale=1.0):
    """
    Structural hinge loss.

    Args:
        y_true_ic:    (batch,) int — true IC sample index within the stride
        y_true_to:    (batch,) int — true TO sample index within the stride
        likelihoods:  (batch, seq_len, 2) float — model output
        margin_scale: scales the timing-error margin (default 1 = 1 sample)

    Returns:
        scalar loss (mean over batch)
    """
    batch_size = tf.shape(likelihoods)[0]
    seq_len    = tf.shape(likelihoods)[1]

    # ── Predicted (most-violated) positions ──
    pred_ic, pred_to = predicted_event_positions(likelihoods)   # (batch,)

    # ── Timing-error margin  Δ(y, y*) ──
    delta = (
        tf.abs(tf.cast(y_true_ic, tf.float32) - tf.cast(pred_ic, tf.float32)) +
        tf.abs(tf.cast(y_true_to, tf.float32) - tf.cast(pred_to, tf.float32))
    ) * margin_scale    # (batch,)

    # ── Score at TRUE positions:  Φ(x, y) ──
    batch_idx = tf.range(batch_size)

    true_ic_idx = tf.stack([batch_idx, tf.cast(y_true_ic, tf.int32)], axis=1) 
    true_to_idx = tf.stack([batch_idx, tf.cast(y_true_to, tf.int32)], axis=1)

    score_true = (
        tf.gather_nd(likelihoods[:, :, 0], true_ic_idx) +
        tf.gather_nd(likelihoods[:, :, 1], true_to_idx)
    )   # (batch,)

    # ── Score at PREDICTED positions:  Φ(x, y*) ──
    pred_ic_idx = tf.stack([batch_idx, tf.cast(pred_ic, tf.int32)], axis=1)
    pred_to_idx = tf.stack([batch_idx, tf.cast(pred_to, tf.int32)], axis=1)

    score_pred = (
        tf.gather_nd(likelihoods[:, :, 0], pred_ic_idx) +
        tf.gather_nd(likelihoods[:, :, 1], pred_to_idx)
    )   # (batch,)

    # ── Hinge:  max(0, Δ + score_pred − score_true) ──
    loss = tf.maximum(0.0, delta + score_pred - score_true)   # (batch,)
    return tf.reduce_mean(loss)


# ─────────────────────────────────────────────
# 3. CONSTRAINED PEAK DETECTOR
# ─────────────────────────────────────────────
#
# Applied at inference time only (not differentiable, not used in training).
# Finds IC and TO as local maxima that satisfy biomechanical timing windows.

def constrained_peak_detection(
    ic_curve, to_curve,
    fs=60,
    to_ic_min_ms=167,    # 10 samples at 60Hz — your p5 swing duration
    to_ic_max_ms=667,    # 40 samples at 60Hz — your max swing duration
):
    """
    Selects IC and TO event times from the RNN likelihood curves.
    
    Convention: TO always precedes IC (swing phase window)
    Constraint: TO→IC gap must be 10-40 samples (167-667ms at 60Hz)

    Args:
        ic_curve: (seq_len,) — predicted IC likelihoods
        to_curve: (seq_len,) — predicted TO likelihoods
        fs:       sampling rate in Hz

    Returns:
        ic_sample: int  — predicted IC sample index
        to_sample: int  — predicted TO sample index
        valid:     bool — True if timing constraint satisfied
    """
    from scipy.signal import find_peaks

    min_dist = max(1, int(0.030 * fs))   # 30ms minimum distance between peaks (~2 samples)

    ic_peaks, _ = find_peaks(ic_curve, distance=min_dist)
    to_peaks, _ = find_peaks(to_curve, distance=min_dist)

    # Fallback to argmax if no peaks found
    if len(ic_peaks) == 0 or len(to_peaks) == 0:
        return int(np.argmax(ic_curve)), int(np.argmax(to_curve)), False

    # Convert ms constraints to samples
    gap_min = int(to_ic_min_ms * fs / 1000)   # 10 samples
    gap_max = int(to_ic_max_ms * fs / 1000)   # 40 samples

    best_score = -np.inf
    best_ic    = int(np.argmax(ic_curve))
    best_to    = int(np.argmax(to_curve))
    best_valid = False

    for ic in ic_peaks:
        for to in to_peaks:
            # Enforce TO → IC ordering (TO must come before IC)
            if to >= ic:
                continue

            gap = int(ic) - int(to)   # always positive now

            if gap_min <= gap <= gap_max:
                score = ic_curve[ic] + to_curve[to]
                if score > best_score:
                    best_score = score
                    best_ic    = int(ic)
                    best_to    = int(to)
                    best_valid = True

    return best_ic, best_to, best_valid


# ─────────────────────────────────────────────
# 4. TRAINING LOOP
# ─────────────────────────────────────────────

# def train(model, dataset, epochs=50, learning_rate=1e-1):
#     """
#     Custom training loop using the structural hinge loss.

#     `dataset` yields batches of:
#         (x, ic_labels, to_labels)
#         x:          (batch, seq_len, 3)   — acceleration signals
#         ic_labels:  (batch,)              — true IC sample index per stride
#         to_labels:  (batch,)              — true TO sample index per stride
#     """
#     optimizer = tf.keras.optimizers.Adam(learning_rate)
#     history   = []

#     for epoch in range(epochs):
#         epoch_losses = []

#         for x_batch, ic_batch, to_batch in dataset:
#             with tf.GradientTape() as tape:
#                 likelihoods = model(x_batch, training=True)
#                 loss = structural_hinge_loss(ic_batch, to_batch, likelihoods)

#             grads = tape.gradient(loss, model.trainable_variables)
#             optimizer.apply_gradients(zip(grads, model.trainable_variables))
#             epoch_losses.append(loss.numpy())

#         mean_loss = np.mean(epoch_losses)
#         history.append(mean_loss)

#         if (epoch + 1) % 10 == 0:
#             print(f"Epoch {epoch+1:3d}/{epochs}  loss={mean_loss:.4f}")

#     return history

def train(model, dataset, val_dataset=None, epochs=50, learning_rate=1e-1):
    optimizer = tf.keras.optimizers.Adam(learning_rate, clipnorm=1.0)
    history   = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):
        # Training
        epoch_losses = []
        for x_batch, ic_batch, to_batch in dataset:
            with tf.GradientTape() as tape:
                likelihoods = model(x_batch, training=True)
                loss = structural_hinge_loss(ic_batch, to_batch, likelihoods)
            grads = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(grads, model.trainable_variables))
            epoch_losses.append(loss.numpy())

        # Validation
        val_losses = []
        if val_dataset is not None:
            for x_batch, ic_batch, to_batch in val_dataset:
                likelihoods = model(x_batch, training=False)
                val_loss = structural_hinge_loss(ic_batch, to_batch, likelihoods)
                val_losses.append(val_loss.numpy())

        train_loss = np.mean(epoch_losses)
        val_loss   = np.mean(val_losses) if val_losses else None

        history["train_loss"].append(train_loss)
        if val_loss is not None:
            history["val_loss"].append(val_loss)

        if (epoch + 1) % 10 == 0:
            val_str = f"  val_loss={val_loss:.4f}" if val_loss is not None else ""
            print(f"Epoch {epoch+1:3d}/{epochs}  loss={train_loss:.4f}{val_str}")

    return history

import matplotlib.pyplot as plt

def plot_loss(history):
    plt.figure(figsize=(8, 4))
    plt.plot(history["train_loss"], label="Train Loss", linewidth=2)
    if history["val_loss"]:
        plt.plot(history["val_loss"], label="Val Loss", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training and Validation Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("loss_curve.png", dpi=150)
    plt.show()

def scale_per_example(data):
    """
    Standardizes each window (example) independently.
    Input shape: (N_windows, 256, 16)
    """
    # Calculate mean and std for each window and each feature
    # axis=1 is the 'timesteps' dimension (256)
    mean = np.mean(data, axis=1, keepdims=True)
    std = np.std(data, axis=1, keepdims=True)
    
    # Use a tiny epsilon (1e-8) to avoid division by zero if the sensor was still
    scaled_data = (data - mean) / (std + 1e-8)

    return scaled_data.astype('float32')

def segment_by_strides(signal, pairs, pre_samples, post_samples):
    """
    Segments the continuous signal into windows around TO-IC pairs.

    Args:
        signal (np.ndarray): (n_samples, n_features) — full time-series signal
        pairs (np.ndarray): (n_strides, 2) — each row is [to_sample, ic_sample]
        pre_samples (int): number of samples before TO to include in the window
        post_samples (int): number of samples after IC to include in the window
    Returns:
        windows_x: list of (window_len, n_features) arrays
        windows_y: list of (window_len, 2) arrays — one-hot labels for IC and TO
        window_starts: array of starting indices for each window in the original signal
    """
    windows_x, windows_y, window_starts  = [], [], []

    for to, ic in pairs:
        start = to - pre_samples
        end   = ic + post_samples

        if start < 0 or end > len(signal):
            continue

        window_len = end - start
        x_win = signal[start:end]
        y_win = np.zeros((window_len, 2), dtype=np.float32)

        y_win[to - start, 1] = 1.0   # TO channel (comes first)
        y_win[ic - start, 0] = 1.0   # IC channel (comes second)

        windows_x.append(x_win)
        windows_y.append(y_win)
        window_starts.append(start)

    return (windows_x, windows_y, np.array(window_starts))

from scipy.interpolate import interp1d

TARGET_LEN = 64

def resample_windows(windows_x, windows_y, target_len=TARGET_LEN):
    """Resamples the input windows to a target length.

    Args:
        windows_x (list of np.ndarray): List of input windows (each of shape (window_len, n_features)).
        windows_y (list of np.ndarray): List of label windows (each of shape (window_len, 2)).
        target_len (int, optional): Target length for resampling. Defaults to TARGET_LEN.

    Returns:
        np.ndarray: Resampled input windows (shape: (n_windows, target_len, n_features)).
        np.ndarray: Resampled label windows (shape: (n_windows, target_len, 2)).
    """
    X_res = np.zeros((len(windows_x), target_len, windows_x[0].shape[-1]), dtype=np.float32)
    Y_res = np.zeros((len(windows_y), target_len, 2), dtype=np.float32)

    for i, (x, y) in enumerate(zip(windows_x, windows_y)):
        old_len = len(x)
        old_idx = np.linspace(0, 1, old_len)
        new_idx = np.linspace(0, 1, target_len)

        # Resample signal (interpolate)
        for ch in range(x.shape[-1]):
            X_res[i, :, ch] = interp1d(old_idx, x[:, ch])(new_idx)

        # Resample labels (nearest neighbour — preserve binary spikes)
        for ch in range(2):
            Y_res[i, :, ch] = interp1d(old_idx, y[:, ch], kind='nearest')(new_idx)

    return X_res, Y_res


from scipy.optimize import linear_sum_assignment

def evaluate_detection(pred, ground_truth, tolerance_ms=500, fs=60, verbose=True):
    tolerance = int((tolerance_ms / 1000) * fs)
    pred         = np.array(pred)
    ground_truth = np.array(ground_truth)

    timing_errors   = np.array([])
    true_positives  = 0

    if len(pred) > 0 and len(ground_truth) > 0:
        # ── Optimal matching (Hungarian algorithm) ──
        cost = np.abs(pred[:, None] - ground_truth[None, :])  # (n_pred, n_gt)
        pred_idx, gt_idx = linear_sum_assignment(cost)

        # Keep only pairs within tolerance
        valid = cost[pred_idx, gt_idx] <= tolerance
        pred_idx = pred_idx[valid]
        gt_idx   = gt_idx[valid]

        true_positives = len(pred_idx)
        timing_errors  = (pred[pred_idx] - ground_truth[gt_idx]) / fs * 1000  # signed ms

    precision = true_positives / len(pred)          if len(pred) > 0          else 0
    recall    = true_positives / len(ground_truth)  if len(ground_truth) > 0  else 0
    f1        = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0

    if verbose:
        print(f"Tolerance:           {tolerance} frames ({tolerance_ms}ms)")
        print(f"Predicted events:    {len(pred)}")
        print(f"Ground truth events: {len(ground_truth)}")
        print(f"True positives:      {true_positives}")
        print(f"Precision:           {precision:.3f}")
        print(f"Recall:              {recall:.3f}")
        print(f"F1:                  {f1:.3f}")
        if len(timing_errors) > 0:
            print(f"Mean timing error:   {np.mean(np.abs(timing_errors)):.1f} ms")
            print(f"Std timing error:    {np.std(timing_errors):.1f} ms")
            print(f"Bias (mean signed):  {np.mean(timing_errors):.1f} ms  "
                  f"({'late' if np.mean(timing_errors) > 0 else 'early'})")

    return {
        'precision':      precision,
        'recall':         recall,
        'f1':             f1,
        'tp':             true_positives,
        'fp':             len(pred) - true_positives,
        'fn':             len(ground_truth) - true_positives,
        'timing_errors':  timing_errors,
        'mean_abs_error': float(np.mean(np.abs(timing_errors))) if len(timing_errors) > 0 else None,
    }

# ── Extract event times from continuous signal ──
def get_pairs(Y_cont, gap_min=10, gap_max=40):
    """Extract TO-IC pairs from the continuous signal.

    Args:
        Y_cont (_type_): (n_samples, 2) array — continuous one-hot labels for IC and TO
        gap_min (int, optional): Minimum gap between TO and IC in samples. Defaults to 10.
        gap_max (int, optional): Maximum gap between TO and IC in samples. Defaults to 40.

    Returns:
        np.array(pairs): (n_pairs, 2) array — each row is [to_sample, ic_sample] for valid pairs
    """
    ic_times = np.where(Y_cont[:, 0] == 1)[0] # Indices of IC events in the continuous signal (n_samples,)
    to_times = np.where(Y_cont[:, 1] == 1)[0] # Indices of TO events in the continuous signal (n_samples,)
    pairs = []
    for ic in ic_times:
        preceding_tos = to_times[to_times < ic]
        if len(preceding_tos) == 0:
            continue
        to  = preceding_tos[-1]
        gap = ic - to
        if gap_min <= gap <= gap_max:
            pairs.append((to, ic))
    return np.array(pairs)


if __name__ == "__main__":
    
    # X_train, y_train, X_val, y_val = prepare_training("id01")  # This function should load data and prepare it for training
    # X_train = scale_per_example(X_train)
    # X_val = scale_per_example(X_val)
    # y_train = y_train.reshape(-1, 2) # (N*seq_len, 2)
    # X_train = X_train.reshape(-1, X_train.shape[-1]) # (N*seq_len, n_features)
    # ic_labels = y_train[:, 0]  # (N*seq_len,) — true IC positions as one-hot
    # to_labels = y_train[:, 1]  # (N*seq_len,) — true TO positions as one-hot

    # ic_times = np.where(ic_labels == 1)[0]  # Indices of IC events in the flattened array
    # to_times = np.where(to_labels == 1)[0]  # Indices of TO events in the flattened array


    # # Also check pairing — each IC should have one nearby TO
    # for i in range(10):
    #     ic = ic_times[i]
    #     # Find the closest TO
    #     closest_to = to_times[np.argmin(np.abs(to_times - ic))]
    #     print(f"IC[{i}] = {ic:6d}  →  closest TO = {closest_to:6d}  gap = {abs(closest_to - ic):3d} samples  ({abs(closest_to-ic)/60*1000:.0f}ms)")

    # # Pair each IC with the TO that immediately precedes it
    # pairs = []

    # for ic in ic_times:
    #     # Find all TOs that come before this IC
    #     preceding_tos = to_times[to_times < ic]
        
    #     if len(preceding_tos) == 0:
    #         continue   # no TO before this IC — skip (boundary artifact like IC[0]=0)
        
    #     # Take the closest preceding TO
    #     to = preceding_tos[-1]   # last one before IC
    #     gap = ic - to

    #     # Sanity check: gap should be 15–35 samples (250–583ms) based on your data
    #     if 10 <= gap <= 40:
    #         pairs.append((to, ic))

    # pairs = np.array(pairs)   # (n_strides, 2) — columns: [to_sample, ic_sample]
    # print(f"Found {len(pairs)} valid TO→IC pairs")
    # print(f"Gap stats: mean={np.diff(pairs).mean():.1f}  std={np.diff(pairs).std():.1f}  "
    #     f"min={np.diff(pairs).min()}  max={np.diff(pairs).max()} samples")

    # # Preview
    # for to, ic in pairs[:10]:
    #     print(f"TO={to:6d} → IC={ic:6d}  gap={ic-to:3d} samples ({(ic-to)/60*1000:.0f}ms)")

    # # Inter-stride gap: TO[i] to TO[i+1] = full stride duration
    # to_samples = pairs[:, 0]
    # ic_samples = pairs[:, 1]

    # stride_durations = np.diff(to_samples)   # TO-to-TO = one full stride
    # swing_durations  = ic_samples - to_samples  # TO-to-IC = swing phase (already have this)
    # stance_durations = to_samples[1:] - ic_samples[:-1]  # IC-to-next-TO = stance phase

    # print("Swing duration (TO→IC):")
    # print(f"  mean={swing_durations.mean():.1f}  std={swing_durations.std():.1f}  "
    #     f"p5={np.percentile(swing_durations,5):.0f}  p95={np.percentile(swing_durations,95):.0f} samples")

    # print("\nStance duration (IC→TO):")
    # print(f"  mean={stance_durations.mean():.1f}  std={stance_durations.std():.1f}  "
    #     f"p5={np.percentile(stance_durations,5):.0f}  p95={np.percentile(stance_durations,95):.0f} samples")

    # print("\nFull stride (TO→TO):")
    # print(f"  mean={stride_durations.mean():.1f}  std={stride_durations.std():.1f}  "
    #     f"p5={np.percentile(stride_durations,5):.0f}  p95={np.percentile(stride_durations,95):.0f} samples")
    
    # swing_p95  = 30   # max swing duration
    # stance_p95 = 47   # max stance duration

    # pre_samples  = stance_p95 // 2   # = 23
    # post_samples = stance_p95 // 2   # = 23
    # window_size  = pre_samples + swing_p95 + post_samples  # = 23 + 30 + 23 = 76

    # print(f"pre_samples  = {pre_samples}")   # 23
    # print(f"post_samples = {post_samples}")  # 23
    # print(f"window_size  = {window_size}")   # 76 samples = 1267ms



    # windows_x, windows_y, window_starts = segment_by_strides(
    #     signal       = X_train,
    #     pairs        = pairs,
    #     pre_samples  = 23,
    #     post_samples = 23,
    # )

    # # Step 2: resample all windows to fixed length
    # X_windows, Y_windows = resample_windows(windows_x, windows_y, target_len=64)

    # print(f"X shape: {X_windows.shape}")   # expect (30977, 76, 11)
    # print(f"Y shape: {Y_windows.shape}")   # expect (30977, 76, 2)

    # # Verify events are never at the edges
    # ic_positions = np.argmax(Y_windows[:, :, 0], axis=1)
    # to_positions = np.argmax(Y_windows[:, :, 1], axis=1)

    # print(f"\nIC position in window: mean={ic_positions.mean():.1f}  "
    #     f"min={ic_positions.min()}  max={ic_positions.max()}")
    # print(f"TO position in window: mean={to_positions.mean():.1f}  "
    #     f"min={to_positions.min()}  max={to_positions.max()}")

    # # Each stride is resampled to a fixed seq_len (e.g. 200 samples = 1 s at 200 Hz).
    # SEQ_LEN    = 76   # samples per stride
    # N_FEATURES = 11    # x, y, z acceleration
    # BATCH_SIZE = 128
    # N_STRIDES  = X_windows.shape[0]   # total strides in dataset

    # ds = (
    #     tf.data.Dataset
    #     .from_tensor_slices((X_windows, Y_windows[:, :, 0], Y_windows[:, :, 1]))  # (x, ic_labels, to_labels)
    #     .shuffle(N_STRIDES)
    #     .batch(BATCH_SIZE)
    #     .prefetch(tf.data.AUTOTUNE)
    # )



    # # ── Build & summarise ──
    # model = build_structured_rnn(seq_len=SEQ_LEN, n_features=N_FEATURES)
    # model.summary()

    # # ── Train ──
    # history = train(model, ds, epochs=30)

    # # ── Inference on one stride ──
    # sample_x     = X_val[:1]                              # (1, 128, 3)
    # likelihoods  = model(sample_x, training=False)    # (1, 128, 2)
    # ic_curve     = likelihoods[0, :, 0].numpy()
    # to_curve     = likelihoods[0, :, 1].numpy()

    # ic_pred, to_pred, valid = constrained_peak_detection(ic_curve, to_curve, fs=60)
    # # True: extract index from binary label vector (same format as prediction)
    # ic_true = int(np.argmax(y_val[0, :, 0]))
    # to_true = int(np.argmax(y_val[0, :, 1]))

    # # Compare like-for-like
    # print(f"IC  — predicted: sample {ic_pred:3d}  |  true: sample {ic_true:3d}  |  error: {abs(ic_pred - ic_true)} samples  ({abs(ic_pred - ic_true)/60*1000:.1f} ms)")
    # print(f"TO  — predicted: sample {to_pred:3d}  |  true: sample {to_true:3d}  |  error: {abs(to_pred - to_true)} samples  ({abs(to_pred - to_true)/60*1000:.1f} ms)")
    # print(f"Timing constraints met: {valid}")

    # ── Load and scale ──
    X_train_raw, Y_train_raw, X_val_raw, Y_val_raw = prepare_training("id01")
    X_train_raw = scale_per_example(X_train_raw)   # (N, seq_len, 11)
    X_val_raw   = scale_per_example(X_val_raw)

    # ── Flatten to continuous signal for event extraction ──
    X_train_cont = X_train_raw.reshape(-1, X_train_raw.shape[-1])  # (N*seq_len, 11)
    Y_train_cont = Y_train_raw.reshape(-1, 2)                       # (N*seq_len, 2)
    X_val_cont   = X_val_raw.reshape(-1, X_val_raw.shape[-1])
    Y_val_cont   = Y_val_raw.reshape(-1, 2)


    train_pairs = get_pairs(Y_train_cont)
    val_pairs   = get_pairs(Y_val_cont)

    print(f"Train pairs: {len(train_pairs)}, Val pairs: {len(val_pairs)}")

    # ── Segment + resample ──
    PRE  = 23
    POST = 23
    TARGET_LEN = 64

    windows_x_tr, windows_y_tr, window_starts_train = segment_by_strides(X_train_cont, train_pairs, PRE, POST)
    windows_x_val, windows_y_val, window_starts_val = segment_by_strides(X_val_cont,  val_pairs,   PRE, POST)

    X_train, Y_train = resample_windows(windows_x_tr,  windows_y_tr,  target_len=TARGET_LEN)
    X_val,   Y_val   = resample_windows(windows_x_val, windows_y_val, target_len=TARGET_LEN)

    print(f"Train: {X_train.shape}, Val: {X_val.shape}")

    # Verify
    ic_pos = np.argmax(Y_train[:, :, 0], axis=1)
    to_pos = np.argmax(Y_train[:, :, 1], axis=1)
    print(f"TO position: mean={to_pos.mean():.1f}  min={to_pos.min()}  max={to_pos.max()}")
    print(f"IC position: mean={ic_pos.mean():.1f}  min={ic_pos.min()}  max={ic_pos.max()}")

    # ── Build dataset with scalar labels ──
    ic_train = np.argmax(Y_train[:, :, 0], axis=1).astype(np.int32)  # (N,) scalar indices
    to_train = np.argmax(Y_train[:, :, 1], axis=1).astype(np.int32)

    ds = (
        tf.data.Dataset
        .from_tensor_slices((X_train, ic_train, to_train))
        .shuffle(5000)
        .batch(128, drop_remainder=True)
        .prefetch(tf.data.AUTOTUNE)
    )

    # Build val dataset
    ic_val = np.argmax(Y_val[:, :, 0], axis=1).astype(np.int32)
    to_val = np.argmax(Y_val[:, :, 1], axis=1).astype(np.int32)

    ds_val = (
        tf.data.Dataset
        .from_tensor_slices((X_val, ic_val, to_val))
        .batch(128, drop_remainder=False)   # no shuffle, no drop for val
        .prefetch(tf.data.AUTOTUNE)
    )


    # ── Build and train ──
    SEQ_LEN, N_FEATURES = TARGET_LEN, 11   # 64, 11

    model = build_structured_rnn(seq_len=SEQ_LEN, n_features=N_FEATURES)
    model.summary()
    history = train(model, ds, ds_val, epochs=30, learning_rate=1e-3)
    plot_loss(history)
    model.save("gait_model.keras")
    # Load model for evaluation
    model = keras.models.load_model("gait_model.keras", custom_objects={"structural_hinge_loss": structural_hinge_loss})

    # ── Evaluate on validation set ──
    likelihoods_all = model.predict(X_val, batch_size=128)   # (n_val, 64, 2)

    # Call once per window, unpack all three values
    detections = [
        constrained_peak_detection(likelihoods_all[i, :, 0], likelihoods_all[i, :, 1], fs=60)
        for i in range(len(X_val))
    ]

    ic_preds = np.array([d[0] for d in detections], dtype=np.int32)
    to_preds = np.array([d[1] for d in detections], dtype=np.int32)
    valid    = np.array([d[2] for d in detections], dtype=bool)

    print(f"Windows with valid constraints: {valid.sum()} / {len(valid)} ({valid.mean()*100:.1f}%)")

    ic_trues = np.argmax(Y_val[:, :, 0], axis=1)
    to_trues = np.argmax(Y_val[:, :, 1], axis=1)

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

