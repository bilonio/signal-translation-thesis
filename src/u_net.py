import catppuccin
import matplotlib as mpl
from u_net_arch import train_model
from utils import save_eval_results, prepare_training, save_metrics, load_config, physical_metrics
from plot import plot_predictions, plot_losses
mpl.style.use(catppuccin.PALETTE.mocha.identifier)
from config import *
import numpy as np
import shutil
import json
from datetime import datetime
import os
from sklearn.preprocessing import MinMaxScaler
import argparse
import tensorflow as tf

# Without arguments the script behaves as before (config.yaml values, best-epoch selection).
# Final runs:   python src/u_net.py --fixed-epochs --seed 0
# Sensitivity:  python src/u_net.py --fixed-epochs --seed 0 --kernel-size 3 --learning-rate 1e-4 --participants id01 id02
parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=None)
parser.add_argument("--kernel-size", type=int, default=None)
parser.add_argument("--learning-rate", type=float, default=None)
parser.add_argument("--fixed-epochs", action="store_true", help="train for a fixed number of epochs and keep the last one")
parser.add_argument("--participants", nargs="+", default=PARTICIPANTS)
parser.add_argument("--tag", default="", help="suffix for the run folder")
args = parser.parse_args()
PARTICIPANTS = args.participants
if args.seed is not None:
    tf.keras.utils.set_random_seed(args.seed)

# Load configuration
cfg = load_config()
model_name = cfg["model"]["type"]

# Create a unique timestamped folder
timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
run_name = f"{timestamp}_{model_name}" + (f"_{args.tag}" if args.tag else "")
run_dir = os.path.join("experiments", run_name)
os.makedirs(run_dir, exist_ok=True)
with open(os.path.join(run_dir, "run_args.json"), "w") as f:
    json.dump({**vars(args),
               "kernel_size": args.kernel_size or cfg["model"]["parameters"]["kernel_size"],
               "learning_rate": args.learning_rate or cfg["training"]["learning_rate"],
               "epochs": cfg["training"]["epochs"]}, f, indent=2)

all_accuracies = []
global_best_loss = float("inf")
global_best_model = None
for participant_id in PARTICIPANTS:
    X_train, Y_train, X_val, Y_val = prepare_training(participant_id) # Load training and validation data
    # 1. Initialize separate scalers
    scaler_X = MinMaxScaler(feature_range=(-1, 1)) # or StandardScaler()
    scaler_Y = MinMaxScaler(feature_range=(-1, 1))
    
    # 2. Fit and Transform TRAINING data
    n_samples, seq_len, n_features = X_train.shape
    X_train = scaler_X.fit_transform(X_train.reshape(-1, n_features)).reshape(n_samples, seq_len, n_features)
    Y_train = scaler_Y.fit_transform(Y_train.reshape(-1, Y_train.shape[-1])).reshape(Y_train.shape)
    
    # 3. TRANSFORM ONLY validation data (Do NOT use fit_transform here!)
    X_val = scaler_X.transform(X_val.reshape(-1, X_val.shape[-1])).reshape(X_val.shape)
    Y_val = scaler_Y.transform(Y_val.reshape(-1, Y_val.shape[-1])).reshape(Y_val.shape)

    # Save the scalers so the model can be applied to new signals later (e.g. compare_event_routes.py)
    scaler_dir = os.path.join(run_dir, "model_weights", participant_id)
    os.makedirs(scaler_dir, exist_ok=True)
    with open(os.path.join(scaler_dir, "scalers.json"), "w") as f:
        json.dump({"X_min": scaler_X.data_min_.tolist(), "X_max": scaler_X.data_max_.tolist(),
                   "Y_min": scaler_Y.data_min_.tolist(), "Y_max": scaler_Y.data_max_.tolist(),
                   "feature_range": [-1, 1]}, f)

    # Train the model for a specific participant
    history = train_model(X_train, Y_train, X_val, Y_val, run_dir=run_dir, participant_id=participant_id,
                          kernel_size=args.kernel_size, learning_rate=args.learning_rate, fixed_epochs=args.fixed_epochs)

    if history is not None:
        print("Model trained successfully.")
    else:
        print("Model training failed due to insufficient data.")

    # Plot training history
    if history is not None:
        plot_losses(model_name, history, participant_id, run_dir)
        # Plot generator output and compare with expected output

        true_output = Y_val.copy()  # Example true output channels
        input = X_val.copy()  # Take a single sample for prediction
        predicted_output = history.model.predict(input)
        predicted_output_rescaled = scaler_Y.inverse_transform((predicted_output.reshape(-1, predicted_output.shape[-1]))).reshape(predicted_output.shape)
        true_output_rescaled = scaler_Y.inverse_transform(true_output.reshape(-1, true_output.shape[-1])).reshape(true_output.shape)
        plot_predictions(true_output_rescaled, predicted_output_rescaled, model_name, participant_id, run_dir)

    # Evaluate the model on validation data, in physical units (m/s^2) after undoing the [-1, 1] scaling
    eval_results = physical_metrics(true_output_rescaled, predicted_output_rescaled)
    print(f"Validation metrics (m/s^2): {eval_results}")
    save_eval_results(eval_results, model_name, participant_id, run_dir)
    all_accuracies.append(eval_results)

    current_loss = eval_results['mse']
        
    # Check if this is the best model across ALL participants
    if current_loss < global_best_loss:
        global_best_loss = current_loss
        # Save the model weights or the entire model
        history.model.save(f'{run_dir}/best_overall/best_overall_unet_model.h5')
        print(f"--- NEW GLOBAL BEST! Participant {participant_id} (Loss: {global_best_loss:.4f}) ---")


# 1. Get the list of all metric names from your results (excluding metadata)
# We look at the first entry in all_accuracies to see what we measured
metrics_to_process = [k for k in all_accuracies[0].keys() if k not in ['model_name', 'timestamp', 'pid']]

# 2. Initialize a dictionary where each stat is a list
# We add 'metric' at the start to keep track of which row is which
summary_data = {
    'metric': [],
    'mean': [],
    'median': [],
    'std': [],
    'q1': [],
    'q3': []
}

# 3. Loop through each metric name (loss, mse_x, etc.)
for m in metrics_to_process:
    # Extract the values for this specific metric across all participants
    # We use .item() to convert numpy scalars to clean Python floats
    values = [d[m] for d in all_accuracies]
    
    summary_data['metric'].append(m)
    summary_data['mean'].append(float(np.mean(values)))
    summary_data['median'].append(float(np.median(values)))
    summary_data['std'].append(float(np.std(values)))
    summary_data['q1'].append(float(np.percentile(values, 25)))
    summary_data['q3'].append(float(np.percentile(values, 75)))

# 4. Print and Save
print(f"{model_name} Final Summary:\n{summary_data}")
save_metrics(summary_data, model_name, run_dir)

shutil.copy("./src/config.yaml", os.path.join(run_dir, "config_used.yaml"))