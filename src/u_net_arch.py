import tensorflow as tf
from src.utils import setup_callbacks, load_config
from src.core import build_unet
from src.loss import mse_x, mse_y, mse_z, mae_x, mae_y, mae_z
import os
import numpy as np

# Train the model
def train_model(X_train, Y_train, X_val, Y_val, run_dir, participant_id='id01',
                kernel_size=None, learning_rate=None, fixed_epochs=False):
    """
    fixed_epochs=False: keep the epoch with the lowest val_loss and lower the LR when val_loss stalls.
        Both look at the held-out participant, so the reported metrics are slightly optimistic.
    fixed_epochs=True: train for exactly `epochs` with a cosine LR decay to 0 and keep the last epoch.
        The held-out participant is only used for logging, never for any decision.
    """
    cfg = load_config()
    training = cfg["training"]
    epochs = training["epochs"]
    batch_size = training["batch_size"]
    learning_rate = learning_rate or training["learning_rate"]
    model_name = cfg["model"]["type"]
    kernel_size = kernel_size or cfg["model"]["parameters"]["kernel_size"]
    window_size = cfg["dataset"]["parameters"]["window_size"]

    # Define and Create Directory Paths for Model Visualizations and Weights
    png_dir = os.path.join(run_dir, "model_visualizations")
    weights_dir = os.path.join(run_dir, "model_weights", participant_id)

    # exist_ok=True prevents errors if the folder already exists
    os.makedirs(png_dir, exist_ok=True)
    os.makedirs(weights_dir, exist_ok=True)
    
    # Define File Paths
    png_path = os.path.join(png_dir, "unet_model.png")
    checkpoint_path = os.path.join(weights_dir, "unet_model.h5") 

    generator = build_unet((window_size, 3), kernel_size=kernel_size, output_channels=3)
    tf.keras.utils.plot_model(
        generator,
        show_shapes=True,
        dpi=64,
        to_file=png_path
    )
    # Build the model
    if fixed_epochs:
        steps_per_epoch = int(np.ceil(len(X_train) / batch_size))
        learning_rate = tf.keras.optimizers.schedules.CosineDecay(learning_rate, decay_steps=epochs * steps_per_epoch)
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    generator.compile(optimizer=optimizer, loss='mse', metrics=['mse', mae_x, mae_y, mae_z, mse_x, mse_y, mse_z])

    if fixed_epochs:
        history_dir = os.path.join(run_dir, "training_history", participant_id)
        os.makedirs(history_dir, exist_ok=True)
        my_callbacks = [tf.keras.callbacks.CSVLogger(os.path.join(history_dir, f"{model_name}_history.csv"))]
    else:
        my_callbacks = setup_callbacks(model_name, run_dir, participant_id)
    # Train the model
    history = generator.fit(
        X_train, Y_train,
        validation_data=(X_val, Y_val),
        callbacks=my_callbacks,
        epochs=epochs,
        batch_size=batch_size
    )
    if fixed_epochs:
        generator.save(checkpoint_path)
    else:
        generator.load_weights(checkpoint_path)

    return history

