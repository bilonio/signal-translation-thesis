import catppuccin
import os
import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from pathlib import Path

# Set the style to Catppuccin
mpl.style.use(catppuccin.PALETTE.mocha.identifier)


script_dir = os.path.dirname(os.path.realpath(__file__))
parent_dir = os.path.dirname(script_dir)
data_dir = os.path.join(parent_dir, "data")
# Create directories for the plots
plot_dir = os.path.join(parent_dir, "plots")

participants = [f"id{str(i).zfill(2)}" for i in range(1, 26)]  # id01 to id25 
# exclude participants id06, id09, id11, id20, id21
# participants = [pid for pid in participants if pid not in ["id06", "id09", "id11", "id20", "id21"]]
courses = ["courseA", "courseB", "courseC"]

csv_files_raw = {}
csv_files_preprocessed = {}

# Set up the paths for raw and preprocessed CSV files
for pid in participants:
    csv_files_raw[pid] = {}
    csv_files_preprocessed[pid] = {}
    for course in courses:
        csv_files_preprocessed[pid][course] = {}
        csv_files_raw[pid][course] = os.path.join(
            data_dir, pid, course, "raw_magnitude_xsens.csv"
        )
        csv_files_preprocessed[pid][course] = os.path.join(
            data_dir, pid, course, "preprocessed_xsens.csv"
        )


def plot_csv_features(csv_file, features, path, plot_dir,processed=False, ylabel="Value", start=0):
    # Read the CSV file
    df = pd.read_csv(csv_file, header=0, low_memory=False)

    # Extract sample rate from the DataFrame
    df["time"] = pd.to_datetime(df["time"], unit="ms")
    avg_interval = df["time"].diff().mean().total_seconds() * 1000  # in milliseconds
    sample_rate = (1000 / avg_interval)  # Convert to samples per second
    # Number of samples to plot
    num_samples = int(sample_rate) * 16  # Adjust as needed

    # Plot features from the DataFrame

    # extract participant id and course from the path
    participant_id, course_name = list(path.items())[0]
    plt.figure(figsize=(12, 12))

    # Subplot for each segment
    for feature in features:
        plt.subplot(len(features), 1, features.index(feature) + 1)
        for i, feature_set in enumerate(feature):
            plt.plot(
                df[feature_set][start:start+500],
                label=feature_set,
                color=plt.cm.tab10(i % 5),  # Use a colormap for different colors
            )
        plt.grid()
        plt.xlabel("Samples")
        plt.ylabel(ylabel)
        # Extract feature_set name for the title
        feature_name = feature[0].split("_")[
            :-1
        ]  # Remove the last part (e.g., 'x', 'y', 'z', 'q1', 'qi', 'qj', 'qk')
        plt.title(f"{participant_id}_{course_name}_{'_'.join(feature_name)}")
        plt.legend(loc="best", fontsize="small")

    plt.tight_layout()
    plt.subplots_adjust(hspace=2)

    # Determine the directory based on whether the data is processed or raw
    if processed:
        dir = os.path.join(plot_dir,"preprocessed", participant_id, course_name)
    else:
        dir = os.path.join(plot_dir, "raw", participant_id, course_name)

    if not os.path.exists(dir):
        os.makedirs(dir)
    # Extract title from ylabel
    title = ylabel.split("_")[0]  # Get the first part of ylabel
    filename = f"{participant_id}_{course_name}_{title}.svg"
    # Save the plot in the corresponding directory
    plt.savefig(os.path.join(dir, filename), format="svg")


def plot_data(csv_files, processed=False):
    segments = [
        "RightForeArm",
        "RightLowerLeg",
    ]

    positions = ["x", "y", "z"]

    quaternions = ["q1", "qi", "qj", "qk"]

    features_acceleration = [
        [f"sensorFreeAcceleration_{segment}_{pos}" for pos in positions] + [f"sensorFreeAcceleration_{segment}_magnitude"] for segment in segments 
    ]

    features_orientation = [
        [f"sensorOrientation_{segment}_{quat}" for quat in quaternions]
        for segment in segments
    ]

    for pid, courses in csv_files.items():
        for course, csv_file in courses.items():
            if not os.path.exists(csv_file):
                print(f"CSV file does not exist: {csv_file}")
                continue

            # Create directory for the participant and course
            dir = os.path.join(data_dir, pid, course)
            if not os.path.exists(dir):
                os.makedirs(dir)

        # Plot acceleration and orientation segments
            plot_csv_features(
                csv_file,
                features_acceleration,
                path={pid: course},
                plot_dir=plot_dir,
                processed=processed,
                ylabel="Acceleration_(m/s²)",
                start = 50
            )
            plot_csv_features(
                csv_file,
                features_orientation,
                path={pid: course},
                plot_dir=plot_dir,
                processed=processed,
                ylabel="Orientation_(quaternion)",
                start= 50
            )

def plot_predictions(true_output:np.ndarray, predicted_output:np.ndarray, model_name:str, participant_id:str, run_dir: str):
    """
    Creates and saves comparative plots of true vs predicted output for specified model

    Args:
        true_output (np.ndarray): Array containing the true output data with dimensions (num_windows, 256, 3)
        predicted_output (np.ndarray): Array containing the predicted output data with dimensions (num_windows, 256, 3)
        model_name (str): String containing the name of the model that is being tested
        participant_id (str): Name of participant that is being used for validation
    """
    plt.figure(figsize=(12, 6))
    plt.subplot(3, 1, 1)
    plt.title(f'Ground Truth vs Prediction for {model_name}')
    plt.plot(true_output[50, :, 0], label='Grount Truth for Axis 0')
    plt.plot(predicted_output[50, :, 0], label='Prediction for Axis 0')
    plt.legend()
    plt.subplot(3, 1, 2)
    plt.plot(true_output[50, :, 1], label='Ground Truth for Axis 1')
    plt.plot(predicted_output[50, :, 1], label='Prediction for Axis 1')
    plt.legend()
    plt.subplot(3, 1, 3)
    plt.plot(true_output[50, :, 2], label='Ground Truth for Axis 2')
    plt.plot(predicted_output[50, :, 2], label='Prediction for Axis 2')
    plt.legend()
    plt.tight_layout()
    savedir = os.path.join(run_dir, 'model_plots', f"{participant_id}")
    if not os.path.exists(savedir):
        os.makedirs(savedir)
    plt.savefig(f"{savedir}/{model_name}.pdf")
    plt.close()
    # plt.show()


def plot_losses(model_name:str, history, participant_id:str, run_dir: str):
    """ 
    Creates and saves training and validation loss plots

    Args:
        model_name (str): Name of the model that is being tested
        history (_type_): Keras object containing model data
        participant_id (str): Name of the participant that is being used for validation
    """
    plt.figure(figsize=(12,6))
    plt.plot(history.history['loss'], label='train_loss')
    plt.plot(history.history['val_loss'], label='val_loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('Training and Validation Loss for RightForeArm to RightLowerLeg')

    savedir = os.path.join(run_dir, 'model_plots', f"{participant_id}")
    if not os.path.exists(savedir):
        os.makedirs(savedir)
    plt.savefig(f"{savedir}/{model_name}_loss.pdf")
    plt.close()
    # plt.show()

if __name__ == "__main__":
    print("Plotting raw data...")
    plot_data(csv_files_raw)
    print("Raw data plotting completed.")

    print("Plotting preprocessed data...")
    # plot_data(csv_files_preprocessed, processed=True)
    print("Preprocessed data plotting completed.")

    print("Plotting foot labels...")
    # plot_foot_labels(csv_files_preprocessed, plot_dir)
    print("Foot labels plotting completed.")
