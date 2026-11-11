import numpy as np
from src.utils import load_data_from_csv
import pandas as pd
from pathlib import Path
import os
import matplotlib.pyplot as plt
from scipy import signal
from src.config import *
import matplotlib as mpl
import catppuccin
from scipy.ndimage import gaussian_filter1d
mpl.style.use(catppuccin.PALETTE.mocha.identifier)


def calculate_magnitude(df, segments):
    """
    Calculate the magnitude of acceleration vectors.

    :param df: DataFrame containing acceleration and orientation data
    :return: DataFrame with new columns for magnitude of acceleration
    """
    for segment in segments:
        df[f"sensorFreeAcceleration_{segment}_magnitude"] = (
            df[f"sensorFreeAcceleration_{segment}_x"] ** 2
            + df[f"sensorFreeAcceleration_{segment}_y"] ** 2
            + df[f"sensorFreeAcceleration_{segment}_z"] ** 2
        ) ** 0.5

    return df

def calculate_jerk(df, segments):
    """
    Calculates Jerk using np.gradient for better stability at 60Hz.
    """
    for seg in segments:
        # 1. Jerk of individual components
        jx = np.gradient(df[f"sensorFreeAcceleration_{seg}_x"])
        jy = np.gradient(df[f"sensorFreeAcceleration_{seg}_y"])
        jz = np.gradient(df[f"sensorFreeAcceleration_{seg}_z"])
        
        df[f"sensorFreeAcceleration_{seg}_x_jerk"] = jx
        df[f"sensorFreeAcceleration_{seg}_y_jerk"] = jy
        df[f"sensorFreeAcceleration_{seg}_z_jerk"] = jz
        # 2. Magnitude of the jerk vector (Physical 'Sharpness')
        df[f"sensorFreeAcceleration_{seg}_jerk"] = np.sqrt(jx**2 + jy**2 + jz**2)
        
        # 3. Jerk of the Magnitude (Energy Change) - Very good for HS detection
        df[f"sensorFreeAcceleration_{seg}_magnitude_jerk"] = np.gradient(
            df[f"sensorFreeAcceleration_{seg}_magnitude"]
        )
    return df

def calculate_roll_pitch(df, segments):
    """
    Optimized for X-Axis being VERTICAL.
    Pitch: Forward/Backward tilt (Z vs X)
    Roll: Side-to-side tilt (Y vs X)
    """
    for seg in segments:
        ax = df[f"sensorFreeAcceleration_{seg}_x"]
        ay = df[f"sensorFreeAcceleration_{seg}_y"]
        az = df[f"sensorFreeAcceleration_{seg}_z"]

        # Pitch (Antero-posterior tilt)
        # Using -ax because gravity is 9.81 on the vertical axis
        df[f"sensorFreeAcceleration_{seg}_pitch"] = np.arctan2(az, np.sqrt(ay**2 + ax**2))
        
        # Roll (Medio-lateral tilt)
        df[f"sensorFreeAcceleration_{seg}_roll"] = np.arctan2(ay, -ax)
        
    return df

def create_gait_labels(df):
    """
    Reconstruct dense stance/swing label from sparse HS and TO markers.
    
    Logic:
    - At a HS (is_step=1): foot touches ground → stance starts (label=1)
    - At a TO (is_lifted=1): foot leaves ground → swing starts (label=0)
    - Forward-fill between events
    """
    n = len(df)
    label = np.zeros(n, dtype=np.int32)  # default: swing

    hs_indices = np.where(df['insoles_RightFoot_is_step'].values == 1)[0]
    to_indices = np.where(df['insoles_RightFoot_is_lifted'].values == 1)[0]

    # Mark events
    label[hs_indices] = 1   # stance starts at HS
    label[to_indices] = 0   # swing starts at TO

    # Merge and sort all events to forward-fill correctly
    events = sorted(
        [(idx, 1) for idx in hs_indices] +
        [(idx, 0) for idx in to_indices],
        key=lambda x: x[0]
    )

    # Forward-fill: from each event to the next, apply that label
    for i, (idx, lbl) in enumerate(events):
        next_idx = events[i + 1][0] if i + 1 < len(events) else n
        label[idx:next_idx] = lbl

    df['label_binary'] = label

    # Verify
    transitions_to = np.where(np.diff(label) == -1)[0]
    transitions_hs = np.where(np.diff(label) ==  1)[0]
    print(f"Stance frames: {label.sum()} ({label.mean()*100:.1f}%)")
    print(f"Swing frames:  {(1-label).sum()} ({(1-label).mean()*100:.1f}%)")
    print(f"Derived HS: {len(transitions_hs)} — GT HS: {df['insoles_RightFoot_is_step'].sum()}")
    print(f"Derived TO: {len(transitions_to)} — GT TO: {df['insoles_RightFoot_is_lifted'].sum()}")

    return df

def create_multiclass_labels(df):
    """
    4-class per-frame gait label:
    0 = Swing
    1 = IC (Initial Contact / Heel Strike)
    2 = Stance  
    3 = TO (Toe Off)
    
    Uses:
        insoles_RightFoot_is_step    → IC frames
        insoles_RightFoot_is_lifted  → TO frames
        reconstructed on_ground      → Stance/Swing frames
    """
    n = len(df)
    
    # Start by reconstructing stance/swing (same as before)
    label = np.zeros(n, dtype=np.int32)  # default: swing = 0

    hs_indices = np.where(df['insoles_RightFoot_is_step'].values == 1)[0]
    to_indices = np.where(df['insoles_RightFoot_is_lifted'].values == 1)[0]

    # Forward fill stance/swing
    events = sorted(
        [(idx, 2) for idx in hs_indices] +   # stance=2 starts at HS
        [(idx, 0) for idx in to_indices],     # swing=0 starts at TO
        key=lambda x: x[0]
    )

    for i, (idx, lbl) in enumerate(events):
        next_idx = events[i + 1][0] if i + 1 < len(events) else n
        label[idx:next_idx] = lbl

    # Now overwrite exact event frames with IC and TO labels
    label[hs_indices] = 1   # IC = 1 (overrides stance)
    label[to_indices] = 3   # TO = 3 (overrides swing)

    df['label_multiclass'] = label

    # Verify
    print(f"Swing (0):   {(label == 0).sum()} ({(label==0).mean()*100:.1f}%)")
    print(f"IC    (1):   {(label == 1).sum()} ({(label==1).mean()*100:.1f}%)")
    print(f"Stance(2):   {(label == 2).sum()} ({(label==2).mean()*100:.1f}%)")
    print(f"TO    (3):   {(label == 3).sum()} ({(label==3).mean()*100:.1f}%)")

    return df

def calculate_label_likelihood(df, sigma=2):
    """
    Converts discrete binary pulses (HS/TO) into continuous likelihood curves.
    
    :param df: DataFrame containing binary labels (0 or 1)
    :param segments: List of foot segments, e.g., ['Right', 'Left']
    :param sigma: Standard deviation for Gaussian kernel (2-3 is typical for 60Hz)
    :return: DataFrame with blurred likelihood columns
    """
    segments = ["Right", "Left"]  # Adjust based on your actual column naming
    for segment in segments:
        # Define the columns you want to blur
        # Adjust names to match your CSV: e.g., 'HS_Right' or 'heel_strike_Right'
        target_cols = [f"insoles_{segment}Foot_is_step", f"insoles_{segment}Foot_is_lifted"]

        for col in target_cols:
            if col in df.columns:
                # Ensure the data is float for the filter
                original_pulses = df[col].values.astype(float)
                
                # Apply the 1D Gaussian filter
                # This turns a [0,0,1,0,0] into a [0.05, 0.24, 0.4, 0.24, 0.05] curve
                blurred_signal = gaussian_filter1d(original_pulses, sigma=sigma)
                
                # Normalize so the peak is exactly 1.0 (optional but recommended)
                if np.max(blurred_signal) > 0:
                    blurred_signal = blurred_signal / np.max(blurred_signal)
                
                # Save as a new column or overwrite
                df[f"{col}_likelihood"] = blurred_signal
                
    return df


# Calculate metrics for data
def get_signal_stats(signal, prefix):
    """Returns a dictionary of stats for a given signal array."""
    return {
        f"{prefix}_mean": np.mean(signal),
        f"{prefix}_median": np.median(signal),
        f"{prefix}_std": np.std(signal),
        f"{prefix}_q1": np.percentile(signal, 25),
        f"{prefix}_q3": np.percentile(signal, 75),
        f"{prefix}_max": np.max(signal),
    }


def calculate_metrics(output_path, input_file: str):
    all_stats = []

    for p_id in PARTICIPANTS:
        for c_id in COURSES:
            df = load_data_from_csv(p_id, c_id, input_file)

            # Calculate Magnitudes (Vector Sum of X, Y, Z)
            rfa_mag = df["sensorFreeAcceleration_RightForeArm_magnitude"]
            rll_mag = df["sensorFreeAcceleration_RightLowerLeg_magnitude"]
            rfa_x = df["sensorFreeAcceleration_RightForeArm_x"]
            rfa_y = df["sensorFreeAcceleration_RightForeArm_y"]
            rfa_z = df["sensorFreeAcceleration_RightForeArm_z"]
            rll_x = df["sensorFreeAcceleration_RightLowerLeg_x"]
            rll_y = df["sensorFreeAcceleration_RightLowerLeg_y"]
            rll_z = df["sensorFreeAcceleration_RightLowerLeg_z"]

            # Combine identifiers with stats
            row = {"participant": p_id, "course": c_id}
            row.update(get_signal_stats(rfa_mag, "RFA_mag"))
            row.update(get_signal_stats(rll_mag, "RLL_mag"))
            row.update(get_signal_stats(rfa_x, "RFA_x"))
            row.update(get_signal_stats(rfa_y, "RFA_y"))
            row.update(get_signal_stats(rfa_z, "RFA_z"))
            row.update(get_signal_stats(rll_x, "RLL_x"))
            row.update(get_signal_stats(rll_y, "RLL_y"))
            row.update(get_signal_stats(rll_z, "RLL_z"))

            all_stats.append(row)

    # Final Result
    stats_df = pd.DataFrame(all_stats)
    print(stats_df.head())

    # Save the metrics to csv file
    stats_df.to_csv(output_path, index=False)
    return stats_df


def calculate_metrics_aggregated(output_path, input_file):
    all_stats = []

    for p_id in PARTICIPANTS:
        # Lists to store chunks of data from all courses for this participant
        p_rfa_mag_list = []
        p_rll_mag_list = []
        p_rfa_x_list, p_rfa_y_list, p_rfa_z_list = [], [], []
        p_rll_x_list, p_rll_y_list, p_rll_z_list = [], [], []

        for c_id in COURSES:
            df = load_data_from_csv(p_id, c_id, input_file)

            # Calculate and append chunks
            p_rfa_mag_list.append(df["sensorFreeAcceleration_RightForeArm_magnitude"])

            p_rll_mag_list.append(df["sensorFreeAcceleration_RightLowerLeg_magnitude"])

            p_rfa_x_list.append(df["sensorFreeAcceleration_RightForeArm_x"])
            p_rfa_y_list.append(df["sensorFreeAcceleration_RightForeArm_y"])
            p_rfa_z_list.append(df["sensorFreeAcceleration_RightForeArm_z"])
            p_rll_x_list.append(df["sensorFreeAcceleration_RightLowerLeg_x"])
            p_rll_y_list.append(df["sensorFreeAcceleration_RightLowerLeg_y"])
            p_rll_z_list.append(df["sensorFreeAcceleration_RightLowerLeg_z"])

        # CONCATENATE all course data into one master series for this participant
        row = {"participant": p_id, "course": "ALL_COURSES_AGGREGATED"}

        # Helper to combine lists and run stats
        row.update(get_signal_stats(pd.concat(p_rfa_mag_list), "RFA_mag"))
        row.update(get_signal_stats(pd.concat(p_rll_mag_list), "RLL_mag"))
        row.update(get_signal_stats(pd.concat(p_rfa_x_list), "RFA_x"))
        row.update(get_signal_stats(pd.concat(p_rfa_y_list), "RFA_y"))
        row.update(get_signal_stats(pd.concat(p_rfa_z_list), "RFA_z"))
        row.update(get_signal_stats(pd.concat(p_rll_x_list), "RLL_x"))
        row.update(get_signal_stats(pd.concat(p_rll_y_list), "RLL_y"))
        row.update(get_signal_stats(pd.concat(p_rll_z_list), "RLL_z"))

        all_stats.append(row)

    # Final Result
    stats_df = pd.DataFrame(all_stats)
    stats_df.to_csv(output_path, index=False)
    return stats_df


def get_average_psd(
    participants_list, courses_list, filename, base_data_dir=None, fs=100
):
    all_psds_forearm = []
    all_psds_lowerleg = []
    freqs = None

    for p_id in participants_list:
        for c_id in courses_list:
            # Adjust this to your actual data loading function
            df = load_data_from_csv(p_id, c_id, filename, base_data_dir)

            # Select the input sensor axis (e.g., Forearm X)
            sig_forearm = df["sensorFreeAcceleration_RightForeArm_magnitude"].values
            sig_lowerleg = df["sensorFreeAcceleration_RightLowerLeg_magnitude"].values

            # Compute PSD for this specific course
            f_forearm, psd_forearm = signal.welch(sig_forearm, fs, nperseg=256)
            all_psds_forearm.append(psd_forearm)
            freqs_forearm = f_forearm
            f_lowerleg, psd_lowerleg = signal.welch(sig_lowerleg, fs, nperseg=256)
            all_psds_lowerleg.append(psd_lowerleg)
            freqs_lowerleg = f_lowerleg

    # Average all spectra together
    avg_psd_forearm = np.mean(all_psds_forearm, axis=0)
    avg_psd_lowerleg = np.mean(all_psds_lowerleg, axis=0)
    return freqs_forearm, freqs_lowerleg, avg_psd_forearm, avg_psd_lowerleg


root = Path(os.getenv("PROJECT_ROOT"))
savedir = root / "data_metrics"
savedir.mkdir(parents=True, exist_ok=True)
save_path = str(savedir / "xsens_metrics_aggredated.csv")
# calculate_metrics_aggregated(save_path, "preprocessed_xsens.csv")

# --- EXECUTION ---
# 1. Get average spectrum for the GROUP
f_group_forearm, f_group_lowerleg, psd_group_forearm, psd_group_lowerleg = get_average_psd(
    PARTICIPANTS, COURSES, "preprocessed_xsens.csv", fs=60
)

# 2. Get average spectrum for YOUR data
base_data_dir = root / "sens-motion" / "data"
my_participant = ["bill"]
my_courses = [
    "2025-10-16T160000",
    "2025-10-19T200000",
    "2025-10-20T180000",
    "2025-10-26T193000",
    "2025-10-27T203000",
    "2025-10-28T180000",
]
# f_my, psd_my = get_average_psd(
#     my_participant, my_courses, "merged_with_magnitude.csv", base_data_dir, fs=60
# )

# 3. Plot the comparison
plt.figure(figsize=(10, 6))
plt.semilogy(
    f_group_forearm, psd_group_forearm, label="Group Average (Training) - Forearm", color="blue", linewidth=2
)
plt.semilogy(
    f_group_lowerleg, psd_group_lowerleg, label="Group Average (Training) - Lower Leg", color="red", linewidth=2, linestyle='--'
)
plt.xlabel("Frequency [Hz]")
plt.ylabel("Power Spectral Density [V**2/Hz]")
plt.title("Global Frequency Signature Comparison for Magnitude")
plt.legend()
plt.grid(True, which="both")
plt.savefig(root / "data_metrics" / "PSD_comp_mag_filtered.pdf")
# plt.show()


# Create your dataframe from the provided text
df_xsens = pd.read_csv("./data_metrics/xsens_metrics_aggredated.csv")
df_test = pd.read_csv("./sens-motion/metrics/sens_metrics.csv")


import seaborn as sns


def create_bar_plots(df, project_root):
    """
    Creates individual bar plots for each metric in metric_list.
    X-axis: Participants
    Y-axis: Metric Value
    """
    # Set the visual style
    # Define Catppuccin Mocha Hex Codes
    catppuccin_mocha = {
        "rosewater": "#f5e0dc",
        "flamingo": "#f2cdcd",
        "pink": "#f5c2e7",
        "mauve": "#cba6f7",
        "red": "#f38ba8",
        "maroon": "#eba0ac",
        "peach": "#fab387",
        "yellow": "#f9e2af",
        "green": "#a6e3a1",
        "teal": "#94e2d5",
        "sky": "#89dceb",
        "sapphire": "#74c7ec",
        "blue": "#89b4fa",
        "lavender": "#b4befe",
        "text": "#cdd6f4",
        "subtext1": "#bac2de",
        "subtext0": "#a6adc8",
        "overlay2": "#9399b2",
        "overlay1": "#7f849c",
        "overlay0": "#6c7086",
        "surface2": "#585b70",
        "surface1": "#45475a",
        "surface0": "#313244",
        "base": "#1e1e2e",
        "mantle": "#181825",
        "crust": "#11111b",
    }

    # Create a list of colors for the bars
    custom_palette = [
        catppuccin_mocha["mauve"],
        catppuccin_mocha["blue"],
        catppuccin_mocha["green"],
        catppuccin_mocha["peach"],
        catppuccin_mocha["maroon"],
        catppuccin_mocha["lavender"],
    ]

    # Set the background to match Mocha 'base' and text to 'text'
    plt.rcParams["axes.facecolor"] = catppuccin_mocha["base"]
    plt.rcParams["figure.facecolor"] = catppuccin_mocha["base"]
    plt.rcParams["text.color"] = catppuccin_mocha["text"]
    plt.rcParams["axes.labelcolor"] = catppuccin_mocha["text"]
    plt.rcParams["xtick.color"] = catppuccin_mocha["subtext1"]
    plt.rcParams["ytick.color"] = catppuccin_mocha["subtext1"]
    plt.rcParams["grid.color"] = catppuccin_mocha["surface1"]

    # Iterate through each metric to create a separate plot
    metric_list = df.drop(columns=['participant', 'course'])
    for metric in metric_list.columns:
        plt.figure(figsize=(12, 6))

        # Create the bar plot
        # We sort by participant id to keep the x-axis consistent
        ax = sns.barplot(
            data=df.sort_values("participant"),
            x="participant",
            y=metric,
            palette="viridis",
        )

        # Add labels and title
        plt.title(f"Comparison of {metric} Across Courses for test participant", fontsize=15)
        plt.xlabel("Participant", fontsize=12)
        plt.ylabel(f"{metric}", fontsize=12)
        plt.xticks(rotation=45)  # Rotate IDs if they overlap

        # Optional: Add a dashed line for the group mean to identify outliers
        group_mean = df[metric].mean()
        plt.axhline(
            group_mean,
            color="red",
            linestyle="--",
            label=f"Group Mean: {group_mean:.2f}",
        )
        plt.legend()

        plt.tight_layout()
        save_path = project_root / 'data_metrics' / f"{metric}.pdf"
        plt.savefig(save_path)


# --- Example Usage ---
# create_bar_plots(df_xsens, root)
