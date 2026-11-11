from sklearn.preprocessing import RobustScaler, MinMaxScaler
from sklearn.pipeline import Pipeline
import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import resampy as rs
from src.utils import load_data_from_csv
from src.calculate_features import calculate_magnitude, calculate_jerk, calculate_roll_pitch, calculate_label_likelihood, create_multiclass_labels
from src.filter_data import butter_lowpass_filter, gait_bandpass_filter, filter_data_updated

# Load data from CSV files
script_dir = os.path.dirname(os.path.realpath(__file__))
parent_dir = os.path.dirname(script_dir)
data_dir = os.path.join(parent_dir, "data")


def preprocess_data(df, target_rate):
    # Check if the DataFrame is empty
    if df.empty:
        print("DataFrame is empty. No preprocessing done.")
        return None

    # Convert time column and set index first
    df["time"] = pd.to_datetime(df["time"], unit="ms")
    df.set_index("time", inplace=True)

    numerical_cols = df.select_dtypes(include=["float64", "int64"]).columns

    # Separate numeric and metadata columns
    numeric_cols = [col for col in numerical_cols if col not in ["participant_id"]]
    metadata_cols = [col for col in df.columns if col not in numeric_cols]

    # Extract numeric data with datetime index preserved
    df_numerical = df[numeric_cols]

    # Resample numeric data
    df_numerical_resampled = resample_data(df_numerical, target_rate=target_rate)

    # Resample metadata with forward fill
    frequency = int(1000 / target_rate)  # in milliseconds
    df_metadata = df[metadata_cols].resample(f"{frequency}ms").ffill()
    df_metadata = df_metadata.reindex(df_numerical_resampled.index, method="ffill")

    # Event labels (heel strike / toe off) are True for a single original sample, so forward filling
    # at a lower rate would drop most of them: place each event on the nearest resampled sample instead
    new_times = df_numerical_resampled.index.values
    for col in [col for col in metadata_cols if "is_step" in col or "is_lifted" in col]:
        flags = df[col].astype(bool).values
        onsets = df.index.values[flags & ~np.concatenate(([False], flags[:-1]))]  # first sample of each event
        pos = np.clip(np.searchsorted(new_times, onsets), 1, len(new_times) - 1)
        pos -= (onsets - new_times[pos - 1]) < (new_times[pos] - onsets)  # nearest neighbour
        events = np.zeros(len(new_times), dtype=bool)
        events[pos] = True
        df_metadata[col] = events

    # Combine back
    df_resampled = pd.concat([df_numerical_resampled, df_metadata], axis=1)
    df = df_resampled

    # Reset time index to a column
    df.index.name = "time"
    df.reset_index(inplace=True)

    # Convert 'time' back to milliseconds
    df["time"] = (df["time"] - df["time"].min()).dt.total_seconds() * 1000

    # exclude 'time', 'participant_id' columns from scaling
    numerical_cols = numerical_cols.difference(["time", "participant_id"])

    # pipeline = Pipeline(
    #     [
    #         # ("robust", RobustScaler()),
    #         ("minmax", MinMaxScaler(feature_range=(-1, 1))),  # Optional, but good for NN activations
    #         # ("standard", StandardScaler()),
    #     ]
    # )
    # df[numerical_cols] = pipeline.fit_transform(df[numerical_cols])
    # filter_data_updated(df, numerical_cols, fs=target_rate)


    return df


def resample_data(df_numeric, target_rate):
    # Extract the original sample rate from the index, averaged over the whole recording:
    # timestamps are rounded to whole ms (16/17/17 ms at 60 Hz), so the mode (17 ms) would give 58.8 Hz
    original_rate = (len(df_numeric) - 1) / (df_numeric.index[-1] - df_numeric.index[0]).total_seconds()

    # Resample the data using resampy
    feature_data = (
        df_numeric.values
    )  # Convert DataFrame to numpy array with shape (n_samples, n_features)
    resampled = rs.resample(feature_data.T, sr_orig=original_rate, sr_new=target_rate)
    resampled = resampled.T  # Transpose back to (n_samples, n_features)

    # Create a new time index for the resampled data
    new_len = resampled.shape[0]
    frequency = int(1000 / target_rate)  # in milliseconds
    new_times = (
        pd.timedelta_range(start="0s", periods=new_len, freq=f"{frequency}ms")
        + df_numeric.index[0]
    )
    # Create a new DataFrame with the resampled data
    df_resampled = pd.DataFrame(resampled, index=new_times, columns=df_numeric.columns)
    return df_resampled


def save_preprocessed_data(df, participant_id, course_name):
    output_dir = os.path.join(data_dir, participant_id, course_name)
    if not os.path.exists(output_dir):
        os.mkdir(output_dir)
    output_file = os.path.join(output_dir, "preprocessed_xsens.csv")
    df.to_csv(output_file, index=False)
    print(f"Preprocessed data saved to: {output_file}")


def save_raw_new_features(df, participant_id, course_name):
    output_file = os.path.join(
        data_dir, participant_id, course_name, "raw_magnitude_xsens.csv"
    )

    df.reset_index("time", inplace=True)  # reset index to have 'time' as a column
    df["time"] = (
        df["time"] - df["time"].min()
    ).dt.total_seconds() * 1000  # convert to milliseconds
    df.to_csv(output_file, index=False)  # save to CSV without index
    print(f"Raw data with new features saved to: {output_file}")


def main(participant_id, course_name):
    df = load_data_from_csv(
        participant_id, course_name, "raw_xsens.csv"
    )  # load data from CSV

    if df is None:
        return

    preprocessed_df = preprocess_data(df, target_rate=12.5)  # preprocess the data
    if preprocessed_df is not None:
        # Create new features
        preprocessed_df = calculate_magnitude(
            preprocessed_df,
            ["RightForeArm", "RightLowerLeg", "LeftForeArm", "LeftLowerLeg"],
        )  # calculate magnitude
        calculate_jerk(
            preprocessed_df,
            ["RightForeArm", "RightLowerLeg", "LeftForeArm", "LeftLowerLeg"],
        )  # calculate jerk
        calculate_roll_pitch(
            preprocessed_df,
            ["RightForeArm", "RightLowerLeg", "LeftForeArm", "LeftLowerLeg"],
        )  # calculate roll and pitch
        create_multiclass_labels(preprocessed_df)  # create gait labels
        save_preprocessed_data(
            preprocessed_df, participant_id, course_name
        )  # save preprocessed data
        save_raw_new_features(
            calculate_magnitude(
                df, ["RightForeArm", "RightLowerLeg", "LeftForeArm", "LeftLowerLeg"]
            ),
            participant_id,
            course_name,
        )  # save raw data with new features


if __name__ == "__main__":
    participants = [f"id{str(i).zfill(2)}" for i in range(1, 26)]  # id01 to id25
    courses = ["courseA", "courseB", "courseC"]

    for participant_id in participants:
        # check if participant_id exists in data directory
        participant_dir = os.path.join(data_dir, participant_id)
        if not os.path.exists(participant_dir):
            print(f"Participant directory does not exist: {participant_dir}")
            continue
        for course_name in courses:
            main(participant_id, course_name)
