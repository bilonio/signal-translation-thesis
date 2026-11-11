import numpy as np
import pandas as pd
import os
from pathlib import Path
from scipy.signal import butter, filtfilt

from src.calculate_features import calculate_magnitude


# Define the data directory
sens_root = Path(os.getenv("SENS_ROOT", Path(__file__).resolve().parents[1]))
data_dir = sens_root / 'data' / 'bill'

TARGET_RATE = 12.5  # Hz, same rate as the Xsens data the models are trained on
GRID_STEP_MS = 1000 / TARGET_RATE  # 80 ms
MAX_GAP_MS = 1000  # warn if a sensor has a recording gap longer than this


def load_raw(file):
    df = pd.read_csv(file)
    df.rename(columns={"timestamp": "time"}, inplace=True)
    if df["time"].iloc[0] < 1e12:
        print(f"Warning: {file.name} has relative timestamps and cannot be aligned, skipping. "
              "Re-run create_data.py on its .bin export (relative_time=False).")
        return None
    return df


def antialias(df, cutoff=5.0, order=4):
    # Low-pass before downsampling (the forearm records at 25 Hz, the target is 12.5 Hz)
    fs = 1000 / df["time"].diff().median()
    if fs <= TARGET_RATE * 1.1:
        return df
    b, a = butter(order, cutoff / (0.5 * fs), btype='low')
    acc_cols = [col for col in df.columns if "Acceleration" in col]
    df = df.copy()
    df[acc_cols] = filtfilt(b, a, df[acc_cols].values, axis=0)
    return df


def report_gaps(df, name):
    gaps = df["time"].diff()
    n_gaps = int((gaps > MAX_GAP_MS).sum())
    if n_gaps:
        print(f"Warning: {name} has {n_gaps} gaps > {MAX_GAP_MS} ms (largest {gaps.max() / 1000:.1f} s), "
              "they are bridged by linear interpolation")


def sync_signals(df_forearm, df_leg):
    """
    Align both sensors on their absolute device timestamps and resample them onto
    one common 12.5 Hz grid covering only the time where both were recording.
    """
    df_forearm = antialias(df_forearm)

    common_start = max(df_forearm["time"].iloc[0], df_leg["time"].iloc[0])
    common_end = min(df_forearm["time"].iloc[-1], df_leg["time"].iloc[-1])
    grid = np.arange(common_start, common_end, GRID_STEP_MS)

    merged = {"time": grid - common_start}  # re-zero so the merged file starts at 0 ms
    for df in (df_forearm, df_leg):
        for col in df.columns:
            if "Acceleration" in col:
                merged[col] = np.interp(grid, df["time"].values, df[col].values)

    start_offset = (df_forearm["time"].iloc[0] - df_leg["time"].iloc[0]) / 1000
    return pd.DataFrame(merged), start_offset


def lag_profile(a, b, max_lag):
    # Normalised cross-correlation of b against a for lags in [-max_lag, max_lag] samples
    corr = []
    for k in range(-max_lag, max_lag + 1):
        x, y = (a[:len(a) - k], b[k:]) if k >= 0 else (a[-k:], b[:len(b) + k])
        x, y = x - x.mean(), y - y.mean()
        corr.append(np.dot(x, y) / np.sqrt(np.dot(x, x) * np.dot(y, y)))
    return np.array(corr)


def check_alignment(df, chunk_s=480, max_lag_s=3.0, min_leg_std=2.0):
    """
    Sanity check of the alignment: correlate forearm and leg magnitude in chunks of
    walking. Well-aligned data gives a strong peak (Xsens: r ~ 0.6-0.8) whose lag stays
    constant over the session; a lag that wanders means clock drift.
    Gait is periodic, so peaks repeat every stride and this cannot pin the offset down
    to below one stride - which is why it is only a check, not used to shift the data.
    """
    chunk = int(chunk_s * TARGET_RATE)
    max_lag = int(max_lag_s * TARGET_RATE)
    arm = df["sensorFreeAcceleration_RightForeArm_magnitude"].values
    leg = df["sensorFreeAcceleration_RightLowerLeg_magnitude"].values
    leg_z = df["sensorFreeAcceleration_RightLowerLeg_z"].values

    results = []
    for start in range(0, len(df) - chunk, chunk):
        if leg_z[start:start + chunk].std() < min_leg_std:  # skip chunks without walking
            continue
        corr = lag_profile(arm[start:start + chunk], leg[start:start + chunk], max_lag)
        results.append({"minute": start / TARGET_RATE / 60,
                        "best_lag": int(np.argmax(corr)) - max_lag,
                        "r_best": corr.max()})
    return pd.DataFrame(results)


def main():
    raw_dir = data_dir / "raw_sens"
    report = []

    # For every datetime, align RightForeArm and RightLowerLeg and combine them into one CSV file
    for forearm_file in sorted(raw_dir.glob("*_RightForeArm.csv")):
        datetime_str = forearm_file.name.split("_")[0]
        leg_file = raw_dir / f"{datetime_str}_RightLowerLeg.csv"
        if not leg_file.exists():
            print(f"Warning: Corresponding leg file not found for {forearm_file.name}")
            continue

        df_forearm = load_raw(forearm_file)
        df_leg = load_raw(leg_file)
        if df_forearm is None or df_leg is None:
            continue
        report_gaps(df_forearm, forearm_file.name)
        report_gaps(df_leg, leg_file.name)

        merged_df, start_offset = sync_signals(df_forearm, df_leg)
        print(f"{datetime_str}: forearm started {start_offset:+.1f} s after the leg sensor, "
              f"{len(merged_df) / TARGET_RATE / 60:.0f} min of overlap")

        output_dir = data_dir / datetime_str
        output_dir.mkdir(parents=True, exist_ok=True)
        merged_df.to_csv(output_dir / "merged.csv", index=False)

        # Calculate magnitude for accelerometer data and add as new column
        merged_df = calculate_magnitude(merged_df, ["RightForeArm", "RightLowerLeg"])
        merged_df.to_csv(output_dir / "merged_with_magnitude.csv", index=False)
        print(f"Combined data saved to: {output_dir}")

        # Alignment check
        alignment = check_alignment(merged_df)
        if alignment.empty:
            print("  No walking chunks found for the alignment check")
            continue
        print(f"  alignment check over {len(alignment)} walking chunks: "
              f"median r={alignment['r_best'].median():.2f}, lags={alignment['best_lag'].tolist()}")
        report.append({"session": datetime_str,
                       "start_offset_s": start_offset,
                       "walking_chunks": len(alignment),
                       "median_r": alignment["r_best"].median(),
                       "min_r": alignment["r_best"].min(),
                       "lags": " ".join(map(str, alignment["best_lag"]))})

    report = pd.DataFrame(report)
    report.to_csv(data_dir / "alignment_report.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
