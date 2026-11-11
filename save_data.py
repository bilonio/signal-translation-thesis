import os
import pandas as pd
from inv_calibrate import inv_calibrate

source_dir = "/Volumes/Elements/multi_modal_gait_database/data_set"  # Path for source directory (external drive)
participants = [f"id{str(i).zfill(2)}" for i in range(1, 26)]  # id01 to id25
courses = ["courseA", "courseB", "courseC"]

csv_files_xsens = {}
csv_files_labels = {}

for pid in participants:
    csv_files_xsens[pid] = {}
    csv_files_labels[pid] = {}
    for course in courses:
        csv_files_xsens[pid][course] = os.path.join(
            source_dir, course, pid, "xsens.csv"
        )
        csv_files_labels[pid][course] = os.path.join(
            source_dir, course, pid, "labels.csv"
        )


# Read csv files and save data
def save_csv_data(participant_id, course_name):
    csv_file_xsens = csv_files_xsens[participant_id][course_name]
    csv_file_labels = csv_files_labels[participant_id][course_name]
    if not os.path.exists(csv_file_xsens):
        print(f"CSV file does not exist: {csv_file_xsens}")
        return
    if not os.path.exists(csv_file_labels):
        print(f"CSV file does not exist: {csv_file_labels}")
        return

    sensor_locations = ["RightForeArm", "LeftForeArm", "RightLowerLeg", "LeftLowerLeg"]
    accel_pos = ["x", "y", "z"]
    orientation_pos = ["qi", "qj", "qk", "q1"]

    # Read the xsens CSV file
    df_xsens = pd.read_csv(
        csv_file_xsens,
        header=0,
        usecols=[
            "time",
            "participant_id",
            "task",
            *[
                f"sensorFreeAcceleration_{loc}_{pos}"
                for loc in sensor_locations
                for pos in accel_pos
            ],
            *[
                f"sensorOrientation_{loc}_{pos}"
                for loc in sensor_locations
                for pos in orientation_pos
            ],
        ],
    )

    # Read the labels CSV file
    df_labels = pd.read_csv(
        csv_file_labels,
        header=0,
        usecols=[
            "walk_mode",
            "insoles_LeftFoot_is_step",
            "insoles_RightFoot_is_step",
            "insoles_LeftFoot_is_lifted",
            "insoles_RightFoot_is_lifted",
        ],
    )

    # Concatenate the two DataFrames
    df = pd.concat([df_xsens, df_labels], axis=1)

    # Save data to a new directory
    save_dir = os.path.join("data", participant_id, course_name)
    os.makedirs(save_dir, exist_ok=True)

    # Save the DataFrame to a new CSV file
    output_file = os.path.join(save_dir, "calibrated_xsens.csv")
    df.to_csv(output_file, index=False)
    print(f"Data saved to {output_file}")


# Iterate through participants and courses to save data
for pid in participants:
    for course in courses:
        save_csv_data(pid, course)
        # Check if the calibrated_xsens.csv file exists
        if not os.path.exists(os.path.join("data", pid, course, "calibrated_xsens.csv")):
            print(f"File not found for participant {pid}, course {course}. Skipping calibration.")
            continue
        df_calibrated = pd.read_csv(os.path.join("data", pid, course, "calibrated_xsens.csv"))
        df_raw = inv_calibrate(df_calibrated, type="quat")
        output_file_raw = os.path.join("data", pid, course, "raw_xsens.csv")
        df_raw.to_csv(output_file_raw, index=False)
        print(f"Raw data saved to {output_file_raw}")