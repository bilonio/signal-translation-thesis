import numpy as np

# Define the step and size of the sliding window
def sliding_window(data, step=250, size=250):
    windows = []
    for i in range(0, len(data), step):
        window = data[
            i : i + size
        ]  # Create a window of size 'size' starting from index 'i'
        if len(window) == size:  # Ensure the window is of the correct size
            windows.append(window)
    return np.array(windows)  # Convert the list of windows to a NumPy array


# Create windows for each participant and course
def create_windows(df, step=250, size=250):
    if df is None:
        return None
    # Filter the DataFrame to include only accelerometer data or insole data
    df_acc = df[[col for col in df.columns if "acc" in col.lower() or "insole" in col.lower() or "label" in col.lower()]]
    df = df.values.tolist()  # Convert DataFrame to list of lists
    return sliding_window(
        df_acc, step=step, size=size
    )  # Create sliding windows from the data

