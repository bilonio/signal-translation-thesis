from scipy.signal import firwin, fftconvolve, butter, filtfilt
import pandas as pd

# Low-pass filter function using FIR filter
def lowpass_filter(data, cutoff=20, fs=500, order=100):
    nyquist = 0.5 * fs
    normal_cutoff = cutoff / nyquist
    sinc_kernel = firwin(order + 1, normal_cutoff)
    filtered_signal = fftconvolve(data, sinc_kernel, mode="same")
    return filtered_signal


# Filter the data using a low-pass filter
def filter_data(df, numerical_columns=None):
    filtered_data = {}
    for column in numerical_columns:
        filtered_data[column] = lowpass_filter(df[column].values)
    filtered_data = pd.DataFrame(filtered_data, index=df.index)
    return filtered_data

def butter_lowpass_filter(data, cutoff, fs, order=3):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return filtfilt(b, a, data)

def gait_bandpass_filter(data, fs, lowcut=0.8, highcut=25.0, order=2):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    # Create the filter coefficients
    b, a = butter(order, [low, high], btype='band')
    # Use filtfilt to apply the filter forward and backward to avoid phase distortion
    return filtfilt(b, a, data)

def filter_data_updated(df, numerical_columns, fs=100):
    filtered_df = df.copy()
    for column in numerical_columns:
        # Check if column exists to avoid errors
        if column in df.columns:
            filtered_df[column] = butter_lowpass_filter(df[column].values, cutoff=20.0, fs=fs, order=3)
    return filtered_df