import pandas as pd
from scipy.spatial.transform import Rotation
import numpy as np 
def inv_calibrate(x: pd.DataFrame, type: str) -> pd.DataFrame:
    """
    Inverse calibration function for a given DataFrame.

    Parameters:
    x (pd.DataFrame): Input DataFrame to be calibrated.
    type (str): Type of calibration to apply.

    Returns:
    pd.DataFrame: Calibrated DataFrame.
    """
    acc_features = x.columns[x.columns.str.contains('Acc')]
    # Group acceleration features by sensor location (e.g., RightForeArm, LeftForeArm, etc.)

    acc_features_grouped = {loc: acc_features[acc_features.str.contains(loc)] for loc in ['RightForeArm', 'LeftForeArm', 'RightLowerLeg', 'LeftLowerLeg']}


    g_world = np.array([0, 0, 9.81])  # Assuming gravity vector in m/s^2

    # Loop through each sensor location and apply inverse calibration
    for loc, acc_cols in acc_features_grouped.items():
        a_free_loc = x[acc_cols].values

        if type == 'quat':
            # Each sensor is rotated with its own orientation; scipy expects (x, y, z, w) = (qi, qj, qk, q1)
            q = x[[f"sensorOrientation_{loc}_{k}" for k in ("qi", "qj", "qk", "q1")]].values
            rotation = Rotation.from_quat(q)

        a_raw = rotation.inv().apply(a_free_loc + g_world)
        x.loc[:, acc_cols] = a_raw
    
    #a_raw = rotation.inv().apply(a_free + g_world)
    #x[acc_features] = a_raw
    return x  # Return the input DataFrame as a placeholder