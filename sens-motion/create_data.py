import struct
import os
import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation 

def read_bin_file(filename, csv_out=None, segment = None, label = None, relative_time = True, rotation_matrix = True):
        s = struct.Struct('>qhhh')
        sz = os.path.getsize(filename)
        data = np.zeros([int(sz/12), 4])

        i = 0
        f = open(filename, 'rb')
        while True:
            d = f.read(12)
            if len(d) == 0:
                break

            data[i, :] = s.unpack(b'\0\0' + d)
            ts, x, y, z = s.unpack(b'\0\0' + d)
            data[i, 0] = ts
            data[i, 1:] = np.array([x, y, z]) * 0.0078125  # Scale the values

            i += 1
        

        if rotation_matrix is not None:
            R = rotation_matrix

            # Apply rotation
            data[:, 1:] = data[:, 1:] @ R.T

        # Convert from g to m/s^2
        data[:, 1:] = data[:, 1:] * 9.81

        df = pd.DataFrame(data, columns=["time", f"sensorFreeAcceleration_{segment}_x", f"sensorFreeAcceleration_{segment}_y", f"sensorFreeAcceleration_{segment}_z"])

        if label is not None:
             df['label'] = label

        if relative_time:
             df['time'] = df['time'] - df['time'].iloc[0] # Convert to relative time

        if csv_out is not None: 
            df.to_csv(csv_out, index=False)
            print(f"✅ Saved {csv_out} with {len(df)} rows")
        return data

from pathlib import Path
R1 = np.array([
         [0, 1, 0],
         [1, 0, 0],
         [0, 0, -1]
])
r = Rotation.from_euler('x', 0, degrees=True)
R2= r.as_matrix()

sensor_config = {
    "F-386.2DE": ("RightForeArm", R1),
    "E-01F.C5E": ("RightLowerLeg",R1), 
}

root = Path(os.getenv('PROJECT_ROOT'))
export_dir = root / "sens-motion" / "exports"
output_base_dir = root / "sens-motion" / "data" / "bill" / "raw_sens"
output_base_dir.mkdir(parents=True, exist_ok=True)


for filepath in export_dir.rglob("*.bin"):
    # Check if file contains any of the ID's
    for sensor_id, (segment, R) in sensor_config.items():
        if sensor_id in filepath.name:
            
            # file.split("_")[3] -> filepath.stem.split("_")[3]
            try:
                datetime_str = filepath.stem.split("_")[3]
                csv_out = output_base_dir / f"{datetime_str}_{segment}.csv"
                
                # Keep the absolute device timestamps (epoch ms): the two sensors start at
                # different moments, so they are aligned on these in preprocess.py
                read_bin_file(str(filepath), csv_out=str(csv_out),
                              segment=segment, rotation_matrix=R, relative_time=False)
                print("file saved")
            except IndexError:
                print("error")