"""
code description:

    preprocess raw data: fill short gaps, downsample frequency of the data, save intermediate data

"""

import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from itertools import chain

def load_dat_file(file_path, column_names_list):
    
    df = pd.read_csv(file_path, 
                     sep=r"\s+", 
                     header=None, 
                     names=column_names_list,
                     engine="python",
                     na_values=["NaN", "nan"]
                     )
    df = df.apply(pd.to_numeric, errors="coerce")
    return df


def interpolate_small_gaps(df: pd.DataFrame, max_gap: int) -> pd.DataFrame:

    """
    Linearly interpolate per *sensor* column but only up to `max_gap` samples.
    Larger NaN runs remain NaN (windows with NaN values will be filtered during sliding window analysis).
    """

    # exclude labels

    sensor_cols = [c for c in df.select_dtypes(include=np.number).columns if c not in ("activity_id",)]

    df[sensor_cols] = df[sensor_cols].interpolate(method="linear", limit=max_gap, limit_direction="both")
    return df


def resample_stream(df: pd.DataFrame, target_hz: int) -> pd.DataFrame:
    """
    Resample to uniform sampling using 'timestamp' (seconds).
    - Sensors: mean in each bin
    - activity_id: forward-fill to bin edges (approximate mode)
    """
    step_ms = int(round(1000 / target_hz))  # e.g., 20 ms -> 50 Hz
    ts_index = pd.to_timedelta(df["timestamp"], unit="s")
    df = df.set_index(ts_index).drop(columns=["timestamp"])

    # Separate activity_id from sensors
    id_series = df["activity_id"].copy()
    sensors = df.drop(columns=["activity_id"])

    # Sensors averaged within bin
    sensors_res = sensors.resample(f"{step_ms}ms").mean()

    # Activity id: forward-fill then pad to resample grid
    id_res = id_series.ffill().bfill().resample(f"{step_ms}ms").ffill()

    # Reassemble; put timestamp back as float seconds
    out = sensors_res.copy()
    out.insert(0, "activity_id", id_res)
    out.insert(0, "timestamp", out.index.total_seconds().astype(np.float64))
    return out.reset_index(drop=True)


# ----------------------- main ---------------------------

# 54 columns ( from readme.pdf )
fixed_column_names = [
    "timestamp", "activity_id", "heart_rate",
    # IMU 1 (hand)
    "imu1_temp",
    "imu1_acc_x16", "imu1_acc_y16", "imu1_acc_z16",
    "imu1_acc_x6", "imu1_acc_y6", "imu1_acc_z6",
    "imu1_gyro_x", "imu1_gyro_y", "imu1_gyro_z",
    "imu1_mag_x", "imu1_mag_y", "imu1_mag_z",
    "imu1_ori_w", "imu1_ori_x", "imu1_ori_y", "imu1_ori_z",
    # IMU 2 (chest)
    "imu2_temp",
    "imu2_acc_x16", "imu2_acc_y16", "imu2_acc_z16",
    "imu2_acc_x6", "imu2_acc_y6", "imu2_acc_z6",
    "imu2_gyro_x", "imu2_gyro_y", "imu2_gyro_z",
    "imu2_mag_x", "imu2_mag_y", "imu2_mag_z",
    "imu2_ori_w", "imu2_ori_x", "imu2_ori_y", "imu2_ori_z",
    # IMU 3 (ankle)
    "imu3_temp",
    "imu3_acc_x16", "imu3_acc_y16", "imu3_acc_z16",
    "imu3_acc_x6", "imu3_acc_y6", "imu3_acc_z6",
    "imu3_gyro_x", "imu3_gyro_y", "imu3_gyro_z",
    "imu3_mag_x", "imu3_mag_y", "imu3_mag_z",
    "imu3_ori_w", "imu3_ori_x", "imu3_ori_y", "imu3_ori_z"
]

data_dir = '/home/lakshminarayanan_evolution/pamap2-timeseries-ml-activity-classification/data/raw/'

#results_dir = '/home/lakshminarayanan_evolution/pamap2-timeseries-ml-activity-classification/results/figures/'

dat_files = sorted(Path(data_dir).glob("*.dat"))

if not dat_files:

    print(f"No .dat files found in {data_dir}")
    exit
    

print(f"Found {len(dat_files)} .dat files")

columns_to_drop = ["heart_rate",
                   "imu1_ori_w", "imu1_ori_x", "imu1_ori_y", "imu1_ori_z",
                   "imu2_ori_w", "imu2_ori_x", "imu2_ori_y", "imu2_ori_z",
                   "imu3_ori_w", "imu3_ori_x", "imu3_ori_y", "imu3_ori_z"]

gap_results = []

for file in dat_files:

    gap_results = []

    print(f"Loading {file.name}...")

    curr_df = load_dat_file(file, column_names_list=fixed_column_names)

    curr_df.drop(columns_to_drop, axis=1, inplace=True)

    # assess missing values before interpolation and down sampling frequency
    # -----------------------------------------------------------------------

    na_data_before_processing = curr_df.isna().sum()

    # interpolate short gaps
    # -----------------------

    interpolated_df = interpolate_small_gaps(df=curr_df, max_gap=5)

    # downsampling to 50Hz
    # ---------------------

    resampled_df = resample_stream(df=interpolated_df, target_hz=50)

    # save preprocessed data in interim folder
    # ------------------------------------------

    destination_dir = '/home/lakshminarayanan_evolution/pamap2-timeseries-ml-activity-classification/data/interim/'

    out_file_path = destination_dir + f"{file.stem}_proc_50hz.csv.gz"

    resampled_df.to_csv(out_file_path, index=False)

    # assess missing values after processing
    # ---------------------------------------

    na_data_after_processing = resampled_df.isna().sum()

    #print(f"\n before preprocessing \n")

    #print(na_data_before_processing)

    print(f"\n --------------------- \n")

    print(f"\n after preprocessing \n")

    print(na_data_after_processing)    


    # For demo, only process first file
    #break




