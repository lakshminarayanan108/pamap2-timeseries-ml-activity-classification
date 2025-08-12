"""
code description:

    assess shape, missing data and visualize sample plots

"""

import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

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

def plot_sample(df, out_dir, file_name, n_samples=1000):

    
    # Skip timestamp and activity_id columns for plotting
    sensor_cols = [col for col in df.columns if col not in ["timestamp", "activity_id"]]
    plt.figure(figsize=(12, 6))
    for col in sensor_cols[:5]:  # plot only first 5 sensor channels for clarity
        y = df[col].iloc[:n_samples].to_numpy(dtype=float)
        x = np.arange(y.shape[0])
        plt.plot(x, y, label=col)
    plt.title(f"Sample Signals - {file_name}")
    plt.xlabel("Samples")
    plt.ylabel("Sensor Value")
    plt.legend()
    plt.tight_layout()
    save_path = out_dir + "/" + f"sample_signals_{file_name}.png"
    plt.savefig(save_path, dpi=300)
    plt.close()
    print(f"Saved plot: {save_path}")


def gap_stats(series: pd.Series):

    is_na = series.isna().astype(int)
    if is_na.sum() == 0:
        return 0, 0, 0, 0  # no missing
    # Identify contiguous groups of NaNs
    gaps = []
    count = 0
    for val in is_na:
        if val == 1:
            count += 1
        else:
            if count > 0:
                gaps.append(count)
                count = 0
    if count > 0:
        gaps.append(count)
    return len(gaps), np.min(gaps), np.median(gaps), np.max(gaps)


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

results_dir = '/home/lakshminarayanan_evolution/pamap2-timeseries-ml-activity-classification/results/figures/'

dat_files = sorted(Path(data_dir).glob("*.dat"))

if not dat_files:

    print(f"No .dat files found in {data_dir}")
    exit
    

print(f"Found {len(dat_files)} .dat files")

columns_to_drop = ["heart_rate","imu1_ori_w", "imu1_ori_x", "imu1_ori_y", "imu1_ori_z","imu2_ori_w", "imu2_ori_x", "imu2_ori_y", "imu2_ori_z","imu3_ori_w", "imu3_ori_x", "imu3_ori_y", "imu3_ori_z"]

gap_results = []

for file in dat_files:

    gap_results = []

    print(f"Loading {file.name}...")

    curr_df = load_dat_file(file, column_names_list=fixed_column_names)

    # print(curr_df.columns)

    curr_df.drop(columns_to_drop, axis=1, inplace=True)

    # print(curr_df.columns)

    # Basic info
    print(f"Shape: {curr_df.shape}")
    print("Head:")
    print(curr_df.head())
    print("Missing values per column:")
    #print(curr_df.isna().sum())
    print("-" * 40)

    # Plot sample
    #plot_sample(df=curr_df, out_dir=results_dir, file_name=file.stem)

    # gap analysis
    for col in curr_df.columns:
        if col == "timestamp":
            continue
        num_gaps, min_gap, med_gap, max_gap = gap_stats(curr_df[col])
        gap_results.append({
                "file": file.stem,
                "column": col,
                "num_gaps": num_gaps,
                "min_gap": min_gap,
                "median_gap": med_gap,
                "max_gap": max_gap,
                "total_missing": curr_df[col].isna().sum()
            })

    gap_res_df = pd.DataFrame(gap_results)

    print(gap_res_df)


    # For demo, only process first file
    #break

#gap_res_df = pd.DataFrame(gap_results)

#print(gap_res_df)


