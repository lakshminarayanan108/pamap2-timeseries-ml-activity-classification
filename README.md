
# PAMAP2 Time Series Activity Classification with LSTM

This repository contains an end-to-end pipeline for classifying physical activities from the [PAMAP2 Physical Activity Monitoring dataset](https://archive.ics.uci.edu/ml/datasets/pamap2+physical+activity+monitoring) using an LSTM neural network.

---

## Dataset

- Dataset **not uploaded** to this repository.
- Please download from the official source: [PAMAP2 Dataset Link](https://archive.ics.uci.edu/ml/datasets/pamap2+physical+activity+monitoring).

---

## Preprocessing Steps

1. **Initial Filtering**
   - Removed activity code `0` (no activity).
   - Removed activities with fewer than 6 individuals.
   - Dropped **heart rate** feature due to heavy missingness.
   - Dropped orientation (`ori`) variables based on dataset author instructions (not informative).

2. **Downsampling**
   - Original sampling rate: **100 Hz**.
   - Downsampled to **50 Hz**.

3. **Segmentation**
   - Sliding window segmentation:
     - Window length: **400 samples** (8 seconds).
     - Stride: **200 samples** (4 seconds overlap).

4. **Scaling**
   - Applied **min-max scaling** per feature.

5. **Label Assignment**
   - Window label = majority activity in that window.
   - Minimum majority fraction: **default**, no filter applied yet.

---

## Model
We use a **bi-directional LSTM (Long Short-Term Memory) network** for sequence classification of human activities from wearable sensor data.

- **Framework:** PyTorch  
- **Architecture:**  
  - 2 stacked bi-directional LSTM layers  
  - Hidden size: 128 units per direction  
  - Dropout: 0.4 between LSTM layers  
  - Fully-connected output layer with softmax activation for multi-class classification  
- **Input shape:** `(batch_size, sequence_length, num_features)` where:  
  - `sequence_length = 400` samples (8 seconds at 50 Hz)  
  - `num_features = 18` (accelerometer, gyroscope readings from multiple IMUs)  
- **Loss:** Cross-entropy with label smoothing (`0.05`)  
- **Optimizer:** Adam (`lr = 3e-4`)  
- **Training:** 25 epochs, batch size 128  

---

## Results

**Test Accuracy:** 0.589

| Metric       | Macro Avg | Micro Avg | Weighted Avg |
|--------------|-----------|-----------|--------------|
| Precision    | 0.615     | 0.589     | 0.586        |
| Recall       | 0.622     | 0.589     | 0.589        |
| F1-score     | 0.573     | 0.589     | 0.545        |

### Confusion Matrix (Counts)

![Confusion Matrix](reports/figures/cm_counts.png)

---

## Observations

- **Strong performance**: walking, cycling, Nordic walking, ironing.
- **Poor performance**: running, sitting, ascending stairs, descending stairs.

---

## Repository Structure

```
pamap2-timeseries-ml-activity-classification/
│
├── data/                   # Data directory (empty, user downloads dataset)
├── env/                    # Virtual environment (not uploaded)
├── models/                 # Saved model checkpoints
├── reports/
│   └── figures/            # Evaluation figures
│       ├── cm_counts.png
│       ├── cm_counts.npy
│       ├── cm_normalized.png
│
├── requirements.txt        # Python dependencies
├── src/                    # Source code
│   ├── 01_data_exploration.py
│   ├── 02_preprocessing.py
│   ├── 03_make_windows.py
│   ├── 03b_label_audit.py
│   ├── 04_train_lstm.py
│   ├── 05_eval_and_plot_cm.py
│   ├── eval_script.sh
│   ├── label_audit_script.sh
│   ├── script_make_windows.sh
│   ├── script_train_lstm.sh
├── README.md
    
```

---

## Future Improvements

- Apply **minimum majority fraction filter** (e.g., `--min_majority_frac 0.7`).
- Address class imbalance via oversampling or weighted loss.
- Experiment with additional architectures (GRU, Transformer).
- Hyperparameter optimization for improved accuracy.

---

## Acknowledgements
We thank the authors of the PAMAP2 Physical Activity Monitoring dataset for making this resource publicly available:  
Reiss, A., & Stricker, D. (2012). Introducing a new benchmarked dataset for activity monitoring. In *2012 16th International Symposium on Wearable Computers* (pp. 108–109). IEEE.

