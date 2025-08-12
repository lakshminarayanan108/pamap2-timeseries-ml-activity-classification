#!/bin/bash

python3 04_train_lstm.py \
        --cache_dir /home/lakshminarayanan_evolution/pamap2-timeseries-ml-activity-classification/data/processed/cache \
        --out_dir /home/lakshminarayanan_evolution/pamap2-timeseries-ml-activity-classification/models \
        --fs 50 \
        --win_len 400 \
        --stride 200 \
        --batch_size 128 \
        --hidden 128 \
        --layers 2 \
        --dropout 0.4 \
        --epochs 25 \
        --lr 3e-4 \
        --label_smoothing 0.05 
        #--min_majority_frac 0.7

