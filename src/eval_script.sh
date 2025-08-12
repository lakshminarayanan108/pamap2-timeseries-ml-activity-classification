#!/bin/bash

python3 05_eval_and_plot_cm.py \
	--ckpt /home/lakshminarayanan_evolution/pamap2-timeseries-ml-activity-classification/models/lstm_best.pt \
  	--test_npz /home/lakshminarayanan_evolution/pamap2-timeseries-ml-activity-classification/data/processed/cache/test_windows_fs50_w400_s200.npz \
  	--out_dir /home/lakshminarayanan_evolution/pamap2-timeseries-ml-activity-classification/reports/figures \
  	--hidden 128 \
	--layers 2 \
	--dropout 0.4

