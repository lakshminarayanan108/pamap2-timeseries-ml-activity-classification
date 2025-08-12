#!/bin/bash

python3 03_make_windows.py \
	--in_dir /home/lakshminarayanan_evolution/pamap2-timeseries-ml-activity-classification/data/interim \
	--out_dir /home/lakshminarayanan_evolution/pamap2-timeseries-ml-activity-classification/data/processed/cache \
	--train_subjects 101,104,105,106,108 \
	--val_subjects 103,107 \
	--test_subjects 102 \
	--win_sec 8 \
	--fs 50 \
	--stride_frac 0.5 \
	--keep_labels 1,2,3,4,5,6,7,12,13,16,17,24 \
	--exclude_labels 0 \
	--reindex_labels


