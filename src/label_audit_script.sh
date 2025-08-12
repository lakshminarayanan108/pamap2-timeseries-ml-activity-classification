#!/bin/bash

python3 03b_label_audit.py \
	--processed_dir /home/lakshminarayanan_evolution/pamap2-timeseries-ml-activity-classification/data/interim \
  	--cache_dir /home/lakshminarayanan_evolution/pamap2-timeseries-ml-activity-classification/data/processed/cache \
  	--exclude_labels 0 \
  	--min_subjects 6

