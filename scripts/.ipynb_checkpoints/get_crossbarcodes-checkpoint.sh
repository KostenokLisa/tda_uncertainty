#!/bin/bash
set -e
cd crossbarcodes
python grab_weights.py     --layers 11     --heads 0 2 4 6 8 10     --batch_size 64     --max_len 64     --model_name "/workspace/tda_uncertainty_repro/en_cola/en-cola-finetuned"     --data_path "/workspace/tda_uncertainty_repro/en_cola/texts/in_domain_train.tsv" --tag train
python grab_weights.py     --layers 11     --heads 0 2 4 6 8 10     --batch_size 64     --max_len 64     --model_name "/workspace/tda_uncertainty_repro/en_cola/en-cola-finetuned"     --data_path "/workspace/tda_uncertainty_repro/en_cola/texts/in_domain_dev.tsv" --tag dev
python grab_weights.py     --layers 1 3 5 7 9   
  --heads 11     --batch_size 64     --max_len 64     --model_name "/workspace/tda_uncertainty_repro/en_cola/en-cola-finetuned"     --data_path "/workspace/tda_uncertainty_repro/en_cola/texts/in_domain_dev.tsv" --tag dev
python grab_weights.py     --layers 1 3 5 7 9   
  --heads 11     --batch_size 64     --max_len 64     --model_name "/workspace/tda_uncertainty_repro/en_cola/en-cola-finetuned"     --data_path "/workspace/tda_uncertainty_repro/en_cola/texts/in_domain_dev.tsv" --tag train