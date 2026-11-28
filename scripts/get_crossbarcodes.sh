#!/bin/bash
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$ROOT/crossbarcodes"
cd "$ROOT/crossbarcodes"
python "$ROOT/scripts/grab_weights.py" --layers 11 --heads 0 2 4 6 8 10 --batch_size 64 --max_len 64 --model_name "$ROOT/en_cola/en-cola-finetuned" \
  --data_path "$ROOT/en_cola/texts/in_domain_train.tsv" --tag train
python "$ROOT/scripts/grab_weights.py" --layers 11 --heads 0 2 4 6 8 10 --batch_size 64 --max_len 64 --model_name "$ROOT/en_cola/en-cola-finetuned" \
  --data_path "$ROOT/en_cola/texts/in_domain_dev.tsv" --tag dev
python "$ROOT/scripts/grab_weights.py" --layers 1 3 5 7 9 --heads 11 --batch_size 64 --max_len 64 --model_name "$ROOT/en_cola/en-cola-finetuned" \
  --data_path "$ROOT/en_cola/texts/in_domain_train.tsv" --tag train
python "$ROOT/scripts/grab_weights.py" --layers 1 3 5 7 9 --heads 11 --batch_size 64 --max_len 64 --model_name "$ROOT/en_cola/en-cola-finetuned" \
  --data_path "$ROOT/en_cola/texts/in_domain_dev.tsv" --tag dev
python "$ROOT/scripts/rtd_approximation.py" --split train
python "$ROOT/scripts/rtd_approximation.py" --split dev
