#!/bin/bash
# Extract last-layer attention (odd and even heads) and compute RTD for every odd x even head pair.
# Pass --recalculate to re-extract attention files that already exist.
set -e
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RECALC="$1"
mkdir -p "$ROOT/crossbarcodes"
cd "$ROOT/crossbarcodes"
python "$ROOT/scripts/grab_weights.py" --layers 11 --heads 1 3 5 7 9 11 --batch_size 64 --max_len 64 --model_name "$ROOT/en_cola/en-cola-finetuned" \
  --data_path "$ROOT/en_cola/texts/in_domain_train.tsv" --tag train $RECALC
python "$ROOT/scripts/grab_weights.py" --layers 11 --heads 1 3 5 7 9 11 --batch_size 64 --max_len 64 --model_name "$ROOT/en_cola/en-cola-finetuned" \
  --data_path "$ROOT/en_cola/texts/in_domain_dev.tsv" --tag dev $RECALC
python "$ROOT/scripts/grab_weights.py" --layers 11 --heads 0 2 4 6 8 10 --batch_size 64 --max_len 64 --model_name "$ROOT/en_cola/en-cola-finetuned" \
  --data_path "$ROOT/en_cola/texts/in_domain_train.tsv" --tag train $RECALC
python "$ROOT/scripts/grab_weights.py" --layers 11 --heads 0 2 4 6 8 10 --batch_size 64 --max_len 64 --model_name "$ROOT/en_cola/en-cola-finetuned" \
  --data_path "$ROOT/en_cola/texts/in_domain_dev.tsv" --tag dev $RECALC
python "$ROOT/scripts/rtd_approximation.py" --split train --layers_a 11 --heads_a 1 3 5 7 9 11 --layers_b 11 --heads_b 0 2 4 6 8 10
python "$ROOT/scripts/rtd_approximation.py" --split dev --layers_a 11 --heads_a 1 3 5 7 9 11 --layers_b 11 --heads_b 0 2 4 6 8 10
