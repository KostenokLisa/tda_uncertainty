# Uncertainty Estimation of Transformers' Predictions via Topological Analysis of the Attention Matrices
This repository contains an implementation of a novel uncertainty estimation approach for Transformer-based models. The method leverages **topological features derived from attention matrices** such as graph statistics, barcodes, and cross-barcodes to predict confidence scores for fine-tuned text classification models.

The goal of this work is to provide **reliable uncertainty estimates** for Transformer predictions *without modifying the underlying model architecture.*


## Pipeline

### 1. Feature Extraction

For each training sample:

- Compute BERT attention matrices across all layers and heads  
- Build graph representations of the attention patterns  
- Compute the following topological features:  
  - Graph statistics  
  - Barcodes  
  - Cross-barcodes (capturing interactions between layers and heads)  
- Aggregate these into a single feature vector per sample  

**Example workflow for BERT-base model trained on English CoLA bench:**  
`notebooks/end-to-end-feature_extraction.ipynb`

### 2. Score Predictor Training

A lightweight MLP is trained on the extracted feature vectors to predict confidence scores for model outputs.

Evaluation uses the **Area Under the Accuracy–Rejection Curve (AURC)**:  
A strong uncertainty estimator should allow the model to reject uncertain predictions while maintaining high accuracy on the retained instances.

**Example workflow for BERT-base model trained on English CoLA bench:**  
`notebooks/score_predictor_en_cola_no_fn.ipynb`


## Experiments

- **HPO** (`experiments/hpo.py`): Optuna hyperparameter search for the score predictor, using K-fold cross-validation on the train set. Saves the best model weights and selected feature indices to `checkpoints/` (`best_feature_indices.json` is used by the e2e scripts).  
  `python experiments/hpo.py --n_trials 20`
- **Heads probe** (`experiments/heads_probe.py`): probes which attention heads/features are most informative for uncertainty estimation by training the score predictor on features from individual heads. Logs trials to `heads_probe.log` (example output: `experiments/heads_probe.log`) and saves the best model and feature indices as `*_v1` files in `checkpoints/`.  
  `python experiments/heads_probe.py --n_trials 10`

## Experimental Results

Metric: area under the accuracy–rejection curve minus the accuracy without rejection (higher is better), on the En-CoLA dev set.

### Single Attention

| Method | Model | Score |
|---|---|---|
| Single Attention | Score predictor | 0.086 ± 0.004 |

Reproduce: `scripts/e2e_single_attn.py`

### Paired Attention

| Method | Model | Score |
|---|---|---|
| Paired Attention | Score predictor + 1 RTD feature | in progress |

Single-seed sweep over 30 head pairs (layer 11 heads 0, 2, …, 10 × head 11 at layers 1, 3, …, 9), one cross-barcode (RTD) feature added to the single-attention features: no pair beats the baseline (0.0863); deltas range from −0.0006 to −0.0067, within seed noise.

Reproduce: generate cross features (see below), then `python scripts/e2e_paired_attn.py`.

#### Generating cross (paired-attention) features

Cross features are approximate RTD (cross-barcode) scores between pairs of attention heads of the fine-tuned BERT.

Prerequisites in `en_cola/`:
- `en-cola-finetuned/` – the fine-tuned model **with its tokenizer files** (the tokenizer saved with the model is used, so attention matches what the classifier saw)
- `texts/in_domain_train.tsv`, `texts/in_domain_dev.tsv`

Run from any directory:

```bash
bash scripts/get_crossbarcodes.sh --recalculate   # omit --recalculate to reuse existing attention files
```

This does, for both `train` and `dev`:
1. `scripts/grab_weights.py` – extracts attention of layer 11, odd heads (1, 3, …, 11) and even heads (0, 2, …, 10), max length 64, into `crossbarcodes/{split}_attn_layers_11_heads_*.npy`.
2. `scripts/rtd_approximation.py` – for every odd × even head pair (36 pairs) crops each attention matrix to the sentence's real tokens, converts it to distances `1 − max(A, Aᵀ)` and computes the approximate RTD. Output: `crossbarcodes/cross_barcodes_stats_{split}.npz` (`stats` of shape `(N, nA, nB)` plus head names `names_a`, `names_b`).

Other head pairs: extract the needed heads with `grab_weights.py --layers … --heads … --tag {split}`, then run e.g.

```bash
python scripts/rtd_approximation.py --split train \
  --layers_a 11 --heads_a 0 2 4 6 8 10 --layers_b 1 3 5 7 9 --heads_b 11 \
  --out_name cross_barcodes_stats_train_grid2.npz
```

Using the cross features:
- `python scripts/feature_scale.py` – scale and train→dev shift of base and cross features (sanity check before training)
- `python scripts/e2e_paired_attn.py` – adds one cross feature at a time to the single-attention features (single seed sweep)
- `python scripts/select_cross_features.py` – adds all cross features, greedy forward selection by K-fold CV on train, multi-seed dev evaluation with a shuffled-feature control

`scripts/cross_utils.py` (shared reader for the `.npz` files) must sit next to these scripts.
