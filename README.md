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

| Method | Model | Score |
|---|---|---|
| Single Attention | Score predictor | 0.0086 ± 0.0004 |

Reproduce: `scripts/e2e_single_attn.py`

### Paired Attention

| Method | Model | Score |
|---|---|---|
| Paired Attention | Metric | in progress |

Reproduce: `scripts/get_crossbarcodes.sh`, then `scripts/e2e_paired_attn.py`
