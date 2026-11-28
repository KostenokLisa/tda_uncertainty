import os
import json
import logging
import argparse
import random
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from sklearn.metrics import accuracy_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
EN_COLA_DATA = os.path.join(ROOT, "en_cola")
INDICES_PATH = os.path.join(ROOT, "checkpoints", "best_feature_indices.json")

def set_seed(seed: int):
    """Ensure complete reproducibility across all libraries."""
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# --- 1. Load Data ---
train_df = pd.read_csv(os.path.join(EN_COLA_DATA, "texts", "in_domain_train.tsv"), sep='\t', names=['sentence_source', 'label', 'label_notes', 'sentence'])
val_df = pd.read_csv(os.path.join(EN_COLA_DATA, "texts", "in_domain_dev.tsv"), sep='\t', names=['sentence_source', 'label', 'label_notes', 'sentence'])

train_labels = train_df["label"].values
val_labels = val_df["label"].values
N_train = len(train_labels)
N_val = len(val_labels)

target_distribution = np.zeros((N_train, 2))
for i in range(N_train):
    target_distribution[i, train_labels[i]] = 1.0

softmax_output_df = pd.read_csv(os.path.join(EN_COLA_DATA, "softmax_output.csv"), sep=",")
softmax_output = np.stack((softmax_output_df["label_0"].values, softmax_output_df["label_1"].values), axis=1)

val_predictions_df = pd.read_csv(os.path.join(EN_COLA_DATA, "val_predictions.csv"), sep=",")
val_predicted_labels = val_predictions_df["predicted_labels"].values

# Load Tensors
train_features_ripser = np.load(os.path.join(EN_COLA_DATA, "train_ripser.npy"))
train_features_ripser = np.swapaxes(train_features_ripser, 2, 3)
val_features_ripser = np.load(os.path.join(EN_COLA_DATA, "dev_ripser.npy"))
val_features_ripser = np.swapaxes(val_features_ripser, 2, 3)

train_features_graph = np.load(os.path.join(EN_COLA_DATA, "train_s_w_e_v_c_b0b1_m_k_lists_array_6.npy"))
train_features_graph = np.mean(train_features_graph, axis=4)
val_features_graph = np.load(os.path.join(EN_COLA_DATA, "dev_s_w_e_v_c_b0b1_m_k_lists_array_6.npy"))
val_features_graph = np.mean(val_features_graph, axis=4)

train_features_template = np.load(os.path.join(EN_COLA_DATA, "train_template.npy"))
val_features_template = np.load(os.path.join(EN_COLA_DATA,"dev_template.npy"))

train_tensors = {
    'ripser': train_features_ripser,
    'graph': train_features_graph,
    'template': train_features_template
}

val_tensors = {
    'ripser': val_features_ripser,
    'graph': val_features_graph,
    'template': val_features_template
}

def load_feature_dataset(tensor_dict, indices_file):
    if not os.path.exists(indices_file):
        raise FileNotFoundError(f"Indices file not found at {indices_file}.")
        
    with open(indices_file, "r") as f:
        precomputed_indices = json.load(f)
        
    all_extracted_features = []
    for name, tensor in tensor_dict.items():
        if name not in precomputed_indices:
            continue
        type_indices = precomputed_indices[name]
        for layer_idx, head_idx, feat_idx in type_indices:
            feature_slice = tensor[layer_idx, head_idx, feat_idx].flatten().reshape(1, -1)
            all_extracted_features.append(feature_slice)
            
    return np.vstack(all_extracted_features).T

class ConfidenceLoss(nn.Module):
    def __init__(self, scaling_factor=0.01):
        super().__init__()
        self.scaling_factor = scaling_factor

    def forward(self, p_batch, y_batch, c_batch):
        p_biased = c_batch * p_batch + (1 - c_batch) * y_batch
        L_t = -torch.sum(torch.log(p_biased + 1e-8) * y_batch)
        L_c = -torch.sum(torch.log(c_batch + 1e-8))
        return L_t + self.scaling_factor * L_c

class ScorePredictor(nn.Module):
    def __init__(self, feature_dim):
        super(ScorePredictor, self).__init__()
        self.lin1 = nn.Linear(feature_dim, feature_dim * 4)
        self.act1 = nn.Sigmoid()
        self.lin2 = nn.Linear(feature_dim * 4, 1)
        self.act2 = nn.Sigmoid()

    def forward(self, x):
        x = self.act1(self.lin1(x))
        x = self.act2(self.lin2(x))
        return x

def run_single_experiment(indices_path, lr, num_epochs, scaling_factor, batch_size, val_batch_size, seed):
    set_seed(seed)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    
    train_features = load_feature_dataset(train_tensors, indices_path)
    val_features = load_feature_dataset(val_tensors, indices_path)
    
    feature_dim = train_features.shape[1]
    model = ScorePredictor(feature_dim=feature_dim).to(device)
    optimizer = Adam(model.parameters(), lr=lr)
    loss_fn = ConfidenceLoss(scaling_factor=scaling_factor)
    
    # Training Loop
    model.train()
    for epoch in range(num_epochs):
        for i in range(0, N_train, batch_size):
            optimizer.zero_grad()
            p_batch = torch.tensor(softmax_output[i:i+batch_size], dtype=torch.float32).to(device)
            y_batch = torch.tensor(target_distribution[i:i+batch_size], dtype=torch.float32).to(device)
            feat_batch = torch.tensor(train_features[i:i+batch_size], dtype=torch.float32).to(device)
            c_batch = model(feat_batch)
            
            loss = loss_fn(p_batch, y_batch, c_batch)
            loss.backward()
            optimizer.step()
            
    # Evaluation Loop using val_batch_size
    model.eval()
    scores = np.zeros(N_val)
    with torch.no_grad():
        for i in range(0, N_val, val_batch_size):
            feat_batch = torch.tensor(val_features[i:i+val_batch_size], dtype=torch.float32).to(device)
            c_batch = model(feat_batch)
            scores[i:i+val_batch_size] = c_batch.flatten().detach().cpu().numpy()
            
    r_accuracy = [accuracy_score(val_labels, val_predicted_labels)]
    idx = np.argsort(scores)[::-1]
    
    for i in range(val_batch_size, N_val, val_batch_size):
        curr_idx = idx[:(N_val - i)]
        if len(curr_idx) == 0:
            break
        r_accuracy.append(accuracy_score(val_predicted_labels[curr_idx], val_labels[curr_idx]))
        
    s0 = r_accuracy[0]
    val_auc_diff = np.trapz(r_accuracy, dx=val_batch_size / N_val) - s0
    return val_auc_diff

def run_multi_seed_pipeline(indices_path, seeds=[120, 121, 122, 123, 124], lr=1e-3, num_epochs=50, scaling_factor=0.01, batch_size=32, val_batch_size=8):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    logger = logging.getLogger("multi_seed_experiment")
    
    metrics = []
    logger.info(f"Running end-to-end evaluation across seeds: {seeds} | train_batch={batch_size}, val_batch={val_batch_size}")
    
    for seed in seeds:
        logger.info(f"--- Starting run with seed {seed} ---")
        val_auc_diff = run_single_experiment(indices_path, lr, num_epochs, scaling_factor, batch_size, val_batch_size, seed)
        metrics.append(val_auc_diff)
        logger.info(f"Seed {seed} | Validation AUC Diff: {val_auc_diff:.4f}")
        
    mean_score = np.mean(metrics)
    var_score = np.std(metrics)
    
    logger.info("==========================================")
    logger.info(f"Final Results across {len(seeds)} seeds:")
    logger.info(f"Mean: {mean_score:.4f} ± Std: {var_score:.4f}")
    logger.info("==========================================")
    
    return mean_score, var_score

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--indices", type=str, default=INDICES_PATH, help="Path to precomputed feature indices JSON")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--scaling", type=float, default=0.01, help="Confidence loss scaling factor")
    parser.add_argument("--batch_size", type=int, default=32, help="Training batch size")
    parser.add_argument("--val_batch_size", type=int, default=4, help="Validation/Inference batch size")
    args = parser.parse_args()
    
    run_multi_seed_pipeline(
        indices_path=args.indices,
        seeds=[117, 118, 119, 120, 121],
        lr=args.lr,
        num_epochs=args.epochs,
        scaling_factor=args.scaling,
        batch_size=args.batch_size,
        val_batch_size=args.val_batch_size
    )