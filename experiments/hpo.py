import os
import json
import logging
import argparse
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from sklearn.metrics import accuracy_score
from sklearn.model_selection import KFold
import optuna

EN_COLA_DATA = "/workspace/tda_uncertainty/data/cola/en_cola"
INDICES_PATH = "./checkpoints/best_feature_indices.json"

# --- 1. Load Data ---
train_df = pd.read_csv(os.path.join(EN_COLA_DATA, "texts", "in_domain_train.tsv"), sep='\t', names=['sentence_source', 'label', 'label_notes', 'sentence'])
train_labels = train_df["label"].values
N_train = len(train_labels)

target_distribution = np.zeros((N_train, 2))
for i in range(N_train):
    target_distribution[i, train_labels[i]] = 1.0

softmax_output_df = pd.read_csv(os.path.join(EN_COLA_DATA, "softmax_output.csv"), sep=",")
softmax_output = np.stack((softmax_output_df["label_0"].values, softmax_output_df["label_1"].values), axis=1)
train_predicted_labels = np.argmax(softmax_output, axis=1)

train_features_ripser = np.load(os.path.join(EN_COLA_DATA, "train_ripser.npy"))
train_features_ripser = np.swapaxes(train_features_ripser, 2, 3)

train_features_graph = np.load(os.path.join(EN_COLA_DATA, "train_s_w_e_v_c_b0b1_m_k_lists_array_6.npy"))
train_features_graph = np.mean(train_features_graph, axis=4)

train_features_template = np.load(os.path.join(EN_COLA_DATA, "train_template.npy"))

train_tensors = {
    'ripser': train_features_ripser,
    'graph': train_features_graph,
    'template': train_features_template
}

# --- 2. Load Existing Indices and Build Dataset ---
def load_feature_dataset(tensor_dict, indices_file):
    if not os.path.exists(indices_file):
        raise FileNotFoundError(f"Indices file not found at {indices_file}. Run the random sampling script first.")
        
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
            
    combined_features = np.vstack(all_extracted_features).T
    return combined_features, precomputed_indices

train_features, saved_indices = load_feature_dataset(train_tensors, INDICES_PATH)

# --- 3. Loss & Model Definition ---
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

# --- 4. Optuna Objective Function ---
def objective(trial):
    # Suggest hyperparameters to explore
    lr = trial.suggest_float("lr", 1e-3, 1e-2, log=True)
    batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
    scaling_factor = trial.suggest_float("scaling_factor", 1e-3, 0.1, log=True)
    num_epochs = 100  # fixed or can also be tuned via trial.suggest_int

    n_splits = 3
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    
    fold_metrics = []

    for fold, (train_idx, val_idx) in enumerate(kf.split(train_features)):
        X_tr, X_va = train_features[train_idx], train_features[val_idx]
        p_tr, p_va = softmax_output[train_idx], softmax_output[val_idx]
        y_tr, y_va = target_distribution[train_idx], target_distribution[val_idx]
        true_labels_va = train_labels[val_idx]
        pred_labels_va = train_predicted_labels[val_idx]
        
        feature_dim = X_tr.shape[1]
        model = ScorePredictor(feature_dim=feature_dim).to(device)
        optimizer = Adam(model.parameters(), lr=lr)
        loss_fn = ConfidenceLoss(scaling_factor=scaling_factor)
        
        # Training loop
        model.train()
        for epoch in range(num_epochs):
            for i in range(0, len(X_tr), batch_size):
                optimizer.zero_grad()
                p_batch = torch.tensor(p_tr[i:i+batch_size], dtype=torch.float32).to(device)
                y_batch = torch.tensor(y_tr[i:i+batch_size], dtype=torch.float32).to(device)
                feat_batch = torch.tensor(X_tr[i:i+batch_size], dtype=torch.float32).to(device)
                c_batch = model(feat_batch)
                
                loss = loss_fn(p_batch, y_batch, c_batch)
                loss.backward()
                optimizer.step()
                
        # Validation evaluation
        model.eval()
        scores = np.zeros(len(X_va))
        with torch.no_grad():
            for i in range(0, len(X_va), batch_size):
                feat_batch = torch.tensor(X_va[i:i+batch_size], dtype=torch.float32).to(device)
                c_batch = model(feat_batch)
                scores[i:i+batch_size] = c_batch.flatten().detach().cpu().numpy()
                
        r_accuracy = [accuracy_score(true_labels_va, pred_labels_va)]
        idx = np.argsort(scores)[::-1]
        N_v = len(X_va)
        
        for i in range(batch_size, N_v, batch_size):
            curr_idx = idx[:(N_v - i)]
            if len(curr_idx) == 0:
                break
            r_accuracy.append(accuracy_score(pred_labels_va[curr_idx], true_labels_va[curr_idx]))
            
        s0 = r_accuracy[0]
        s = np.trapz(r_accuracy, dx=batch_size / N_v)
        fold_metrics.append(s - s0)

    # Return mean validation metric across folds to maximize
    return np.mean(fold_metrics)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_trials", type=int, default=20, help="Number of Optuna optimization trials")
    args = parser.parse_args()

    # Suppress Optuna logging spam if desired
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    print(f"Starting Optuna hyperparameter search across {args.n_trials} trials...")
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=args.n_trials)

    print("\n[Optimization Complete]")
    print(f"Best Validation Metric (AUC diff): {study.best_value:.4f}")
    print("Best Hyperparameters:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")
