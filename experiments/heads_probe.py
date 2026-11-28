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
import matplotlib.pyplot as plt

EN_COLA_DATA = "/workspace/tda_uncertainty/data/cola/en_cola"

train_df = pd.read_csv(os.path.join(EN_COLA_DATA, "texts", "in_domain_train.tsv"), sep='\t', names=['sentence_source', 'label', 'label_notes', 'sentence'])
val_df = pd.read_csv(os.path.join(EN_COLA_DATA, "texts", "in_domain_dev.tsv"), sep='\t', names=['sentence_source', 'label', 'label_notes', 'sentence'])

train_labels = train_df["label"].values
val_labels = val_df["label"].values
N_train = len(train_labels)
N_val = len(val_labels)

# One-hot probabilities of target labels required for the loss optimization
target_distribution = np.zeros((N_train, 2))
for i in range(N_train):
    target_distribution[i, train_labels[i]] = 1.0

# Softmax output of BERT-base-uncased model finetuned on En-CoLA
softmax_output_df = pd.read_csv(os.path.join(EN_COLA_DATA, "softmax_output.csv"), sep=",")
softmax_output = np.stack((softmax_output_df["label_0"].values, softmax_output_df["label_1"].values), axis=1)
train_predicted_labels = np.argmax(softmax_output, axis=1)

val_predictions_df = pd.read_csv(os.path.join(EN_COLA_DATA, "val_predictions.csv"), sep=",")
val_predicted_labels = val_predictions_df["predicted_labels"].values

train_features_ripser = np.load(os.path.join(EN_COLA_DATA, "train_ripser.npy"))
train_features_ripser = np.swapaxes(train_features_ripser, 2, 3)
val_features_ripser = np.load(os.path.join(EN_COLA_DATA, "dev_ripser.npy"))
val_features_ripser = np.swapaxes(val_features_ripser, 2, 3)

train_features_graph = np.load(os.path.join(EN_COLA_DATA, "train_s_w_e_v_c_b0b1_m_k_lists_array_6.npy"))
train_features_graph = np.mean(train_features_graph, axis=4)
val_features_graph = np.load(os.path.join(EN_COLA_DATA, "dev_s_w_e_v_c_b0b1_m_k_lists_array_6.npy"))
val_features_graph = np.mean(val_features_graph, axis=4)

train_features_template = np.load(os.path.join(EN_COLA_DATA, "train_template.npy"))
val_features_template = np.load(os.path.join(EN_COLA_DATA, "dev_template.npy"))

baseline_df = pd.read_csv(os.path.join(EN_COLA_DATA, "eval_rejection.csv"), sep=",")
baseline_accuracy = baseline_df["accuracy"].values

train_tensors = {
    'ripser': train_features_ripser,
    'graph': train_features_graph,
    'template': train_features_template
}

train_config = {
    'ripser': 12,
    'graph': 9,
    'template': 6
}

val_tensors = {
    'ripser': val_features_ripser,
    'graph': val_features_graph,
    'template': val_features_template
}

def sample_features(tensor_dict, n_config, precomputed_indices=None):
    """
    Samples unique feature combinations restricted exclusively to the last layer.
    """
    all_extracted_features = []
    saved_indices = {}
    
    for name, tensor in tensor_dict.items():
        n_features = n_config.get(name, 0)
        if n_features <= 0:
            continue
            
        max_layers, max_heads, max_dim, _ = tensor.shape
        last_layer_idx = max_layers - 1
        total_combinations = max_heads * max_dim
        
        if n_features > total_combinations:
            raise ValueError(f"Requested {n_features} unique features for '{name}' in the last layer, but only {total_combinations} combinations exist.")
        
        if precomputed_indices and name in precomputed_indices:
            type_indices = precomputed_indices[name]
        else:
            flat_indices = np.random.choice(total_combinations, size=n_features, replace=False)
            heads, feats = np.unravel_index(flat_indices, (max_heads, max_dim))
            layers = np.full_like(heads, last_layer_idx)
            type_indices = list(zip(layers.tolist(), heads.tolist(), feats.tolist()))
            
        saved_indices[name] = type_indices
        print(f"Extracting {len(type_indices)} unique features from the last layer (index {last_layer_idx}) for '{name}'...")
        
        for layer_idx, head_idx, feat_idx in type_indices:
            feature_slice = tensor[layer_idx, head_idx, feat_idx].flatten().reshape(1, -1)
            all_extracted_features.append(feature_slice)
            
    combined_features = np.vstack(all_extracted_features).T
    return combined_features, saved_indices

def build_feature_dataset():
    # 1. Build training features and capture the exact random indices used
    train_features, train_indices = sample_features(
        tensor_dict=train_tensors, 
        n_config=train_config, 
    )
    # 2. Build validation features using the EXACT SAME indices from training
    val_features, _ = sample_features(
        tensor_dict=val_tensors, 
        n_config=train_config, 
        precomputed_indices=train_indices
    )
    return train_features, val_features, train_indices


class ConfidenceLoss:
    def __init__(self, scaling_factor=0.01):
        self.scaling_factor = scaling_factor

    def __call__(self, p_batch, y_batch, c_batch):
        p_biased = c_batch * p_batch + (1 - c_batch) * y_batch
        L_t = -torch.sum(torch.log(p_biased + 1e-8) * y_batch)
        L_c = -torch.sum(torch.log(c_batch + 1e-8))
        L = L_t + self.scaling_factor * L_c
        return L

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

def train_score_predictor(train_features, num_epochs, batch_size):
    feature_dim = train_features.shape[1]
    N_train = train_features.shape[0]

    model = ScorePredictor(feature_dim=feature_dim)
    optimizer = Adam(model.parameters(), lr=5e-3)
    loss_fn = ConfidenceLoss(scaling_factor=0.001)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    num_batches = max(1, N_train // batch_size)

    model = model.to(device)
    model.train()
    
    for t in range(num_epochs):
        loss_epoch = 0
        for i in range(0, N_train, batch_size):
            optimizer.zero_grad()

            p_batch = torch.tensor(softmax_output[i:i+batch_size], dtype=torch.float32).to(device)
            y_batch = torch.tensor(target_distribution[i:i+batch_size], dtype=torch.float32).to(device)
            features_batch = torch.tensor(train_features[i:i+batch_size], dtype=torch.float32).to(device)
            c_batch = model(features_batch)

            loss = loss_fn(p_batch, y_batch, c_batch)
            loss_epoch += loss.item()
            loss.backward()
            optimizer.step()

        print(f"epoch: {t}  average_loss: {loss_epoch / num_batches}")
    return model

def test_score_predictor(model, features, true_labels, predicted_labels, batch_size):
    N = features.shape[0]
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model.eval()
    scores = np.zeros(N)

    with torch.no_grad():
        for i in range(0, N, batch_size):
            features_batch = torch.tensor(features[i:i+batch_size], dtype=torch.float32).to(device)
            c_batch = model(features_batch)
            scores[i:i+batch_size] = c_batch.flatten().detach().cpu().numpy()

    r_rate = [0.0]
    r_accuracy = [accuracy_score(true_labels, predicted_labels)]
    idx = np.argsort(scores)[::-1]

    for i in range(batch_size, N, batch_size):
        current_idx = idx[:(N - i)]
        if len(current_idx) == 0:
            break
        r_rate.append(i / N)
        r_accuracy.append(accuracy_score(predicted_labels[current_idx], true_labels[current_idx]))
        
    plt.figure()
    plt.plot(r_rate, r_accuracy, label="score predictor")
    plt.plot(r_rate[:len(baseline_accuracy)], baseline_accuracy[:len(r_rate)], label="softmax response")
    plt.xlabel("rejection rate")
    plt.ylabel("accuracy")
    plt.title("UE via graph features on test set")
    plt.legend()
    plt.show()

    s0 = r_accuracy[0]
    s = np.trapz(r_accuracy, dx=batch_size / N)
    return s - s0, scores

def run_heads_probe(n_trials=10, output_dir="./checkpoints"):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler("./heads_probe.log", mode="w"), # Writes to file (mode='w' overwrites each run, change to 'a' to append)
            logging.StreamHandler()                            # Prints to console
        ],
        force=True # Ensures reconfiguration works if logging was already initialized
    )
    logger = logging.getLogger("heads_probe")
    
    
    # Ensure output directory exists
    os.makedirs(output_dir, exist_ok=True)
    
    best_val_metric = -float('inf')
    best_model_state = None
    best_indices = None
    
    for i in range(n_trials):
        print(f"\n--- Starting Trial {i+1}/{n_trials} ---")
        
        # 1. Sample fresh features for this trial
        train_features, val_features, train_indices = build_feature_dataset()
        
        # 2. Train and evaluate
        model = train_score_predictor(train_features, num_epochs=100, batch_size=32)
        s, scores = test_score_predictor(model, val_features, val_labels, val_predicted_labels, batch_size=8)
        
        logger.info(f"Trial {i}: val_metric={s}")
        
        # 3. Track and update if this trial performs better
        if s > best_val_metric:
            best_val_metric = s
            # Deep copy state dict to CPU memory to preserve weights
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_indices = train_indices
            logger.info(f"New best model found at trial {i} with val_metric={s:.4f}")

    # 4. Save the best model weights and feature indices to disk
    if best_model_state is not None:
        model_path = os.path.join(output_dir, "best_score_predictor_v1.pt")
        indices_path = os.path.join(output_dir, "best_feature_indices_v1.json")
        
        torch.save(best_model_state, model_path)
        with open(indices_path, "w") as f:
            json.dump(best_indices, f, indent=4)
            
        logger.info(f"Saved best model weights to {model_path}")
        logger.info(f"Saved best feature indices to {indices_path}")
        print(f"\n[Done] Best validation metric across {n_trials} trials: {best_val_metric:.4f}")
        print(f"Artifacts saved to {output_dir}/")
        
    return best_val_metric

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_trials", type=int, default=1)
    args = parser.parse_args()
    run_heads_probe(args.n_trials)