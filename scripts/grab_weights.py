import os
import re
import argparse
import numpy as np
from pathlib import Path
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, BertModel

def grab_attention_weights(model, tokenizer, sentences, MAX_LEN, device='cuda:0'):
    inputs = tokenizer(
        [text_preprocessing(s) for s in sentences],
        return_tensors='pt',
        add_special_tokens=True,
        max_length=MAX_LEN,
        padding="max_length",
        truncation=True
    )
    input_ids = inputs['input_ids'].to(device)
    token_type_ids = inputs["token_type_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    
    with torch.no_grad():
        outputs = model(input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids)
        attention = outputs['attentions'] # tuple of length n_layers
    
    attention_numpy = np.asarray([layer.cpu().numpy() for layer in attention], dtype=np.float16)
    return attention_numpy

def grab_weights_for_all(reviews,
                         batch_size=32,
                         MAX_LEN=128,
                         model_name='bert-base-multilingual-cased',
                         layers_of_interest=[1, 3, 5, 7, 9],
                         heads_of_interest=[11],
                         recalculate=True,
                         output_file='attn_layers_default_heads_default.npy'
                         ):
    r_file = Path(output_file)

    if r_file.is_file() and not recalculate:
        adj_matrices = np.load(r_file)
        print(f"Загружены ранее вычисленные веса из {r_file}.")
        return adj_matrices

    model = BertModel.from_pretrained(model_name, output_attentions=True, attn_implementation="eager")
    # Use the tokenizer saved with the model (keeps its own do_lower_case), so the
    # attention matches what the fine-tuned classifier actually saw.
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    print(f"Tokenizer: {type(tokenizer).__name__}, do_lower_case={getattr(tokenizer, 'do_lower_case', None)}")
    
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    model.eval()

    all_adj_matrices = []

    for i in tqdm(range(0, len(reviews), batch_size), desc="Вычисление весов (батчами)"):
        batch_reviews = reviews[i : i + batch_size]
        attention_w = grab_attention_weights(model, tokenizer, batch_reviews, MAX_LEN, device=device)
        
        layers_idx = np.array(layers_of_interest)
        heads_idx = np.array(heads_of_interest)
        
        # attention_w shape: (layers, batch_size, heads, seq_len, seq_len)
        # Extract subset of layers and heads: shape (len(layers), batch_size, len(heads), MAX_LEN, MAX_LEN)
        batch_adj = attention_w[np.ix_(layers_idx, np.arange(len(batch_reviews)), heads_idx)]
        
        # Transpose to shape: (batch_size, len(layers), len(heads), MAX_LEN, MAX_LEN)
        batch_adj = np.transpose(batch_adj, (1, 0, 2, 3, 4))
        
        all_adj_matrices.append(batch_adj)

    # Concatenate along batch dimension -> (n_samples, len(layers), len(heads), max_len, max_len)
    adj_matrices = np.concatenate(all_adj_matrices, axis=0)
    
    np.save(r_file, adj_matrices)
    print(f"Результаты сохранены в файл {r_file} с формой: {adj_matrices.shape}")
        
    return adj_matrices

def text_preprocessing(text):
    text = re.sub(r'(@.*?)[\s]', ' ', text)
    text = re.sub(r'&amp;', '&', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract configurable BERT attention matrices.")
    parser.add_argument("--layers", type=int, nargs="+", default=[1, 3, 5, 7, 9], help="List of layer indices to extract")
    parser.add_argument("--heads", type=int, nargs="+", default=[11], help="List of head indices to extract")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for extraction")
    parser.add_argument("--max_len", type=int, default=128, help="Maximum token sequence length")
    parser.add_argument("--model_name", type=str, default="en_cola/en-cola-finetuned", help="Hugging Face model name or local path")
    parser.add_argument("--data_path", type=str, default="en_cola/texts/in_domain_train.tsv", help="Path to CoLA TSV file")
    parser.add_argument("--recalculate", action="store_true", help="Force recalculation even if file exists")
    parser.add_argument("--tag", type=str, default="")
    
    args = parser.parse_args()
    
    # Format dynamic filename string
    layers_str = "_".join(map(str, args.layers))
    heads_str = "_".join(map(str, args.heads))
    output_filename = f"{args.tag}_attn_layers_{layers_str}_heads_{heads_str}.npy"
    
    print(f"Loading sentences from {args.data_path}...")
    import pandas as pd
    df = pd.read_csv(args.data_path, sep='\t', names=['sentence_source', 'label', 'label_notes', 'sentence'])
    reviews = df['sentence'].tolist()
    print(f"Loaded {len(reviews)} sentences.")
    
    matrices = grab_weights_for_all(
        reviews=reviews,
        batch_size=args.batch_size,
        MAX_LEN=args.max_len,
        model_name=args.model_name,
        layers_of_interest=args.layers,
        heads_of_interest=args.heads,
        recalculate=args.recalculate,
        output_file=output_filename
    )
