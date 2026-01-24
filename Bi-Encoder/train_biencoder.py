import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import DistilBertTokenizer

from data_utils import *
from bi_encoder import *
from data_utils import *

# =========================================================
# CONFIG
# =========================================================
TRAIN_GRAPHS = "data/train_graphs.pkl"
VAL_GRAPHS   = "data/validation_graphs.pkl"

# Training parameters
BATCH_SIZE = 32
EPOCHS = 300
LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL_SAVE_PATH = "models/bi_encoder_best.pt"

if not os.path.exists("models"):
    os.makedirs("models")

# =========================================================
# Training and Evaluation
# =========================================================
def train_epoch_biencoder(model, loader, optimizer, device, temperature = 0.07):
    model.train()
    total_loss, total = 0.0, 0

    for graphs, text_inputs in loader:
        graphs = graphs.to(device)
        
        # Unpack dictionary for clean passing
        input_ids = text_inputs['input_ids'].to(device)
        attention_mask = text_inputs['attention_mask'].to(device)
        text_inputs_dict = {'input_ids': input_ids, 'attention_mask': attention_mask}

        mol_vec, text_vec = model(graphs, text_inputs_dict)

        mol_vec = F.normalize(mol_vec, dim=-1)
        text_vec = F.normalize(text_vec, dim=-1)

        logits = (mol_vec @ text_vec.t()) / temperature

        
        batch_size = mol_vec.size(0)
        labels = torch.arange(batch_size, device=device)

        loss_i = F.cross_entropy(logits, labels)
        loss_t = F.cross_entropy(logits.t(), labels)
        loss = (loss_i + loss_t) / 2

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if total == 0:
            print(f"Mol Norm: {mol_vec.norm(dim=-1).mean().item()}")
            print(f"Text Norm: {text_vec.norm(dim=-1).mean().item()}")
            print(f"Loss Item: {loss.item()}")


        bs = graphs.num_graphs
        total_loss += loss.item() * bs
        total += bs

    return total_loss / total


@torch.no_grad()
def eval_retrieval(graph_path, tokenizer, model, device):
    # Re-instantiate loader inside eval (Matches train_gcn structure)
    ds = PreprocessedGraphDatasetText(graph_path)
    # Use the new collator
    collate = TextGraphBatch(tokenizer, max_len=128)
    dl = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collate)

    all_mol, all_txt = [], []
    
    # print("Generating validation embeddings...")
    for graphs, text_inputs in dl:
        graphs = graphs.to(device)
        input_ids = text_inputs['input_ids'].to(device)
        attention_mask = text_inputs['attention_mask'].to(device)
        text_inputs_dict = {'input_ids': input_ids, 'attention_mask': attention_mask}

        mol_vec, text_vec = model(graphs, text_inputs_dict)
        
        # Explicit normalize
        all_mol.append(F.normalize(mol_vec, dim=-1))
        all_txt.append(F.normalize(text_vec, dim=-1))

    all_mol = torch.cat(all_mol, dim=0)
    all_txt = torch.cat(all_txt, dim=0)

    sims = all_txt @ all_mol.t()
    ranks = sims.argsort(dim=-1, descending=True)

    N = all_txt.size(0)
    device = sims.device
    correct = torch.arange(N, device=device)

    pos = (ranks == correct.unsqueeze(1)).nonzero()[:, 1] + 1

    mrr = (1.0 / pos.float()).mean().item()

    results = {"MRR": mrr}

    for k in (1, 5, 10):
        hitk = (pos <= k).float().mean().item()
        results[f"R@{k}"] = hitk
        results[f"Hit@{k}"] = hitk

    return results


# =========================================================
# Main Training Loop
# =========================================================
def main():
    print(f"Device: {DEVICE}")
    
    # 1. Tokenizer (Replaces load_id2emb from train_gcn)
    print("Loading Tokenizer...")
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    
    if not os.path.exists(TRAIN_GRAPHS):
        print(f"Error: Graphs not found at {TRAIN_GRAPHS}")
        return
    
    # 2. Dataset & Loader
    train_ds = PreprocessedGraphDatasetText(TRAIN_GRAPHS)
    collate = TextGraphBatch(tokenizer, max_len=128)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate)

    # 3. Model
    print("Initializing Model...")
    # These params must match what you defined in bi_encoder.py
    model = DualEncoder(gnn_hidden=128, out_dim=256, gnn_layers=5).to(DEVICE)

    # 4. Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    best_mrr = 0.0
    best_epoch = 0
    model_path = "models/bi_encoder_best.pt"
    if not os.path.exists("models"):
        os.makedirs("models")

    print("\nStarting Training...")
    for ep in range(EPOCHS):
        train_loss = train_epoch_biencoder(model, train_dl, optimizer, DEVICE)
        
        if os.path.exists(VAL_GRAPHS):
            # Pass tokenizer to eval (needed for live tokenization)
            val_scores = eval_retrieval(VAL_GRAPHS, tokenizer, model, DEVICE)
            current_mrr = val_scores['MRR']
            
            if current_mrr > best_mrr:
                best_mrr = current_mrr
                best_epoch = ep + 1
                torch.save(model.state_dict(), model_path)
                print(f"Epoch {ep+1}/{EPOCHS} - loss={train_loss:.4f} - val={val_scores} **BEST** (MRR: {best_mrr:.4f})")
            else:
                print(f"Epoch {ep+1}/{EPOCHS} - loss={train_loss:.4f} - val={val_scores}")
        else:
            val_scores = {}
            print(f"Epoch {ep+1}/{EPOCHS} - loss={train_loss:.4f}")

    print(f"\nBest model from epoch {best_epoch} with MRR: {best_mrr:.4f}")
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    main()