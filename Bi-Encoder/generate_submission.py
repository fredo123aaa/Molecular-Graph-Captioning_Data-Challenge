import os
import torch
import torch.nn.functional as F
import pandas as pd
from torch.utils.data import DataLoader
from transformers import DistilBertTokenizer
from tqdm import tqdm

# Imports from your existing setup
from data_utils import (
    load_descriptions_from_graphs, 
    PreprocessedGraphDataset, 
    PreprocessedGraphDatasetText, 
    TextGraphBatch,
    collate_fn)
from bi_encoder import DualEncoder

# =========================================================
# CONFIG
# =========================================================
TRAIN_GRAPHS = "data/train_graphs.pkl"
TEST_GRAPHS  = "data/test_graphs.pkl"
MODEL_PATH   = "models/bi_encoder_best.pt"
OUTPUT_CSV   = "submission.csv"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BATCH_SIZE = 64

@torch.no_grad()
def generate_submission(model, train_data_path, test_data_path, device, output_csv):
    """
    Hybrid function: Uses new Model but old Data Logic.
    """
    model.eval()
    
    # ---------------------------------------------------------
    # 1. GENERATE TRAIN TEXT EMBEDDINGS (The Reference)
    # ---------------------------------------------------------
    print(f"Loading Train Data from {train_data_path}...")
    tokenizer = DistilBertTokenizer.from_pretrained('distilbert-base-uncased')
    
    # We use PreprocessedGraphDatasetText here because we need the text/descriptions
    train_ds = PreprocessedGraphDatasetText(train_data_path)
    train_collate = TextGraphBatch(tokenizer, max_len=128)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=train_collate)
    
    print("Generating Training Text Embeddings...")
    train_embs_list = []
    train_descriptions = [] 
    
    # We extract descriptions directly from the dataset to ensure alignment
    # PreprocessedGraphDatasetText.graphs contains the objects with .description
    for g in train_ds.graphs:
        train_descriptions.append(g.description)

    for _, text_inputs in tqdm(train_dl, desc="Indexing Train Text"):
        input_ids = text_inputs['input_ids'].to(device)
        attention_mask = text_inputs['attention_mask'].to(device)
        
        # New Model: Text Encoder
        vec = model.text_encoder(input_ids, attention_mask)
        vec = F.normalize(vec, dim=-1)
        train_embs_list.append(vec.cpu())

    train_embs = torch.cat(train_embs_list, dim=0).to(device)
    print(f"Indexed {train_embs.size(0)} training descriptions.")

    # ---------------------------------------------------------
    # 2. GENERATE TEST GRAPH EMBEDDINGS (The Query)
    # ---------------------------------------------------------
    print(f"Loading Test Data from {test_data_path}...")
    # USE EXACT CLASS FROM BASELINE
    test_ds = PreprocessedGraphDataset(test_data_path)
    test_dl = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)
    
    print(f"Test set size: {len(test_ds)}")
    
    test_mol_embs = []
    # USE EXACT ID LOGIC FROM BASELINE
    test_ids_ordered = []
    
    for graphs in tqdm(test_dl, desc="Encoding Test Graphs"):
        graphs = graphs.to(device)
        
        # New Model: Graph Encoder
        mol_emb = model.graph_encoder(graphs)
        mol_emb = F.normalize(mol_emb, dim=-1)
        
        test_mol_embs.append(mol_emb)
        
        # EXACT BASELINE LOGIC FOR IDs
        batch_num = graphs.num_graphs
        start_idx = len(test_ids_ordered)
        # Assuming test_ds has the .ids attribute as in your baseline
        if hasattr(test_ds, 'ids'):
            test_ids_ordered.extend(test_ds.ids[start_idx:start_idx + batch_num])
        else:
            # Fallback if attribute is missing (safety net)
            test_ids_ordered.extend([g.id for g in graphs.to_data_list()])

    test_mol_embs = torch.cat(test_mol_embs, dim=0).to(device)
    print(f"Encoded {test_mol_embs.size(0)} test molecules.")

    # ---------------------------------------------------------
    # 3. RETRIEVAL & SAVING
    # ---------------------------------------------------------
    print("Calculating Similarity & Ranking...")
    # Matrix Multiply: [Test_Size, Train_Size]
    similarities = test_mol_embs @ train_embs.t()
    
    most_similar_indices = similarities.argmax(dim=-1).cpu()
    
    results = []
    print("Building Results CSV...")
    for i, test_id in enumerate(test_ids_ordered):
        train_idx = most_similar_indices[i].item()
        
        # Map back to description
        retrieved_desc = train_descriptions[train_idx]
        
        results.append({
            'ID': test_id,
            'description': retrieved_desc
        })
        
        if i < 3:
            print(f"Sample {i} | ID: {test_id} -> {retrieved_desc[:50]}...")
            
    results_df = pd.DataFrame(results)
    results_df.to_csv(output_csv, index=False)
    print(f"\n{'='*80}")
    print(f"Saved submission to: {output_csv}")

def main():
    print(f"Device: {DEVICE}")
    
    if not os.path.exists(MODEL_PATH):
        print(f"Error: {MODEL_PATH} not found.")
        return

    # Initialize New Model
    # Ensure these params match your training!
    model = DualEncoder(gnn_hidden=128, out_dim=256, gnn_layers=5)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    
    generate_submission(
        model=model, 
        train_data_path=TRAIN_GRAPHS, 
        test_data_path=TEST_GRAPHS, 
        device=DEVICE, 
        output_csv=OUTPUT_CSV
    )

if __name__ == "__main__":
    main()