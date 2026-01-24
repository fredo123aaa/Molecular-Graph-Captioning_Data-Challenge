import pickle
import torch
import random
import csv
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from data_utils import *
import pandas as pd
import os

from train_gcn import MolGNN, DEVICE, TRAIN_EMB_CSV

@torch.no_grad()

def count_total_atoms(file_paths):
    total_atoms = 0
    total_graphs = 0
    
    for path in file_paths:
        try:
            with open(path, 'rb') as f:
                graph_list = pickle.load(f)
            
            file_atoms = 0
            for graph in graph_list:
                num_nodes = graph.x.size(0)
                file_atoms += num_nodes
            
            print(f"{path}: {len(graph_list)} graphs, {file_atoms} atoms")
            
            total_atoms += file_atoms
            total_graphs += len(graph_list)

        except FileNotFoundError:
            print(f"File not found: {path}")

    print(f"-" * 30)
    print(f"TOTAL: {total_graphs} graphs")
    print(f"TOTAL: {total_atoms} atoms")
    if total_graphs > 0:
        print(f"Average atoms per graph: {total_atoms / total_graphs:.2f}")


def take_samples_pkl(in_path, out_path, n=1000):
    try:
        with open(in_path, 'rb') as f:
            graph_list = pickle.load(f)
            
        sampled_data = random.sample(graph_list, n)
        
        with open(out_path, 'w') as f:
            writer = csv.writer(f)
            writer.writerow(['id', 'description'])
            for item in sampled_data:
                writer.writerow([item['id'], item['description']])
    except FileNotFoundError:
        print(f"File not found: {in_path}")

def take_samples_csv(in_path, out_path, n=1000):
    try:
        with open(in_path, 'rb') as f:
            graph_list = csv.load(f)
            
        sampled_data = random.sample(graph_list, n)
        
        with open(out_path, 'w') as f:
            writer = csv.writer(f)
            writer.writerow(['id', 'description'])
            for item in sampled_data:
                writer.writerow([item['id'], item['description']])
    except FileNotFoundError:
        print(f"File not found: {in_path}")


@torch.no_grad()
def encode_all_graphs(model, data_path, device):
    print(f"Encoding graphs from: {data_path}")
    dataset = PreprocessedGraphDataset(data_path)
    # shuffle=False is critical to keep order aligned
    loader = DataLoader(dataset, batch_size=64, shuffle=False, collate_fn=collate_fn)
    
    all_embs = []
    all_ids = []
    
    # SAFETY CHECK: Extract IDs manually if dataset.ids doesn't exist
    if hasattr(dataset, 'ids'):
        dataset_ids = dataset.ids
    else:
        dataset_ids = [data.id for data in dataset]

    model.eval()
    
    current_idx = 0
    # FIX: Unpack tuple (graphs, text_emb) from loader
    for graphs, _ in loader:
        graphs = graphs.to(device)
        
        emb = model(graphs)
        all_embs.append(emb)
        
        # Track IDs
        batch_len = graphs.num_graphs
        batch_ids = dataset_ids[current_idx : current_idx + batch_len]
        all_ids.extend(batch_ids)
        current_idx += batch_len

    all_embs = torch.cat(all_embs, dim=0)
    return all_embs, all_ids

def align_data(mol_embs, mol_ids, text_emb_dict, device):
    valid_mol_embs = []
    valid_text_embs = []
    valid_ids = []
    
    for i, mol_id in enumerate(mol_ids):
        if mol_id in text_emb_dict:
            valid_mol_embs.append(mol_embs[i])
            valid_text_embs.append(text_emb_dict[mol_id])
            valid_ids.append(mol_id)
            
    if not valid_ids:
        raise ValueError("No matching IDs found between Graphs and Text Embeddings!")

    mol_tensor = torch.stack(valid_mol_embs).to(device)
    text_tensor = torch.stack(valid_text_embs).to(device)
    
    mol_tensor = F.normalize(mol_tensor, dim=-1)
    text_tensor = F.normalize(text_tensor, dim=-1)
    
    return mol_tensor, text_tensor, valid_ids

def compute_rank_metrics(mol_tensor, text_tensor, k_values=[1, 5, 10]):
    # Similarity: Mol x Text_Transpose
    sims = mol_tensor @ text_tensor.t()
    
    # Sort descending
    sorted_indices = sims.argsort(dim=-1, descending=True)
    
    # Targets are simply [0, 1, 2, ... N] because rows are aligned
    targets = torch.arange(sims.size(0), device=sims.device).unsqueeze(1)
    
    is_correct = (sorted_indices == targets)
    
    # Get the rank (col index) where matches happened
    ranks = is_correct.nonzero()[:, 1] + 1
    
    results = {}
    results["MRR"] = (1.0 / ranks.float()).mean().item()
    
    for k in k_values:
        accuracy = (ranks <= k).float().mean().item()
        results[f"R@{k}"] = accuracy
        
    return results

def evaluate_retrieval(model, graph_path, emb_dict, device):
    # 1. Encode
    mol_raw, mol_ids = encode_all_graphs(model, graph_path, device)
    
    # 2. Align
    mol_aligned, txt_aligned, _ = align_data(mol_raw, mol_ids, emb_dict, device)
    
    # 3. Compute
    metrics = compute_rank_metrics(mol_aligned, txt_aligned)
    
    print("=" * 40)
    print(f"Evaluation on {graph_path}")
    print(f"Samples Evaluated: {len(mol_aligned)}")
    print("-" * 20)
    for k, v in metrics.items():
        if "R@" in k:
            print(f"{k}: {v*100:.2f}%")
        else:
            print(f"{k}: {v:.4f}")
    print("=" * 40)
    
    return metrics

if __name__ == "__main__":
    files = [
        "data/train_graphs.pkl",
        "data/validation_graphs.pkl", 
        "data/test_graphs.pkl"
    ]
    # count_total_atoms(files)
    # take_samples_pkl("data/train_graphs.pkl","Sample_data/input.csv")
    train_emb_sample = load_id2emb(TRAIN_EMB_CSV)
    emb_dim = len(next(iter(train_emb_sample.values())))
    
    
    model = MolGNN(out_dim=emb_dim).to(DEVICE)
    
    
    model_path = "model_checkpoint_epoch_5.pt"

    print(f"Loading model weights from {model_path}...")
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))


    # 2. RUN EVALUATION
    val_emb_dict = load_id2emb("data/validation_embeddings.csv")
    
    evaluate_retrieval(
        model=model, 
        graph_path="data/validation_graphs.pkl", 
        emb_dict=val_emb_dict,                   
        device=DEVICE
    )