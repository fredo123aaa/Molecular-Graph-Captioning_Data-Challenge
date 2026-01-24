import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from torch_geometric.data import Batch
from torch_geometric.nn import GINEConv, GPSConv, global_add_pool, global_max_pool, global_mean_pool
from torch_geometric.nn.attention import PerformerAttention

from data_utils import (
    load_id2emb,
    PreprocessedGraphDataset, collate_fn, x_map, e_map
)


# =========================================================
# CONFIG
# =========================================================
# Data paths
TRAIN_GRAPHS = "data/train_graphs.pkl"
VAL_GRAPHS   = "data/validation_graphs.pkl"
TEST_GRAPHS  = "data/test_graphs.pkl"

TRAIN_EMB_CSV = "data/train_embeddings.csv"
VAL_EMB_CSV   = "data/validation_embeddings.csv"

# Training parameters
BATCH_SIZE = 32
EPOCHS = 200
LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =========================================================
# MODEL: GNN to encode graphs (GINE, with edge features)
# =========================================================

class MolGNN(nn.Module):
    """GPS (Graph Transformer + Message Passing) model for molecular graphs"""
    
    def __init__(self, hidden=256, out_dim=768, layers=4, heads=8, dropout=0.2):
        super().__init__()
        
        # Node features: 9 categorical features that will be one-hot encoded
        # Total one-hot dimension: 119 + 9 + 11 + 12 + 9 + 5 + 8 + 2 + 2 = 177
        one_hot_dims = [119, 9, 11, 12, 9, 5, 8, 2, 2]
        total_node_dim = sum(one_hot_dims)  # 177
        
        # Edge features: 3 categorical features
        # Total one-hot dimension: 22 + 6 + 2 = 30
        edge_one_hot_dims = [22, 6, 2]
        total_edge_dim = sum(edge_one_hot_dims)  # 30
        
        # Project one-hot encodings to hidden dimension
        self.node_proj = nn.Linear(total_node_dim, hidden)
        self.edge_proj = nn.Linear(total_edge_dim, hidden)
        
        # GPS layers: combine GNN message passing + Transformer attention
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        
        for _ in range(layers):
            # GNN component (GINE for edge features)
            gnn = GINEConv(
                nn.Sequential(
                    nn.Linear(hidden, hidden * 2),
                    nn.BatchNorm1d(hidden * 2),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                    nn.Linear(hidden * 2, hidden)
                )
            )
            
            # GPS layer: GNN + Multi-head attention
            conv = GPSConv(
                channels=hidden,
                conv=gnn,
                heads=heads,
                attn_type='multihead',
                attn_kwargs={'dropout': dropout}
            )
            
            self.convs.append(conv)
            self.norms.append(nn.LayerNorm(hidden))
        
        # Graph-level pooling (sum + mean + max)
        self.pooling_dim = hidden * 3
        
        # Final projection to output dimension
        self.proj = nn.Sequential(
            nn.Linear(self.pooling_dim, hidden * 2),
            nn.BatchNorm1d(hidden * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, out_dim)
        )
        
        self.dropout = dropout
    
    def forward(self, batch):
        """
        Args:
            batch: PyG Batch object with:
                - x: [num_nodes, 9] categorical node features
                - edge_index: [2, num_edges] 
                - edge_attr: [num_edges, 3] categorical edge features
                - batch: [num_nodes] graph assignment
        
        Returns:
            g: [batch_size, out_dim] normalized graph embeddings
        """
        # One-hot encode node features
        one_hots = []
        one_hots.append(F.one_hot(batch.x[:, 0].long(), num_classes=119))  # atomic_num
        one_hots.append(F.one_hot(batch.x[:, 1].long(), num_classes=9))    # chirality
        one_hots.append(F.one_hot(batch.x[:, 2].long(), num_classes=11))   # degree
        one_hots.append(F.one_hot(batch.x[:, 3].long(), num_classes=12))   # formal_charge
        one_hots.append(F.one_hot(batch.x[:, 4].long(), num_classes=9))    # num_hs
        one_hots.append(F.one_hot(batch.x[:, 5].long(), num_classes=5))    # num_radical_electrons
        one_hots.append(F.one_hot(batch.x[:, 6].long(), num_classes=8))    # hybridization
        one_hots.append(F.one_hot(batch.x[:, 7].long(), num_classes=2))    # is_aromatic
        one_hots.append(F.one_hot(batch.x[:, 8].long(), num_classes=2))    # is_in_ring
        
        h = torch.cat(one_hots, dim=-1).float()  # [num_nodes, 177]
        h = self.node_proj(h)  # [num_nodes, hidden]
        
        # One-hot encode edge features
        edge_attr = None
        if batch.edge_attr is not None:
            edge_one_hots = []
            edge_one_hots.append(F.one_hot(batch.edge_attr[:, 0].long(), num_classes=22))  # bond_type
            edge_one_hots.append(F.one_hot(batch.edge_attr[:, 1].long(), num_classes=6))   # stereo
            edge_one_hots.append(F.one_hot(batch.edge_attr[:, 2].long(), num_classes=2))   # is_conjugated
            
            edge_feats = torch.cat(edge_one_hots, dim=-1).float()  # [num_edges, 30]
            edge_attr = self.edge_proj(edge_feats)  # [num_edges, hidden]
        
        # GPS layers: message passing + attention
        for conv, norm in zip(self.convs, self.norms):
            h = conv(h, batch.edge_index, batch=batch.batch, edge_attr=edge_attr)
            h = norm(h)
        
        # Graph-level pooling: combine sum, mean, max
        h_sum = global_add_pool(h, batch.batch)    # [batch_size, hidden]
        h_mean = global_mean_pool(h, batch.batch)  # [batch_size, hidden]
        h_max = global_max_pool(h, batch.batch)    # [batch_size, hidden]
        
        g = torch.cat([h_sum, h_mean, h_max], dim=-1)  # [batch_size, hidden*3]
        g = self.proj(g)  # [batch_size, out_dim]
        g = F.normalize(g, dim=-1)  # L2 normalize for cosine similarity
        
        return g

# =========================================================
# Training and Evaluation
# =========================================================
def train_epoch(mol_enc, loader, optimizer, device):
    mol_enc.train()

    total_loss, total = 0.0, 0
    for graphs, text_emb in loader:
        graphs = graphs.to(device)
        text_emb = text_emb.to(device)

        mol_vec = mol_enc(graphs)
        txt_vec = F.normalize(text_emb, dim=-1)

        loss = F.mse_loss(mol_vec, txt_vec)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        bs = graphs.num_graphs
        total_loss += loss.item() * bs
        total += bs

    return total_loss / total


@torch.no_grad()
def eval_retrieval(data_path, emb_dict, mol_enc, device):
    ds = PreprocessedGraphDataset(data_path, emb_dict)
    dl = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collate_fn)

    all_mol, all_txt = [], []
    for graphs, text_emb in dl:
        graphs = graphs.to(device)
        text_emb = text_emb.to(device)
        all_mol.append(mol_enc(graphs))
        all_txt.append(F.normalize(text_emb, dim=-1))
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
    print("Yes it is")

    train_emb = load_id2emb(TRAIN_EMB_CSV)
    val_emb = load_id2emb(VAL_EMB_CSV) if os.path.exists(VAL_EMB_CSV) else None

    emb_dim = len(next(iter(train_emb.values())))

    if not os.path.exists(TRAIN_GRAPHS):
        print(f"Error: Preprocessed graphs not found at {TRAIN_GRAPHS}")
        print("Please run: python prepare_graph_data.py")
        return
    
    train_ds = PreprocessedGraphDataset(TRAIN_GRAPHS, train_emb)
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)

    mol_enc = MolGNN(out_dim=emb_dim).to(DEVICE)

    optimizer = torch.optim.Adam(mol_enc.parameters(), lr=LR)

    best_mrr = 0.0
    best_epoch = 0
    model_path = "model_checkpoint_GPS_4_layer.pt"

    for ep in range(EPOCHS):
        train_loss = train_epoch(mol_enc, train_dl, optimizer, DEVICE)
        if val_emb is not None and os.path.exists(VAL_GRAPHS):
            val_scores = eval_retrieval(VAL_GRAPHS, val_emb, mol_enc, DEVICE)
            current_mrr = val_scores['MRR']

            if current_mrr > best_mrr:
                best_mrr = current_mrr
                best_epoch = ep + 1
                torch.save(mol_enc.state_dict(), model_path)
                print(f"Epoch {ep+1}/{EPOCHS} - loss={train_loss*1000:.4f}% - val={val_scores} **BEST** (MRR: {best_mrr:.4f})")
            else:
                print(f"Epoch {ep+1}/{EPOCHS} - loss={train_loss*1000:.4f}% - val={val_scores}")
        else:
            val_scores = {}
            print(f"Epoch {ep+1}/{EPOCHS} - loss={train_loss*1000:.4f}% - val={val_scores}")
    
    #model_path = "model_checkpoint.pt"
    #torch.save(mol_enc.state_dict(), model_path)
    print(f"\nBest model from epoch {best_epoch} with MRR: {best_mrr:.4f}")
    print(f"\nModel saved to {model_path}")


if __name__ == "__main__":
    main()


