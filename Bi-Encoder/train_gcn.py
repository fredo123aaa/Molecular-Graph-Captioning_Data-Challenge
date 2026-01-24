import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from torch_geometric.data import Batch
from torch_geometric.nn import GINEConv, global_add_pool, global_max_pool, global_mean_pool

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
EPOCHS = 300
LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# =========================================================
# MODEL: GNN to encode graphs (GINE, with edge features)
# =========================================================

class MolGNN(nn.Module):
    def __init__(self, hidden=128, out_dim=256, layers=3, dropout = 0.1):
        super().__init__()
        
        # Calculate total one-hot dimensions from your x_map
        one_hot_dims = [
            len(x_map['atomic_num']),        # 119
            len(x_map['chirality']),         # 9  
            len(x_map['degree']),            # 11
            len(x_map['formal_charge']),     # 12
            len(x_map['num_hs']),            # 9
            len(x_map['num_radical_electrons']),  # 5
            len(x_map['hybridization']),     # 8
            len(x_map['is_aromatic']),       # 2
            len(x_map['is_in_ring'])         # 2
        ]
        total_one_hot = sum(one_hot_dims)  # 177
        
        #Edges

        edge_one_hot_dims = [
            len(e_map['bond_type']),     # 22
            len(e_map['stereo']),        # 6
            len(e_map['is_conjugated']), # 2
        ]
        total_edge_one_hot = sum(edge_one_hot_dims)  # 30
        
        # Project one-hot to hidden dimension
        self.node_proj = nn.Linear(total_one_hot, hidden)

        # For GINE, edge projection must match hidden dimension of nodes
        self.edge_proj = nn.Linear(total_edge_one_hot, hidden)
        
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        # CHANGED: Virtual Node Components
        self.virtual_node_embedding = nn.Embedding(1, hidden)
        self.mlp_virtual_node_list = nn.ModuleList()

        for i in range(layers):
            # GINE connected layer to process aggregated features
            mlp = nn.Sequential(
                nn.Linear(hidden, hidden*2),
                nn.BatchNorm1d(hidden*2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(hidden*2, hidden)
            )
            self.convs.append(GINEConv(mlp))
            self.batch_norms.append(nn.BatchNorm1d(hidden))
            
            # CHANGED: MLP to update Virtual Node (for all layers except the last)
            if i < layers - 1:
                self.mlp_virtual_node_list.append(
                    nn.Sequential(nn.Linear(hidden, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout))
                )

        self.pooling_dim = hidden*3
            
        self.proj = nn.Sequential(
            nn.Linear(self.pooling_dim, hidden*2),
            nn.BatchNorm1d(hidden*2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden*2, out_dim)
        )

        self.dropout = dropout
        
    def forward(self, batch: Batch):
        # batch.x should be shape [num_nodes, 9] with categorical indices
        # One-hot encode each feature
        one_hots = []
        
        # Atomic number (0-118)
        one_hots.append(F.one_hot(batch.x[:, 0].long(), num_classes=119))
        # Chirality (0-8)
        one_hots.append(F.one_hot(batch.x[:, 1].long(), num_classes=9))
        # Degree (0-10)
        one_hots.append(F.one_hot(batch.x[:, 2].long(), num_classes=11))
        # Formal charge (-5 to +6, shifted to 0-11)
        one_hots.append(F.one_hot(batch.x[:, 3].long(), num_classes=12))
        # Num Hs (0-8)
        one_hots.append(F.one_hot(batch.x[:, 4].long(), num_classes=9))
        # Num radical electrons (0-4)
        one_hots.append(F.one_hot(batch.x[:, 5].long(), num_classes=5))
        # Hybridization (0-7)
        one_hots.append(F.one_hot(batch.x[:, 6].long(), num_classes=8))
        # Is aromatic (0-1)
        one_hots.append(F.one_hot(batch.x[:, 7].long(), num_classes=2))
        # Is in ring (0-1)
        one_hots.append(F.one_hot(batch.x[:, 8].long(), num_classes=2))
        
        # Concatenate all one-hot vectors
        h = torch.cat(one_hots, dim=-1).float()  # [num_nodes, 177]
        h = self.node_proj(h)  # [num_nodes, hidden]
        
        # CHANGED: Initialize Virtual Node embedding [Batch_Size, Hidden]
        virtual_node_feat = self.virtual_node_embedding(torch.zeros(batch.num_graphs, dtype=torch.long, device=h.device))

        edge_attr = None
        if batch.edge_attr is not None:
            edge_one_hots = []
            # Edge features are [num_edges, 3] with categorical indices
            edge_one_hots.append(F.one_hot(batch.edge_attr[:, 0].long(), num_classes=22))  # bond_type
            edge_one_hots.append(F.one_hot(batch.edge_attr[:, 1].long(), num_classes=6))   # stereo
            edge_one_hots.append(F.one_hot(batch.edge_attr[:, 2].long(), num_classes=2))   # is_conjugated
            
            edge_feats = torch.cat(edge_one_hots, dim=-1).float()  # [num_edges, 30]
            edge_attr = self.edge_proj(edge_feats) # [num_edges, hidden]
            # GINE adds raw features to nodes
            # edge_weight = torch.sigmoid(edge_weight)
        # Rest stays the same
        for i, (conv,bn) in enumerate(zip(self.convs, self.batch_norms)):
            # CHANGED: Add Virtual Node embedding to nodes
            h = h + virtual_node_feat[batch.batch]

            # GINEConv takes edge_attr instead of edge_weight
            h_new = conv(h, batch.edge_index, edge_attr=edge_attr)
            h_new = bn(h_new)
            h_new = F.relu(h_new)
            h_new = F.dropout(h_new, p=self.dropout, training=self.training)
            
            # Residual connection (skip connection)
            h = h + h_new 

            # CHANGED: Update Virtual Node embedding (if not last layer)
            if i < len(self.convs) - 1:
                # Aggregate info from all nodes to update VN
                vn_agg = global_add_pool(h, batch.batch)
                # Residual connection for VN
                virtual_node_feat = virtual_node_feat + self.mlp_virtual_node_list[i](vn_agg)

        h_sum = global_add_pool(h, batch.batch)    # Sum: total contributions
        h_mean = global_mean_pool(h, batch.batch)  # Mean: average properties
        h_max = global_max_pool(h, batch.batch) 

        g = torch.cat([h_sum, h_mean, h_max], dim=-1)
        g = self.proj(g)
        g = F.normalize(g, dim=-1)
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
    model_path = "model_checkpoint_gin_3_layer.pt"

    for ep in range(EPOCHS):
        train_loss = train_epoch(mol_enc, train_dl, optimizer, DEVICE)
        if val_emb is not None and os.path.exists(VAL_GRAPHS):
            val_scores = eval_retrieval(VAL_GRAPHS, val_emb, mol_enc, DEVICE)
            current_mrr = val_scores['MRR']

            if current_mrr > best_mrr:
                best_mrr = current_mrr
                best_epoch = ep + 1
                torch.save(mol_enc.state_dict(), model_path)
                print(f"Epoch {ep+1}/{EPOCHS} - loss={train_loss:.4f} - val={val_scores} **BEST** (MRR: {best_mrr:.4f})")
            else:
                print(f"Epoch {ep+1}/{EPOCHS} - loss={train_loss:.4f} - val={val_scores}")
        else:
            val_scores = {}
            print(f"Epoch {ep+1}/{EPOCHS} - loss={train_loss:.4f} - val={val_scores}")
    
    #model_path = "model_checkpoint.pt"
    #torch.save(mol_enc.state_dict(), model_path)
    print(f"\nBest model from epoch {best_epoch} with MRR: {best_mrr:.4f}")
    print(f"\nModel saved to {model_path}")


if __name__ == "__main__":
    main()