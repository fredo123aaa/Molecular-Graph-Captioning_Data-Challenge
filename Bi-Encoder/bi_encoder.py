import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import DistilBertModel
from peft import get_peft_model, LoraConfig, TaskType

from train_gcn import MolGNN

# =========================================================
# 1. Text Encoder (encoder B)
# =========================================================
# I am using distilbert-base-uncased with QLoRA due to computational constraints 
class TextEncoder(nn.Module):
    def __init__(self, model_name='distilbert-base-uncased', out_dim=256, use_lora=True):
        super().__init__()
            
        # DistilBERT outputs 768 dim. We project to 256 to match the GNN.
        self.proj = nn.Linear(768, out_dim)
        
        self.bert = DistilBertModel.from_pretrained(model_name)
        if use_lora:
            config = LoraConfig(
                task_type=TaskType.FEATURE_EXTRACTION, 
                inference_mode=False, 
                target_modules=["q_lin", "v_lin"],
                r=8, # Lower rank than in the TP
                lora_alpha=32, # Lower alpha than in the TP
                lora_dropout=0.1, # Higer
                bias='none'
                
            )
            self.bert = get_peft_model(self.bert, config)
            self.bert.print_trainable_parameters() # Debug: Confirm it's working


    def forward(self, input_ids, attention_mask):
        # Pass through DistilBERT
        output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        
        # Extract [CLS] token (index 0) for sentence representation
        # Shape: [batch_size, 768] -> project
        cls_token = output.last_hidden_state[:, 0, :]
        x = self.proj(cls_token)
        return F.normalize(x, dim=-1)


# =========================================================
# 2. Dual Encoder Wrapper
# =========================================================
class DualEncoder(nn.Module):
    """
    Container that holds both encoders.
    """
    def __init__(self, gnn_hidden=128, out_dim=256, gnn_layers=5):
        super().__init__()
        
        # encoder A: GNN
        self.graph_encoder = MolGNN(hidden=gnn_hidden, out_dim=out_dim, layers=gnn_layers)
        
        # encoder B: Text encoder
        self.text_encoder = TextEncoder(out_dim=out_dim)

    def forward(self, batch_graph, batch_text_inputs):
        """
        Args:
            batch_graph: PyG Batch object
            batch_text_inputs: Dict containing 'input_ids' and 'attention_mask'
        """
        mol_vec = self.graph_encoder(batch_graph)
        
        input_ids = batch_text_inputs['input_ids']
        attention_mask = batch_text_inputs['attention_mask']
        
        if input_ids.device != mol_vec.device:
            input_ids = input_ids.to(mol_vec.device)
            attention_mask = attention_mask.to(mol_vec.device)
            
        text_vec = self.text_encoder(input_ids, attention_mask)
        
        return mol_vec, text_vec