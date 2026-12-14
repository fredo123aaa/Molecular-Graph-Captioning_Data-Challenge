"""Architecture-aware checkpoint contract shared by training and inference."""
from pathlib import Path
import torch

DEFAULT_CHECKPOINT = 'model_checkpoint_gine.pt'


def save_checkpoint(path, model, model_config):
    torch.save({'format_version': 1, 'model_config': dict(model_config), 'state_dict': model.state_dict()}, path)


def load_checkpoint(path, model_factory, device='cpu'):
    if not Path(path).is_file():
        raise FileNotFoundError(f'Missing {path}. Run train_gcn.py first, or pass --checkpoint PATH.')
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get('format_version') != 1:
        raise ValueError('Legacy checkpoint lacks architecture metadata. Retrain with train_gcn.py or explicitly re-export with save_checkpoint and the exact original model_config.')
    config = checkpoint.get('model_config')
    if not isinstance(config, dict) or set(config) != {'hidden', 'out_dim', 'layers', 'dropout'}:
        raise ValueError('Checkpoint model_config must contain hidden, out_dim, layers and dropout')
    model = model_factory(**config).to(device)
    model.load_state_dict(checkpoint['state_dict'], strict=True)
    model.eval()
    return model
