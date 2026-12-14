import pytest
import torch
from torch_geometric.data import Data, Batch
from train_gcn import MolGNN
from checkpoint_utils import save_checkpoint, load_checkpoint


def test_real_gine_checkpoint_roundtrip_on_synthetic_molecules(tmp_path):
    config = dict(hidden=16, out_dim=8, layers=2, dropout=.1)
    model = MolGNN(**config).eval()
    graph = Data(x=torch.zeros(3, 9, dtype=torch.long), edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]]), edge_attr=torch.zeros(4, 3, dtype=torch.long))
    batch = Batch.from_data_list([graph, graph])
    with torch.no_grad():
        expected = model(batch)
    path = tmp_path / 'checkpoint.pt'
    save_checkpoint(path, model, config)
    loaded = load_checkpoint(path, MolGNN)
    with torch.no_grad():
        actual = loaded(batch)
    assert actual.shape == (2, 8)
    torch.testing.assert_close(expected, actual)
    assert torch.isfinite(actual).all()


def test_legacy_weights_fail_with_migration_instruction(tmp_path):
    path = tmp_path / 'legacy.pt'
    torch.save({'old_weights': torch.ones(2)}, path)
    with pytest.raises(ValueError, match='Legacy checkpoint'):
        load_checkpoint(path, MolGNN)
