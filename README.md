# Molecule-Text Retrieval

Graph neural network for molecular graph and text description retrieval.

## Installation

```bash
pip install -r requirements.txt
```

## Data Setup

Place your preprocessed graph data files in the `data/` directory:
- `train_graphs.pkl`
- `validation_graphs.pkl`
- `test_graphs.pkl`

## Usage

Run the following scripts in order:

### 1. Inspect Graph Data

Check the structure and contents of your graph files:

```bash
python inspect_graph_data.py
```

### 2. Generate Description Embeddings

Create BERT embeddings for molecular descriptions:

```bash
python generate_description_embeddings.py
```

This generates:
- `data/train_embeddings.csv`
- `data/validation_embeddings.csv`

### 3. Train GCN Model

Train the graph neural network:

```bash
python train_gcn.py
```

This creates `model_checkpoint.pt`.

### 4. Run Retrieval

Retrieve descriptions for test molecules:

```bash
python retrieval_answer.py
```

This generates `test_retrieved_descriptions.csv` with retrieved descriptions for each test molecule.

## Output

- `model_checkpoint.pt`: Trained GCN model
- `test_retrieved_descriptions.csv`: Retrieved descriptions for test set


## Checkpoint correction and current workflows

The root baseline is a GINE molecular encoder aligned to precomputed text embeddings. Training and inference now share `model_checkpoint_gine.pt`; both accept `--checkpoint PATH`. New checkpoints contain hidden width, output width, layer count and dropout alongside weights, and inference rebuilds that exact architecture. Legacy plain-weight checkpoints must be re-exported with their original architecture using `save_checkpoint` or retrained; inference does not silently guess. Without validation inputs, training saves the final epoch and does not claim a best validation score.

From the repository root: `python prepare_graph_data.py`, `python train_gcn.py --checkpoint model_checkpoint_gine.pt`, then `python retrieval_answer.py --checkpoint model_checkpoint_gine.pt`. The existing data preparation requires the challenge inputs, not synthetic replacements. `data/` must ultimately contain `train_graphs.pkl`, `validation_graphs.pkl`, `test_graphs.pkl`, `train_embeddings.csv`, and (for validation selection) `validation_embeddings.csv`. Preserve the organizer-provided split and ID alignment. Only unpickle trusted challenge files. The organizer's dataset/license and redistribution rights must be recorded before publishing data.

The separate experimental dual-encoder implementation is under `Bi-Encoder/`, with its own configuration and relative paths: change into that directory, inspect the constants at the top of `train_biencoder.py` and `generate_submission.py`, then run those scripts. It is a separate checkpoint protocol; do not pass its weights to the root GINE inference script. PEFT is now explicitly listed as a dependency. GPU training/model downloads and a baseline-versus-dual-encoder MRR/Recall@K table remain to be reproduced; no new metric is claimed.

Check the architecture-aware checkpoint round trip and tiny synthetic graph inference with `python -m pytest -q`. This test uses real GINE forward passes but no challenge data or downloaded weights.

The tested Python 3.12 CPU-check package versions are recorded in `requirements-checks.txt`. This is separate from the full notebook/training dependency environment.
