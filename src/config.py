"""Shared data paths and factual training configuration for CF-EviMed."""
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASETS = ("mimic3", "mimic4")
DATASET = "mimic3"

def dataset_root(dataset):
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset}")
    return PROJECT_DIR / "data" / dataset

def data_paths(root):
    root = Path(root).expanduser().resolve()
    return {
        "jsonl": root / "processed" / "visits.jsonl",
        "cache": root / "cache" / "clinical.dill",
        "prototype": root / "cache" / "drugbank.dill",
        "split": root / "processed" / "split_patient.pkl",
    }

def factual_output(dataset, seed):
    return PROJECT_DIR / "outputs" / dataset / f"factual_s{seed}"

def counterfactual_output(dataset, seed):
    return PROJECT_DIR / "outputs" / dataset / f"counterfactual_s{seed}"

# Training configuration shared by both datasets.
SEED = 1203
DEVICE = 0                 # visible CUDA index; e.g. CUDA_VISIBLE_DEVICES=4 -> DEVICE=0
EPOCHS = 100
PATIENCE = 10
BATCH_SIZE = 64
NUM_WORKERS = 0
PIN_MEMORY = True

VIEW_DIM = 512
SET_LAYERS = 2
NHEAD = 4
DROPOUT = 0.2
FREEZE_MED_PROTO = True

ALIGNMENT_LR = 6e-6
TASK_LR = 5e-5
WEIGHT_DECAY = 1e-2
GRAD_CLIP = 5.0

THRESHOLD = 0.35  # fixed; do not tune on test
LOG_EVERY = 1
