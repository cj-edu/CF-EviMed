#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON="${PYTHON:-python}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-Embedding-8B}"
"$PYTHON" preprocessing/mimic3/extract_notes.py
"$PYTHON" preprocessing/mimic3/process_data.py
"$PYTHON" embedding/cache_evidence.py --dataset mimic3 --model_name "$MODEL_NAME" --device cuda:0 --devices "${EMBED_DEVICES:-}"
"$PYTHON" embedding/cache_drugbank.py --dataset mimic3 --model_name "$MODEL_NAME" --text_mode name
"$PYTHON" src/train_factual.py --dataset mimic3 --mode train
"$PYTHON" src/train_counterfactual.py --dataset mimic3 --mode train --experiment B
