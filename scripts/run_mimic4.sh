#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PYTHON="${PYTHON:-python}"
MODEL_NAME="${MODEL_NAME:-Qwen/Qwen3-Embedding-8B}"
"$PYTHON" preprocessing/mimic4/extract_notes.py
"$PYTHON" preprocessing/mimic4/process_data.py
"$PYTHON" embedding/cache_evidence.py --dataset mimic4 --model_name "$MODEL_NAME" --device cuda:0 --devices "${EMBED_DEVICES:-}"
"$PYTHON" embedding/cache_drugbank.py --dataset mimic4 --model_name "$MODEL_NAME" --text_mode name
"$PYTHON" src/train_factual.py --dataset mimic4 --mode train
"$PYTHON" src/train_counterfactual.py --dataset mimic4 --mode train --experiment B
