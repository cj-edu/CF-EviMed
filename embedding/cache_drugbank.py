# -*- coding: utf-8 -*-
"""Cache frozen DrugBank name embeddings with a shared Qwen instruction.

Use --dataset mimic3 or mimic4, --model_name for a local model directory or
Hugging Face model ID, and --raw_drugbank_csv to override the mapping source.
The default mode encodes names only. The cache is keyed by DrugBank ID; the
training dataset aligns prototypes to its own label vocabulary.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pickle
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


DEFAULT_DRUGBANK_INSTRUCTION = (
    "Represent this medication for matching with patient clinical evidence, "
    "focusing on its therapeutic uses, pharmacological actions, and "
    "clinically relevant distinguishing properties."
)
DRUGBANK_ID_RE = re.compile(r"DB\d{5,}\Z")
CITATION_RE = re.compile(r"\[(?:[ALTF]\d+)(?:\s*[,;]\s*[ALTF]\d+)*\]")
TEXT_COLUMNS = [
    "drugbank_id", "name", "description", "cleaned_description",
    "has_description", "source_row_count", "prototype_text", "prototype_prompt",
]


@dataclass
class DrugBankPrototypeEmbeddingConfig:
    raw_drugbank_csv: str
    output_path: str
    model_name: str = "Qwen/Qwen3-Embedding-8B"
    max_length: int = 2048
    batch_size: int = 16
    device: str = "cuda:0"
    dtype: str = "auto"
    instruction: str = DEFAULT_DRUGBANK_INSTRUCTION
    text_mode: str = "name"
    target_drugbank_path: str = ""
    target_code_column: str = "drugbank_id"
    l2_normalize: bool = False
    output_npz_path: str = ""
    output_prompt_csv_path: str = ""
    dry_run: bool = False


def _clean_str(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text == r"\N" or text.lower() in {"", "null", "nan", "none"}:
        return ""
    return " ".join(text.split())


def _norm_code(value: Any) -> str:
    return _clean_str(value).upper()


def clean_description(text: str) -> str:
    # Some exports store literal backslash sequences instead of real newlines.
    for escaped in (r"\r\n", r"\n", r"\r", r"\t"):
        text = text.replace(escaped, " ")
    return " ".join(CITATION_RE.sub("", text).split())


def build_qwen_query(text: str, instruction: str) -> str:
    text, instruction = str(text).strip(), str(instruction).strip()
    return f"Instruct: {instruction}\nQuery:{text}" if instruction else text


def load_raw_drugbank(path: str) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Stream the joined CSV without collapsing duplicate column names."""
    drugs: Dict[str, Dict[str, Any]] = {}
    source_rows = 0
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, None)
        if not header:
            raise ValueError("DrugBank CSV is empty.")
        header = [col.strip().lower() for col in header]
        for field in ("drugbank_id", "name"):
            if header.count(field) != 1:
                raise ValueError(f"Expected exactly one {field!r} column: {header}")
        id_col, name_col = header.index("drugbank_id"), header.index("name")
        # Also handle a CSV re-exported by pandas with description.1, etc.
        description_cols = [
            i for i, col in enumerate(header)
            if re.fullmatch(r"description(?:\.\d+)?", col)
        ]
        drug_description_cols = [i for i in description_cols if i > name_col]
        if drug_description_cols:
            desc_col: Optional[int] = drug_description_cols[-1]
        elif len(description_cols) == 1 and "trial_id" not in header:
            desc_col = description_cols[0]
        elif description_cols:
            raise ValueError(
                "Cannot identify the drug description safely. Keep the drug "
                "description after name, or supply a drug-only CSV."
            )
        else:
            desc_col = None

        for record_number, row in enumerate(reader, start=2):
            if not row or not any(cell.strip() for cell in row):
                continue
            source_rows += 1
            if len(row) != len(header):
                raise ValueError(f"CSV record {record_number}: unexpected column count.")
            code = _norm_code(row[id_col])
            name = _clean_str(row[name_col])
            description = _clean_str(row[desc_col]) if desc_col is not None else ""
            if not DRUGBANK_ID_RE.fullmatch(code):
                raise ValueError(f"CSV record {record_number}: invalid DrugBank ID {code!r}.")
            if not name:
                raise ValueError(f"CSV record {record_number}: {code} has no canonical name.")
            if code in drugs:
                previous = drugs[code]
                for field, value in (("name", name), ("description", description)):
                    if previous[field] != value:
                        raise ValueError(
                            f"Conflicting {field} for {code} at CSV record "
                            f"{record_number}; fix the source before deduplication."
                        )
                previous["source_row_count"] += 1
            else:
                drugs[code] = {
                    "drugbank_id": code, "name": name, "description": description,
                    "source_row_count": 1,
                }
    if not drugs:
        raise ValueError("No drugs found in the input CSV.")
    stats = {
        "source_rows": source_rows,
        "unique_drugs": len(drugs),
        "duplicate_rows_removed": source_rows - len(drugs),
        "source_drugs_missing_description": sum(not r["description"] for r in drugs.values()),
        "drug_description_column_1based": desc_col + 1 if desc_col is not None else None,
    }
    return [drugs[code] for code in sorted(drugs)], stats


def _ordered_json_codes(data: Any) -> List[Any]:
    if isinstance(data, list):
        return data
    if not isinstance(data, dict) or not data:
        raise ValueError("Target JSON must be a nonempty list or index mapping.")
    if all(str(key).isdigit() for key in data):
        pairs = [(int(key), value) for key, value in data.items()]
    elif all(DRUGBANK_ID_RE.fullmatch(_norm_code(key)) for key in data):
        pairs = []
        for code, index in data.items():
            if isinstance(index, bool) or not (
                isinstance(index, int) or (isinstance(index, str) and index.isdigit())
            ):
                raise ValueError("DrugBank ID->index JSON requires integer indices.")
            pairs.append((int(index), code))
    else:
        raise ValueError("Target JSON must map index->DrugBank ID or DrugBank ID->index.")
    pairs.sort(key=lambda pair: pair[0])
    if [index for index, _ in pairs] != list(range(len(pairs))):
        raise ValueError("Target indices must be unique and contiguous, starting at 0.")
    return [code for _, code in pairs]


def load_target_drugbank_ids(path: str, code_column: str = "drugbank_id") -> List[str]:
    if not path:
        return []
    suffix = Path(path).suffix.lower()
    with open(path, "r", encoding="utf-8-sig", newline="") as handle:
        if suffix == ".json":
            values = _ordered_json_codes(json.load(handle))
        elif suffix == ".csv":
            rows = [row for row in csv.reader(handle) if row and any(c.strip() for c in row)]
            if not rows:
                raise ValueError("Target CSV is empty.")
            columns = [c.strip() for c in rows[0]]
            if code_column in columns:
                index, body = columns.index(code_column), rows[1:]
            elif len(columns) == 1 and DRUGBANK_ID_RE.fullmatch(_norm_code(columns[0])):
                index, body = 0, rows  # Headerless one-column ID list.
            else:
                raise ValueError(f"Target CSV has no {code_column!r} column: {columns}")
            if any(len(row) <= index for row in body):
                raise ValueError("Target CSV contains a short record.")
            values = [row[index] for row in body]
        else:
            values = [line.strip() for line in handle if line.strip() and not line.lstrip().startswith("#")]
    if not values:
        raise ValueError("The requested target vocabulary is empty.")
    codes: List[str] = []
    seen = set()
    for value in values:
        code = _norm_code(value)
        if not DRUGBANK_ID_RE.fullmatch(code):
            raise ValueError(f"Invalid target DrugBank ID: {value!r}.")
        if code in seen:
            raise ValueError(f"Duplicate target ID {code}; target labels must be unique.")
        codes.append(code)
        seen.add(code)
    return codes


def build_drugbank_records(
    cfg: DrugBankPrototypeEmbeddingConfig, raw_records: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    if cfg.text_mode not in {"name", "name_description"}:
        raise ValueError(f"Unsupported text_mode: {cfg.text_mode}")
    targets = load_target_drugbank_ids(cfg.target_drugbank_path, cfg.target_code_column)
    selected = raw_records
    if targets:
        lookup = {row["drugbank_id"]: row for row in raw_records}
        missing = [code for code in targets if code not in lookup]
        if missing:
            raise ValueError(f"{len(missing)} target drugs missing from source CSV: {missing[:20]}")
        selected = [lookup[code] for code in targets]
    records: List[Dict[str, Any]] = []
    for source in selected:
        row = dict(source)
        description = clean_description(row["description"])
        text = f"Drug name: {row['name']}"
        if cfg.text_mode == "name_description" and description:
            text += f"\nDrug description: {description}"
        row.update(
            cleaned_description=description, has_description=bool(description),
            prototype_text=text, prototype_prompt=build_qwen_query(text, cfg.instruction),
        )
        records.append(row)
    return records


def last_token_pool(last_hidden_states: Any, attention_mask: Any) -> Any:
    # Same pooling as cache_atc3.py; handles left-padded and unpadded batches.
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    import torch
    sequence_lengths = attention_mask.sum(dim=1) - 1
    return last_hidden_states[
        torch.arange(last_hidden_states.shape[0], device=last_hidden_states.device),
        sequence_lengths,
    ]


class QwenEmbeddingEncoder:
    def __init__(self, model_name: str, device: str = "cuda", dtype: str = "auto", max_length: int = 2048):
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            print("CUDA is unavailable; using CPU.", flush=True)
            self.device = torch.device("cpu")
        if dtype == "auto":
            torch_dtype = torch.float32
            if self.device.type == "cuda":
                torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
            if dtype not in dtype_map:
                raise ValueError(f"Unsupported dtype: {dtype}")
            torch_dtype = dtype_map[dtype]
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=True, padding_side="left",
        )
        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is None:
                raise ValueError("Tokenizer has neither a padding token nor an EOS token.")
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModel.from_pretrained(
            model_name, trust_remote_code=True, torch_dtype=torch_dtype,
        )
        self.model.to(self.device)
        self.model.eval()
        self.max_length = int(max_length)

    def encode(self, texts: List[str]) -> np.ndarray:
        batch = self.tokenizer(
            texts, padding=True, truncation=True, max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)
        with self.torch.inference_mode():
            outputs = self.model(**batch, use_cache=False)
            pooled = last_token_pool(outputs.last_hidden_state, batch["attention_mask"])
        return pooled.detach().cpu().float().numpy()


def _batched(texts: Sequence[str], size: int) -> Iterable[List[str]]:
    for start in range(0, len(texts), size):
        yield list(texts[start:start + size])


def encode_prompts(prompts: List[str], cfg: DrugBankPrototypeEmbeddingConfig) -> np.ndarray:
    try:
        from tqdm import tqdm
    except ImportError:
        def tqdm(iterable: Any, **kwargs: Any) -> Any:
            return iterable
    encoder = QwenEmbeddingEncoder(cfg.model_name, cfg.device, cfg.dtype, cfg.max_length)
    vectors = [
        encoder.encode(chunk)
        for chunk in tqdm(
            _batched(prompts, cfg.batch_size), total=math.ceil(len(prompts) / cfg.batch_size),
            desc="Encode DrugBank medication prototypes",
        )
    ]
    matrix = np.concatenate(vectors, axis=0).astype(np.float32)
    if cfg.l2_normalize:
        matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-12)
    return matrix


def _ensure_parent(path: str) -> None:
    Path(path).resolve().parent.mkdir(parents=True, exist_ok=True)


def build_embedding_cache(cfg: DrugBankPrototypeEmbeddingConfig) -> str:
    if cfg.batch_size < 1 or cfg.max_length < 1:
        raise ValueError("batch_size and max_length must be positive.")
    if cfg.dry_run and not cfg.output_prompt_csv_path:
        raise ValueError("dry_run requires output_prompt_csv_path.")
    outputs = [p for p in (cfg.output_path, cfg.output_npz_path, cfg.output_prompt_csv_path) if p]
    resolved = [Path(p).resolve() for p in outputs]
    inputs = {Path(p).resolve() for p in (cfg.raw_drugbank_csv, cfg.target_drugbank_path) if p}
    if len(set(resolved)) != len(resolved) or inputs.intersection(resolved):
        raise ValueError("Output paths must be distinct and must not overwrite input files.")
    raw_records, stats = load_raw_drugbank(cfg.raw_drugbank_csv)
    records = build_drugbank_records(cfg, raw_records)
    stats.update(
        num_selected_drugs=len(records),
        selected_drugs_missing_description=sum(not row["has_description"] for row in records),
        text_mode=cfg.text_mode,
        label_order="target_file" if cfg.target_drugbank_path else "sorted_drugbank_id",
    )
    print(json.dumps({"source_csv": cfg.raw_drugbank_csv, **stats}, indent=2, ensure_ascii=False), flush=True)

    # Export the actual encoder inputs before model loading for inspection.
    if cfg.output_prompt_csv_path:
        _ensure_parent(cfg.output_prompt_csv_path)
        with open(cfg.output_prompt_csv_path, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=TEXT_COLUMNS)
            writer.writeheader()
            writer.writerows(records)
    if cfg.dry_run:
        print(f"Dry run complete. Texts saved to: {cfg.output_prompt_csv_path}", flush=True)
        return cfg.output_prompt_csv_path

    matrix = np.asarray(encode_prompts([row["prototype_prompt"] for row in records], cfg), dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != len(records) or matrix.shape[1] == 0:
        raise ValueError(f"Embedding matrix shape does not match drugs: {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise ValueError("Embedding matrix contains NaN or infinite values.")
    codes = [row["drugbank_id"] for row in records]
    entries = {
        code: {**records[index], "prototype_embedding": matrix[index]}
        for index, code in enumerate(codes)
    }
    try:
        import dill as serializer
    except ImportError:
        serializer = pickle
    payload = {
        "config": asdict(cfg), "source_raw_drugbank_csv": cfg.raw_drugbank_csv,
        "source_stats": stats, "label_type": "drugbank_id",
        "embed_dim": int(matrix.shape[1]), "num_drugs": len(codes),
        "drugbank_ids": codes, "drugbank_id_to_index": {code: i for i, code in enumerate(codes)},
        "prototype_matrix": matrix, "entries": entries, "serialization": serializer.__name__,
    }
    _ensure_parent(cfg.output_path)
    # Avoid leaving a partially written embedding cache if saving is interrupted.
    fd, temporary = tempfile.mkstemp(prefix=".drugbank_cache_", dir=str(Path(cfg.output_path).resolve().parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            serializer.dump(payload, handle, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(temporary, cfg.output_path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    if cfg.output_npz_path:
        _ensure_parent(cfg.output_npz_path)
        with open(cfg.output_npz_path, "wb") as handle:
            np.savez_compressed(handle, drugbank_ids=np.asarray(codes, dtype=str), prototype_matrix=matrix)
    print(json.dumps({
        "saved_to": cfg.output_path, "npz": cfg.output_npz_path,
        "prompt_csv": cfg.output_prompt_csv_path, "num_drugs": len(codes),
        "embed_dim": int(matrix.shape[1]), "model_name": cfg.model_name,
        "text_mode": cfg.text_mode, "serialization": serializer.__name__,
    }, indent=2, ensure_ascii=False), flush=True)
    return cfg.output_path


def parse_args(argv: Optional[Sequence[str]] = None) -> DrugBankPrototypeEmbeddingConfig:
    repo_root = Path(__file__).resolve().parent.parent

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=("mimic3", "mimic4"), default="mimic3")
    parser.add_argument("--data_dir", default=None, help="Optional directory for prototype outputs.")
    parser.add_argument("--raw_drugbank_csv", default=None, help="Joined DrugBank CSV with canonical name and description.")
    parser.add_argument("--output_path", default=None, help="Output embedding cache path.")
    parser.add_argument("--model_name", default=DrugBankPrototypeEmbeddingConfig.model_name)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--instruction", default=DEFAULT_DRUGBANK_INSTRUCTION)
    parser.add_argument("--text_mode", choices=["name_description", "name"], default="name")
    parser.add_argument("--target_drugbank_path", default="", help="CSV/TXT/JSON target IDs in label order.")
    parser.add_argument("--target_code_column", default="drugbank_id")
    parser.add_argument("--l2_normalize", action="store_true")
    parser.add_argument("--output_npz_path", default="")
    parser.add_argument("--output_prompt_csv_path", default="")
    parser.add_argument("--dry_run", action="store_true")
    args = vars(parser.parse_args(argv))
    dataset_root = repo_root / "data" / args.pop("dataset")
    data_dir = Path(args.pop("data_dir") or (dataset_root / "cache")).expanduser().resolve()
    args["raw_drugbank_csv"] = args["raw_drugbank_csv"] or str(dataset_root / "mapping" / "drugbank_drugs_info.csv")
    args["output_path"] = args["output_path"] or str(data_dir / ("drugbank.dill" if args["text_mode"] == "name" else "drugbank_with_description.dill"))
    
    # Name-only runs use separate defaults so an ablation does not replace the main cache.
    suffix = "_name" if args["text_mode"] == "name" else ""
    args["output_prompt_csv_path"] = args["output_prompt_csv_path"] or str(data_dir / f"drugbank_prototypes{suffix}.csv")
    return DrugBankPrototypeEmbeddingConfig(**args)


def main() -> None:
    build_embedding_cache(parse_args())


if __name__ == "__main__":
    main()
