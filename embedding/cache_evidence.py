# -*- coding: utf-8 -*-
"""Build six text-view embeddings and individual diagnosis/procedure embeddings.

The serialized payload is keyed by hadm_id under ``entries``. Each entry stores:
  * bg/chronic/acute/exam/med0/safety_embedding: float32 arrays of shape (dim,).
  * current_d_embeddings: float32 array of shape (number of diagnoses, dim).
  * current_p_embeddings: float32 array of shape (number of procedures, dim).

The rows of each entity matrix align exactly with current_{d,p}_codes,
current_{d,p}_descs, and current_{d,p}_prompts. Empty entity sets have shape
(0, dim); no pooled D/P, DP, or combined background embeddings are generated.
Identical entity prompts are encoded once and reused across admissions.

Use --devices 0,1,3 (or cuda:0,cuda:1,cuda:3) for multi-GPU encoding.
Each GPU runs one model replica in its own spawned process. --batch_size is
the per-GPU batch size. GPU indices refer to devices visible to this process
(after CUDA_VISIBLE_DEVICES, if set). --device remains the single-device option.
Embedding forwards disable KV caching and use SDPA. If a GPU batch runs out of
memory, it is retried in smaller sub-batches, preserving text order and the
configured max_length. A single-example OOM is reported explicitly.

Input entity fields are current.diag_codes/diag_descs and
current.proc_codes/proc_descs. Descriptions may be parallel lists or code-keyed
mappings. Missing descriptions fall back to the original code and are marked
False in current_{d,p}_desc_mask. A nonempty parallel description list must
have exactly as many elements as its code list to prevent silent misalignment.
"""
from __future__ import annotations

import argparse
import gc
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List

try:
    import dill as _serializer
except ImportError:  # fallback for lightweight environments
    import pickle as _serializer
import numpy as np
import torch
from torch import Tensor
from tqdm import tqdm


DEFAULT_BG_INSTRUCTION = (
    "Represent the patient's baseline background before the current hospitalization. "
    "Focus on demographics, social history, family history, lifestyle risk, and "
    "long-term background factors. Do not infer current diagnoses, procedures, or "
    "inpatient treatments."
)

DEFAULT_CHRONIC_INSTRUCTION = (
    "Represent the patient's chronic disease burden before the current hospitalization. "
    "Focus on past medical history, chronic comorbidities, prior diseases, and "
    "long-term medical conditions that may influence current diagnoses, procedures, "
    "and medication needs."
)

DEFAULT_ACUTE_INSTRUCTION = (
    "Represent the patient's acute presentation at admission. Focus on chief complaint, "
    "history of present illness, symptom progression, acute clinical problems, and "
    "disease severity before inpatient treatment."
)

DEFAULT_EXAM_INSTRUCTION = (
    "Represent the patient's admission physical examination and physiological severity. "
    "Focus on vital signs, cardiopulmonary status, neurological findings, organ-system "
    "examination, and objective severity markers available at admission."
)

DEFAULT_MED0_INSTRUCTION = (
    "Represent the patient's medication history before admission. Focus on chronic "
    "medications, maintenance therapy, prior drug exposure, and treatment continuation "
    "signals that may influence current medication recommendation."
)

DEFAULT_SAFETY_INSTRUCTION = (
    "Represent the patient's medication safety constraints before current treatment. "
    "Focus on allergies, contraindications, and drug classes that should be avoided "
    "or used cautiously."
)

DEFAULT_D_INSTRUCTION = (
    "Represent the clinical meaning of this single diagnosis code description."
)

DEFAULT_P_INSTRUCTION = (
    "Represent the clinical meaning of this single procedure code description."
)

TEXT_VIEWS = ("bg", "chronic", "acute", "exam", "med0", "safety")


@dataclass
class CacheConfig:
    jsonl_path: str
    output_path: str
    model_name: str = "Qwen/Qwen3-Embedding-8B"
    max_length: int = 8192
    batch_size: int = 16
    device: str = "cuda:0"
    devices: str = ""  # comma-separated visible GPU indices; overrides device
    dtype: str = "bfloat16"  # auto|bfloat16|float16|float32
    bg_instruction: str = DEFAULT_BG_INSTRUCTION
    chronic_instruction: str = DEFAULT_CHRONIC_INSTRUCTION
    acute_instruction: str = DEFAULT_ACUTE_INSTRUCTION
    exam_instruction: str = DEFAULT_EXAM_INSTRUCTION
    med0_instruction: str = DEFAULT_MED0_INSTRUCTION
    safety_instruction: str = DEFAULT_SAFETY_INSTRUCTION
    d_instruction: str = DEFAULT_D_INSTRUCTION
    p_instruction: str = DEFAULT_P_INSTRUCTION
    limit: int = 0

  
def _first_nonempty_str(*values: Any) -> str:
    for v in values:
        if v is None:
            continue
        s = str(v).strip()
        if s:
            return s
    return ""


def _format_kv_block(title: str, d: Dict[str, Any]) -> List[str]:
    lines: List[str] = []
    items = [(str(k), d[k]) for k in d.keys() if d[k] not in [None, "", [], {}]]
    if not items:
        return lines
    lines.append(f"[{title}]")
    for k, v in items:
        if isinstance(v, (list, tuple)):
            val = "; ".join(str(x).strip() for x in v if x not in [None, ""])
        else:
            val = str(v).strip()
        if val:
            lines.append(f"{k}: {val}")
    return lines


def _section_or_missing(text: str, section_name: str) -> str:
    text = str(text).strip()
    if text:
        return text
    return f"[No {section_name} information available]"


def build_qwen_query(text: str, instruction: str) -> str:
    text = str(text).strip()
    instruction = str(instruction).strip()
    if not instruction:
        return text
    return f"Instruct: {instruction}\nQuery:{text}"


def build_role_prompt(text: str, instruction: str, section_name: str) -> str:
    return build_qwen_query(_section_or_missing(text, section_name), instruction)


def last_token_pool(last_hidden_states: Tensor, attention_mask: Tensor) -> Tensor:
    left_padding = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[
        torch.arange(batch_size, device=last_hidden_states.device),
        sequence_lengths,
    ]


def build_bg_text(rec: Dict[str, Any]) -> str:
    """S_bg = demo + social_history + family_history."""
    lines: List[str] = []
    demo = rec.get("demo", {}) or {}
    bg_text = rec.get("bg_text", {}) or {}
    lines.extend(_format_kv_block("Demographics", demo))
    lines.extend(
        _format_kv_block(
            "Background History",
            {
                "social_history": _first_nonempty_str(bg_text.get("social_history")),
                "family_history": _first_nonempty_str(bg_text.get("family_history")),
            },
        )
    )
    return "\n".join(lines).strip()


def build_chronic_text(rec: Dict[str, Any]) -> str:
    """S_chronic = past medical history only."""
    bg_text = rec.get("bg_text", {}) or {}
    pmh = _first_nonempty_str(bg_text.get("past_medical_history"))
    return "\n".join(_format_kv_block("Past Medical History", {"past_medical_history": pmh})).strip()


def build_acute_text(rec: Dict[str, Any]) -> str:
    """S_acute = chief complaint + history of present illness."""
    bg_text = rec.get("bg_text", {}) or {}
    lines = _format_kv_block(
        "Acute Presentation",
        {
            "chief_complaint": _first_nonempty_str(bg_text.get("chief_complaint")),
            "history_of_present_illness": _first_nonempty_str(bg_text.get("history_of_present_illness")),
        },
    )
    return "\n".join(lines).strip()


def build_exam_text(rec: Dict[str, Any]) -> str:
    """S_exam = admission physical examination.

    bg_meta is intentionally not inserted into the embedding prompt. It is stored
    as metadata and should be used for filtering or confidence weighting outside
    the Qwen embedding itself.
    """
    bg_text = rec.get("bg_text", {}) or {}
    exam = _first_nonempty_str(bg_text.get("physical_exam"))
    return "\n".join(_format_kv_block("Admission Physical Examination", {"physical_exam": exam})).strip()


def build_med0_text(rec: Dict[str, Any]) -> str:
    """S_med0 = medications on admission / prior medication exposure."""
    aux_text = rec.get("aux_text", {}) or {}
    meds = _first_nonempty_str(aux_text.get("medications_on_admission"))
    return "\n".join(_format_kv_block("Medications On Admission", {"medications_on_admission": meds})).strip()


def build_safety_text(rec: Dict[str, Any]) -> str:
    """S_safety = allergies / medication safety constraints."""
    bg_text = rec.get("bg_text", {}) or {}
    allergies = _first_nonempty_str(bg_text.get("allergies"))
    return "\n".join(_format_kv_block("Medication Safety Constraints", {"allergies": allergies})).strip()


def _as_list(values: Any) -> List[Any]:
    if values is None:
        return []
    if isinstance(values, np.ndarray):
        values = values.tolist()
    return list(values) if isinstance(values, (list, tuple)) else [values]


def build_entity_inputs(
    codes: Any,
    descs: Any,
    instruction: str,
    entity_type: str,
) -> Dict[str, Any]:
    """Preserve every code position while encoding each description separately."""
    code_values = _as_list(codes)
    descriptions = [] if isinstance(descs, dict) else _as_list(descs)
    if descriptions and len(descriptions) != len(code_values):
        raise ValueError(
            f"{entity_type}: {len(code_values)} codes but {len(descriptions)} "
            "descriptions; parallel lists must have equal length."
        )
    if not code_values and isinstance(descs, dict) and descs:
        raise ValueError(f"{entity_type}: descriptions provided without codes.")
    result: Dict[str, Any] = {"codes": [], "descs": [], "prompts": [], "desc_mask": []}
    for i, value in enumerate(code_values):
        code = "" if value is None else str(value).strip()
        if not code:
            raise ValueError(f"{entity_type}: empty code at index {i}.")
        raw_desc = descs.get(code) if isinstance(descs, dict) else (
            descriptions[i] if descriptions else None
        )
        description = _first_nonempty_str(raw_desc)
        result["codes"].append(code)
        result["descs"].append(description or code)
        result["prompts"].append(build_qwen_query(description or code, instruction))
        result["desc_mask"].append(bool(description))
    return result


class QwenEmbeddingEncoder:
    def __init__(self, model_name: str, device: str = "cuda", dtype: str = "auto", max_length: int = 8192):
        from transformers import AutoModel, AutoTokenizer

        model_name = resolve_model_source(model_name)
        local_files_only = Path(model_name).is_dir()
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            padding_side="left",
            local_files_only=local_files_only,
        )
        torch_dtype = None
        if dtype == "float16":
            torch_dtype = torch.float16
        elif dtype == "bfloat16":
            torch_dtype = torch.bfloat16
        elif dtype == "float32":
            torch_dtype = torch.float32
        elif dtype == "auto":
            torch_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        else:
            raise ValueError(f"Unsupported dtype: {dtype}")

        self.model = AutoModel.from_pretrained(
            model_name, trust_remote_code=True, dtype=torch_dtype,
            attn_implementation="sdpa",
            local_files_only=local_files_only,
        )
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.model.to(self.device)
        self.model.eval()
        self.model.config.use_cache = False
        self.max_length = int(max_length)

    @torch.no_grad()
    def encode(self, texts: List[str]) -> np.ndarray:
        if not texts:
            raise ValueError("Cannot encode an empty batch.")
        try:
            return self._encode_once(texts)
        except torch.OutOfMemoryError as exc:
            if self.device.type != "cuda":
                raise
            oom_message = str(exc)

        # Leave the except block before retrying: the exception traceback can
        # otherwise retain the failed forward's CUDA tensors.
        gc.collect()
        torch.cuda.empty_cache()
        if len(texts) == 1:
            raise RuntimeError(
                f"A single text still exceeds memory on {self.device} "
                f"with max_length={self.max_length}. Free other GPU allocations "
                "or explicitly lower --max_length (which may truncate text). "
                f"Original CUDA error: {oom_message}"
            )
        middle = len(texts) // 2
        print(
            f"[OOM retry] {self.device}: split batch {len(texts)} into "
            f"{middle}+{len(texts) - middle}; max_length remains {self.max_length}",
            flush=True,
        )
        left = self.encode(texts[:middle])
        right = self.encode(texts[middle:])
        return np.concatenate([left, right], axis=0)

    def _encode_once(self, texts: List[str]) -> np.ndarray:
        batch = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        batch = batch.to(self.device)
        outputs = self.model(
            **batch,
            use_cache=False,
            output_hidden_states=False,
            output_attentions=False,
            return_dict=True,
        )
        pooled = last_token_pool(outputs.last_hidden_state, batch["attention_mask"])
        return pooled.detach().cpu().float().numpy()


def resolve_model_source(model_name: str) -> str:
    """Resolve local paths in the parent process before any GPU workers start."""
    value = str(model_name).strip()
    if not value:
        raise ValueError("model_name is empty; specify a model directory or Hugging Face model ID.")
    expanded = os.path.expandvars(os.path.expanduser(value))
    path = Path(expanded)
    looks_local = (
        path.is_absolute() or value.startswith((".", "~", "$"))
        or expanded.count("/") > 1
    )
    if path.exists():
        if not path.is_dir():
            raise ValueError(f"Model path is a file, not a directory: {path}")
        path = path.resolve()
        if not (path / "config.json").is_file():
            candidates = sorted(str(p.parent) for p in path.glob("*/config.json"))
            hint = "\nModel subdirectories: " + ", ".join(candidates) if candidates else ""
            raise ValueError(
                f"Model directory has no readable config.json: {path}. "
                "Set --model_name to the actual model directory containing config.json, "
                f"tokenizer files, and model weights.{hint}"
            )
        return str(path)
    if looks_local:
        raise FileNotFoundError(
            f"Local model directory does not exist or cannot be accessed: {expanded}. "
            "Check spelling, capitalization, permissions, and symbolic links. "
            "Set --model_name to an existing model directory; "
            "an absolute path cannot be used as a Hugging Face repository ID."
        )
    # Keep model IDs such as Qwen/Qwen3-Embedding-8B usable for Hub loading.
    return value


def resolve_repo_root(script_path: Path) -> Path:
    return script_path.resolve().parent.parent


def resolve_devices(cfg: CacheConfig) -> List[str]:
    """Validate explicit devices instead of silently moving GPU workers to CPU."""
    explicit = bool(cfg.devices.strip())
    raw = cfg.devices if explicit else cfg.device
    parts = [part.strip() for part in raw.split(",")]
    if not all(parts):
        raise ValueError("Device list contains an empty item; use --devices 0,1.")
    devices: List[str] = []
    for value in parts:
        if value.isdigit():
            value = f"cuda:{int(value)}"
        elif value == "cuda":
            value = "cuda:0"
        if value != "cpu":
            if not value.startswith("cuda:") or not value[5:].isdigit():
                raise ValueError(f"Unsupported device {value!r}; use cpu or cuda:N.")
            value = f"cuda:{int(value[5:])}"
        devices.append(value)
    if len(set(devices)) != len(devices):
        raise ValueError("Each GPU may appear only once in --devices.")
    if "cpu" in devices and len(devices) > 1:
        raise ValueError("Do not mix CPU and GPU devices or start multiple CPU workers.")
    if devices == ["cpu"]:
        return devices
    if not torch.cuda.is_available():
        if not explicit and len(devices) == 1:
            return ["cpu"]
        raise ValueError("CUDA is unavailable, but --devices requested GPUs.")
    count = torch.cuda.device_count()
    for device in devices:
        if int(device.split(":")[1]) >= count:
            raise ValueError(
                f"{device} is unavailable; {count} CUDA device(s) are visible. "
                "Indices are relative to CUDA_VISIBLE_DEVICES when it is set."
            )
    return devices


_worker_encoder: Any = None


def _init_encoding_worker(model_name: str, device: str, dtype: str, max_length: int) -> None:
    """CUDA models are created only inside spawned workers, never forked."""
    global _worker_encoder
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    torch.set_num_threads(1)
    torch.cuda.set_device(device)
    _worker_encoder = QwenEmbeddingEncoder(model_name, device, dtype, max_length)


def _encode_in_worker(texts: List[str]) -> np.ndarray:
    if _worker_encoder is None:
        raise RuntimeError("Embedding worker was not initialized.")
    return _worker_encoder.encode(texts)


class MultiGPUEmbeddingEncoder:
    """Persistent independent replicas with bounded batches and ordered results."""

    def __init__(self, cfg: CacheConfig, devices: List[str]):
        self.devices = devices
        self.batch_size = cfg.batch_size
        self.num_workers = len(devices)
        self.executors: List[ProcessPoolExecutor] = []
        try:
            for device in devices:
                self.executors.append(ProcessPoolExecutor(
                    max_workers=1,
                    mp_context=mp.get_context("spawn"),
                    initializer=_init_encoding_worker,
                    initargs=(cfg.model_name, device, cfg.dtype, cfg.max_length),
                ))
        except BaseException:
            self.close()
            raise

    def encode(self, texts: List[str]) -> np.ndarray:
        # One wave contains at most one per-GPU batch per selected device.
        if not texts or len(texts) > self.batch_size * self.num_workers:
            raise ValueError("Invalid multi-GPU encoding wave size.")
        futures = []
        for i, chunk in enumerate(_batched(texts, self.batch_size)):
            futures.append(self.executors[i].submit(_encode_in_worker, chunk))
        outputs = []
        for i, future in enumerate(futures):
            try:
                outputs.append(future.result())
            except Exception as exc:
                raise RuntimeError(f"Embedding worker on {self.devices[i]} failed: {exc}") from exc
        return np.concatenate(outputs, axis=0)

    def close(self) -> None:
        for executor in self.executors:
            executor.shutdown(wait=True, cancel_futures=True)
        self.executors.clear()


def read_jsonl(path: str, limit: int = 0) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit > 0 and i >= limit:
                break
            line = line.strip()
            if not line:
                continue
            out.append(json.loads(line))
    return out


def _batched(xs: List[str], n: int) -> Iterable[List[str]]:
    for i in range(0, len(xs), n):
        yield xs[i : i + n]


def _encode_prompt_list(
    encoder: Any,
    prompts: List[str],
    batch_size: int,
    desc: str,
    fallback_dim: int,
) -> np.ndarray:
    if not prompts:
        return np.zeros((0, fallback_dim), dtype=np.float32)
    vecs: List[np.ndarray] = []
    wave_size = batch_size * getattr(encoder, "num_workers", 1)
    num_waves = (len(prompts) + wave_size - 1) // wave_size
    for chunk in tqdm(_batched(prompts, wave_size), total=num_waves, desc=desc):
        vecs.append(encoder.encode(chunk))
    return np.concatenate(vecs, axis=0)


def _has_content(text: str) -> bool:
    text = str(text).strip()
    return bool(text) and not text.startswith("[No ")


def build_cache(cfg: CacheConfig) -> str:
    if cfg.batch_size < 1:
        raise ValueError("batch_size must be positive.")
    cfg.model_name = resolve_model_source(cfg.model_name)
    print(f"Model source: {cfg.model_name}", flush=True)
    rows = read_jsonl(cfg.jsonl_path, limit=cfg.limit)
    if not rows:
        raise ValueError("Input JSONL contains no records; no cache was written.")

    text_builders = {
        "bg": build_bg_text,
        "chronic": build_chronic_text,
        "acute": build_acute_text,
        "exam": build_exam_text,
        "med0": build_med0_text,
        "safety": build_safety_text,
    }
    section_names = {
        "bg": "background",
        "chronic": "past medical history",
        "acute": "acute presentation",
        "exam": "physical examination",
        "med0": "medications on admission",
        "safety": "allergy or safety constraint",
    }
    view_prompts: Dict[str, List[str]] = {view: [] for view in TEXT_VIEWS}
    entity_prompts: List[str] = []
    prompt_indices: Dict[str, int] = {}
    entity_indices: Dict[str, Dict[str, List[int]]] = {}
    entries: Dict[str, Dict[str, Any]] = {}

    for rec in tqdm(rows, desc="Prepare six views and individual codes"):
        raw_hadm_id = rec.get("hadm_id")
        hadm_id = "" if raw_hadm_id is None else str(raw_hadm_id).strip()
        if not hadm_id:
            raise ValueError("Encountered empty hadm_id in input record.")
        if hadm_id in entries:
            raise ValueError(f"Duplicate hadm_id detected in input rows: {hadm_id}")

        bg_meta = rec.get("bg_meta", {}) or {}
        entry: Dict[str, Any] = {
            "patient_id": str(rec.get("patient_id", "")),
            "visit_index": int(rec.get("visit_index", -1)),
            "chartdate": str(rec.get("chartdate", "")),
            "field_masks": {},
            "bg_quality": str(bg_meta.get("bg_quality", "")),
            "physical_exam_role": str(bg_meta.get("physical_exam_role", "")),
            "medications_source_section": str(bg_meta.get("medications_source_section", "")),
        }
        for view in TEXT_VIEWS:
            content = text_builders[view](rec)
            prompt = build_role_prompt(
                content, getattr(cfg, f"{view}_instruction"), section_names[view]
            )
            view_prompts[view].append(prompt)
            entry[f"{view}_prompt"] = prompt
            entry["field_masks"][f"has_{view}"] = _has_content(content)
        for name in ("hpi", "pmh", "allergies", "chief_complaint"):
            entry["field_masks"][f"has_{name}"] = bool(bg_meta.get(f"has_{name}", False))

        current = rec.get("current", {}) or {}
        entity_indices[hadm_id] = {}
        for role, prefix in (("d", "diag"), ("p", "proc")):
            try:
                entities = build_entity_inputs(
                    current.get(f"{prefix}_codes", []),
                    current.get(f"{prefix}_descs", []),
                    getattr(cfg, f"{role}_instruction"),
                    prefix,
                )
            except ValueError as exc:
                raise ValueError(f"hadm_id={hadm_id}: {exc}") from exc
            for name in ("codes", "descs", "prompts"):
                entry[f"current_{role}_{name}"] = entities[name]
            entry[f"current_{role}_desc_mask"] = np.asarray(entities["desc_mask"], dtype=bool)
            entry["field_masks"][f"has_current_{role}"] = bool(entities["codes"])
            indices: List[int] = []
            for prompt in entities["prompts"]:
                if prompt not in prompt_indices:
                    prompt_indices[prompt] = len(entity_prompts)
                    entity_prompts.append(prompt)
                indices.append(prompt_indices[prompt])
            entity_indices[hadm_id][role] = indices
        entries[hadm_id] = entry

    # Validate entity alignment before loading the embedding model.
    devices = resolve_devices(cfg)
    print(f"Encoding on {', '.join(devices)}; per-device batch_size={cfg.batch_size}", flush=True)
    encoder = (
        MultiGPUEmbeddingEncoder(cfg, devices) if len(devices) > 1 else
        QwenEmbeddingEncoder(
            cfg.model_name, device=devices[0], dtype=cfg.dtype, max_length=cfg.max_length
        )
    )
    embed_dim = 1
    try:
        for view in TEXT_VIEWS:
            vectors = _encode_prompt_list(
                encoder, view_prompts[view], cfg.batch_size, f"Encode {view}", embed_dim
            )
            embed_dim = int(vectors.shape[1])
            for i, entry in enumerate(entries.values()):
                entry[f"{view}_embedding"] = vectors[i]

        entity_vectors = _encode_prompt_list(
            encoder, entity_prompts, cfg.batch_size, "Encode unique individual codes", embed_dim
        )
    finally:
        if isinstance(encoder, MultiGPUEmbeddingEncoder):
            encoder.close()
    for hadm_id, entry in entries.items():
        for role in ("d", "p"):
            indices = np.asarray(entity_indices[hadm_id][role], dtype=np.int64)
            entry[f"current_{role}_embeddings"] = entity_vectors[indices]

    payload = {
        "config": asdict(cfg),
        "schema_version": "six_text_views_individual_codes_v1",
        "embed_dim": embed_dim,
        "encoding_devices": devices,
        "admission_state_embedding_keys": [f"{view}_embedding" for view in TEXT_VIEWS],
        "current_evidence_embedding_keys": ["current_d_embeddings", "current_p_embeddings"],
        "num_unique_entity_prompts": len(entity_prompts),
        "entries": entries,
    }
    os.makedirs(os.path.dirname(os.path.abspath(cfg.output_path)), exist_ok=True)
    with open(cfg.output_path, "wb") as f:
        _serializer.dump(payload, f)
    return cfg.output_path


def parse_args() -> CacheConfig:
    current_dir = Path(__file__).resolve()
    repo_root = resolve_repo_root(current_dir)
    qwen = CacheConfig.model_name

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=("mimic3", "mimic4"), default="mimic3")
    parser.add_argument("--jsonl_path", type=str, default=None)
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--model_name", type=str, default=str(qwen))
    parser.add_argument("--max_length", type=int, default=CacheConfig.max_length)
    parser.add_argument("--batch_size", type=int, default=CacheConfig.batch_size,
                        help="Batch size per GPU (or per CPU batch).")
    parser.add_argument("--device", type=str, default=CacheConfig.device,
                        help="Single-device option; overridden by --devices.")
    parser.add_argument("--devices", "--gpu_ids", type=str, default=CacheConfig.devices,
                        help="Selected visible GPU indices, e.g. 0,1,3 or cuda:0,cuda:1.")
    parser.add_argument("--dtype", type=str, default=CacheConfig.dtype)
    parser.add_argument("--bg_instruction", type=str, default=CacheConfig.bg_instruction)
    parser.add_argument("--chronic_instruction", type=str, default=CacheConfig.chronic_instruction)
    parser.add_argument("--acute_instruction", type=str, default=CacheConfig.acute_instruction)
    parser.add_argument("--exam_instruction", type=str, default=CacheConfig.exam_instruction)
    parser.add_argument("--med0_instruction", type=str, default=CacheConfig.med0_instruction)
    parser.add_argument("--safety_instruction", type=str, default=CacheConfig.safety_instruction)
    parser.add_argument("--d_instruction", type=str, default=CacheConfig.d_instruction)
    parser.add_argument("--p_instruction", type=str, default=CacheConfig.p_instruction)
    parser.add_argument("--limit", type=int, default=CacheConfig.limit)
    args = parser.parse_args()
    dataset_root = repo_root / "data" / args.dataset
    args.jsonl_path = args.jsonl_path or str(dataset_root / "processed" / "visits.jsonl")
    args.output_path = args.output_path or str(dataset_root / "cache" / "clinical.dill")
    del args.dataset
    return CacheConfig(**vars(args))


def main() -> None:
    cfg = parse_args()
    out = build_cache(cfg)
    print(json.dumps({"saved_to": out, "model_name": cfg.model_name}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
