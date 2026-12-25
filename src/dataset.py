# -*- coding: utf-8 -*-
"""Visit-level CF-EviMed evidence dataset: six text views and individual d/p codes.

Strict source availability, code-order, split and label alignment are preserved.
The dataset supplies evidence and medication labels; labels are never passed to the Gate.
"""
from __future__ import annotations

import json
import os
import pickle
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

try:
    import dill  # type: ignore
except Exception:  # pragma: no cover
    dill = None


ROLE_KEYS = (
    "bg_embedding",
    "chronic_embedding",
    "acute_embedding",
    "exam_embedding",
    "med0_embedding",
    "safety_embedding",
    "current_d_embeddings",
    "current_p_embeddings",
)

ROLE_BATCH_KEY = {
    "bg_embedding": "bg_embed",
    "chronic_embedding": "chronic_embed",
    "acute_embedding": "acute_embed",
    "exam_embedding": "exam_embed",
    "med0_embedding": "med0_embed",
    "safety_embedding": "safety_embed",
    "current_d_embeddings": "d_embed",
    "current_p_embeddings": "p_embed",
}

TEXT_VIEW_NAMES = ("bg", "chronic", "acute", "exam", "med0", "safety")

VIEW_NAMES = ("bg", "chronic", "acute", "exam", "med0", "safety", "d", "p")


def read_source_view_mask(
    row: Mapping[str, Any], *, require: bool = True,
) -> Tuple[np.ndarray, bool, bool]:
    """Read source availability, independently of med0 identity mapping.

    Return canonical-order mask, legacy-fallback flag, med0 correction flag.
    Missing metadata is an error for the masked experiment. Explicitly disabling
    masking permits legacy JSONL with an all-observed fallback. Embedding zeros
    and current medication targets never determine source availability.
    """
    raw = row.get("view_mask")
    if raw is None:
        if require:
            raise ValueError(
                "Aligned JSONL has no view_mask; the final CF-EviMed model requires the latest "
                "preprocessing output with explicit source-availability metadata."
            )
        return np.ones(len(VIEW_NAMES), dtype=np.bool_), True, False
    order = row.get("view_order")
    if not isinstance(order, (list, tuple)) or len(order) != len(VIEW_NAMES):
        raise ValueError("view_order must name all eight views when view_mask is present")
    if len(set(order)) != len(order) or set(order) != set(VIEW_NAMES):
        raise ValueError(f"Invalid view_order: {order}")
    values = np.asarray(raw)
    if values.shape != (len(VIEW_NAMES),) or values.dtype.kind not in "biuf":
        raise ValueError("view_mask must be a numeric/bool vector of length eight")
    if not np.isin(values, [0, 1]).all():
        raise ValueError("view_mask must contain only 0 or 1")
    by_name = dict(zip(order, values.astype(np.bool_)))
    availability = row.get("view_availability")
    if availability is not None:
        if not isinstance(availability, Mapping) or set(availability) != set(VIEW_NAMES):
            raise ValueError("view_availability must contain exactly the eight view names")
        if any(not isinstance(availability[n], (bool, int)) or availability[n] not in (0, 1)
               or bool(availability[n]) != bool(by_name[n]) for n in VIEW_NAMES):
            raise ValueError("view_mask and view_availability disagree")
    mask = np.asarray([by_name[n] for n in VIEW_NAMES], dtype=np.bool_)

    # v1 preprocessing recognizes bare 'unknown', but missed these full-field
    # formulations in the supplied audit. Correct only unequivocal unknown
    # statements; 'unknown dose' alongside a named medication stays observed.
    aux = row.get("aux_text", {}) or {}
    text = aux.get("medications_on_admission") if isinstance(aux, Mapping) else None
    if isinstance(text, str):
        normalized = re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()
        normalized = re.sub(
            r"^(?:medications? on admission|home medications?|medications?)\s*:\s*",
            "", normalized,
        ).strip(" .;:")
        unknown_only = bool(re.fullmatch(
            r"(?:unknown|not (?:available|documented|recorded)|unavailable)"
            r"(?: (?:at (?:the )?time of admission|at admission|on admission))?"
            r"|(?:the patient |patient )?(?:was |is )?unable to "
            r"(?:confirm|provide|recall) (?:his |her |their )?(?:home )?medications?",
            normalized,
        ))
        if unknown_only and mask[VIEW_NAMES.index("med0")]:
            mask[VIEW_NAMES.index("med0")] = False
            return mask, False, True
    return mask, False, False


def load_pickle(path: str) -> Any:
    """Load pickle/dill files without making dill a hard requirement."""
    with open(path, "rb") as f:
        if dill is not None:
            try:
                return dill.load(f)
            except Exception:
                f.seek(0)
        return pickle.load(f)


def _normalize_embed(value: Any, l2_normalize: bool) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        raise ValueError("Encountered an empty embedding.")
    if not np.isfinite(arr).all():
        raise ValueError("Embedding contains NaN/Inf.")
    if l2_normalize:
        norm = float(np.linalg.norm(arr))
        if norm > 0.0:
            arr = arr / norm
    return arr.astype(np.float32, copy=False)


def _extract_embedding(value: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    if isinstance(value, Mapping):
        for key in (
            "prototype_embedding",
            "embedding",
            "drug_embedding",
            "vector",
            "value",
        ):
            if key in value:
                return np.asarray(value[key], dtype=np.float32).reshape(-1)
        return None
    try:
        return np.asarray(value, dtype=np.float32).reshape(-1)
    except Exception:
        return None


def load_cache_entries(
    path: str,
) -> Dict[str, Dict[str, Any]]:
    obj = load_pickle(path)
    raw = obj.get("entries", obj) if isinstance(obj, Mapping) else obj
    if not isinstance(raw, Mapping):
        raise ValueError(f"Embedding cache must be a mapping, got {type(raw)}")
    out: Dict[str, Dict[str, Any]] = {}
    for raw_key, raw_entry in raw.items():
        if not isinstance(raw_entry, Mapping):
            continue
        key = str(raw_key).strip()
        out[key] = dict(raw_entry)
    return out


@dataclass
class EvidenceSample:
    embeds: Dict[str, np.ndarray]
    y_med: List[int]
    pid: int
    t: int
    hadm_id: int
    view_mask: np.ndarray
    d_codes: List[str]
    p_codes: List[str]
    d_descs: List[str]
    p_descs: List[str]


class EvidenceDataset(Dataset):
    def __init__(self, jsonl_path: str, cache_path: str, *,
                 l2_normalize_embed: bool = True, strict_cache: bool = True,
                 require_view_mask: bool = True):
        super().__init__()
        cache = load_cache_entries(cache_path)
        self.samples: List[EvidenceSample] = []
        self.role_dims: Dict[str, int] = {}
        self.med_id_to_drugbank: Dict[int, str] = {}
        self.med_id_to_name: Dict[int, str] = {}
        self.drugbank_to_med_id: Dict[str, int] = {}
        self.view_available_counts = {v: 0 for v in VIEW_NAMES}
        self.med0_unknown_text_correction_count = 0
        self.view_mask_legacy_fallback_count = 0
        missing_cache = 0
        missing_embeddings = 0
        seen = set()
        with open(jsonl_path, encoding='utf-8') as stream:
            for lineno, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                task = row.get('task_meta') or {}
                current = row.get('current') or {}
                pid = int(task['patient_index'])
                hadm_id = int(row['hadm_id'])
                t = int(row.get('visit_index', 0))
                visit_key = (pid, hadm_id)
                if visit_key in seen:
                    raise ValueError(f'Duplicate visit at line {lineno}: {visit_key}')
                seen.add(visit_key)
                view_mask, fallback, med0_fixed = read_source_view_mask(
                    row, require=require_view_mask)
                self.view_mask_legacy_fallback_count += int(fallback)
                self.med0_unknown_text_correction_count += int(med0_fixed)
                mids = [int(v) for v in (current.get('med_ids') or [])]
                dbids = [str(v).strip() for v in (current.get('med_codes') or [])]
                names = [str(v).strip() for v in (current.get('med_names') or [])]
                if not(len(mids) == len(dbids) == len(names)):
                    raise ValueError(f'Med label/code/name mismatch at hadm_id={hadm_id}')
                for mid, dbid, name in zip(mids, dbids, names):
                    if mid in self.med_id_to_drugbank and self.med_id_to_drugbank[mid] != dbid:
                        raise ValueError(f'Conflicting DrugBank ID for med_id={mid}')
                    if dbid in self.drugbank_to_med_id and self.drugbank_to_med_id[dbid] != mid:
                        raise ValueError(f'Conflicting med_id for DrugBank ID {dbid}')
                    self.med_id_to_drugbank[mid] = dbid
                    self.drugbank_to_med_id[dbid] = mid
                    if name:
                        self.med_id_to_name.setdefault(mid, name)
                entry = cache.get(str(hadm_id))
                if entry is None:
                    missing_cache += 1
                    continue
                embeds = {}
                missing = []
                for role in ROLE_KEYS:
                    raw = entry.get(role)
                    if raw is None:
                        missing.append(role)
                        continue
                    if role in ('current_d_embeddings','current_p_embeddings'):
                        arr = np.asarray(raw, dtype=np.float32)
                        if arr.ndim != 2 or arr.shape[1] <= 0:
                            raise ValueError(f'{role} is not [num_codes,D] at hadm_id={hadm_id}')
                        if not np.isfinite(arr).all():
                            raise ValueError(f'{role} nonfinite at hadm_id={hadm_id}')
                        if l2_normalize_embed:
                            arr = arr / np.clip(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12, None)
                        dim = arr.shape[1]
                    else:
                        arr = _normalize_embed(raw, bool(l2_normalize_embed))
                        dim = arr.shape[0]
                    previous = self.role_dims.setdefault(role, int(dim))
                    if previous != dim:
                        raise ValueError(f'Inconsistent dimension {role} at hadm_id={hadm_id}')
                    embeds[role] = arr.astype(np.float32, copy=False)
                if missing:
                    missing_embeddings += 1
                    continue
                # Check each vector's correspondence to the source's diagnosis/procedure.
                meta = {}
                for code_type, source_field in (('d', 'diag_codes'), ('p','proc_codes')):
                    src_codes = [str(v).strip() for v in (current.get(source_field) or [])]
                    saved_codes = entry.get(f'current_{code_type}_codes')
                    saved_descs = entry.get(f'current_{code_type}_descs')
                    if saved_codes is None or saved_descs is None:
                        raise ValueError(f'No code metadata at hadm_id={hadm_id}; rebuild cache')
                    if ([str(v).strip() for v in saved_codes] != src_codes or
                        len(saved_descs) != len(src_codes) or
                        embeds[f'current_{code_type}_embeddings'].shape[0] != len(src_codes)):
                        raise ValueError(f'Code/embedding order mismatch at hadm_id={hadm_id}')
                    meta[f'{code_type}_codes'] = src_codes
                    meta[f'{code_type}_descs'] = [str(v) for v in saved_descs]
                self.samples.append(EvidenceSample(embeds, list(dict.fromkeys(mids)),
                                                 pid, t, hadm_id, view_mask, **meta))
                for v, available in zip(VIEW_NAMES, view_mask):
                    self.view_available_counts[v] += int(available)
        if strict_cache and (missing_cache or missing_embeddings):
            raise ValueError(f'Incomplete embedding cache: missing visits={missing_cache}, missing role embeddings={missing_embeddings}')
        if not self.samples:
            raise ValueError('No usable samples')
        self.num_med = max(self.med_id_to_drugbank) + 1
        if set(self.med_id_to_drugbank) != set(range(self.num_med)):
            raise ValueError('Medication IDs are not contiguous')
        self.num_patients = len({s.pid for s in self.samples})
        for name in VIEW_NAMES:
            key = f'{name}_embedding' if name in TEXT_VIEW_NAMES else f'current_{name}_embeddings'
            setattr(self, f'{name}_dim', self.role_dims[key])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index: int):
        row = self.samples[int(index)]
        labels = np.zeros(self.num_med, dtype=np.float32)
        if row.y_med:
            labels[np.asarray(row.y_med, dtype=np.int64)] = 1
        out = {ROLE_BATCH_KEY[role]: torch.from_numpy(row.embeds[role]) for role in ROLE_KEYS}
        out.update(y=torch.from_numpy(labels), view_mask=torch.from_numpy(row.view_mask.copy()),
                   pid=row.pid, t=row.t, hadm_id=row.hadm_id,
                   d_codes=list(row.d_codes), p_codes=list(row.p_codes),
                   d_descs=list(row.d_descs), p_descs=list(row.p_descs))
        return out


def load_drugbank_prototypes(
    path: str,
    med_id_to_drugbank: Mapping[int, str],
    *,
    l2_normalize: bool = True,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Load a semantic prototype cache keyed by DrugBank ID.

    Supported cache layout (recommended):
        {"entries": {"DB00001": {"prototype_embedding": np.ndarray, ...}, ...}}
    Values may also be raw vectors.  A plain [M,D] .npy matrix is supported as a
    convenience, but keyed caches are safer because they validate DrugBank order.
    """
    if path.lower().endswith(".npy"):
        matrix = np.asarray(np.load(path), dtype=np.float32)
        num_med = len(med_id_to_drugbank)
        if matrix.ndim != 2 or matrix.shape[0] != num_med:
            raise ValueError(
                f"Prototype .npy must be [num_med,D]=[{num_med},D], got {matrix.shape}"
            )
        if l2_normalize:
            norms = np.linalg.norm(matrix, axis=1, keepdims=True)
            matrix = matrix / np.clip(norms, 1e-12, None)
        return matrix.astype(np.float32), {
            "format": "npy_matrix",
            "num_med": int(num_med),
            "proto_dim": int(matrix.shape[1]),
            "alignment": "assumed_med_id_row_order",
        }

    obj = load_pickle(path)
    raw = obj.get("entries", obj) if isinstance(obj, Mapping) else obj
    if not isinstance(raw, Mapping):
        raise ValueError(f"DrugBank prototype cache must be a mapping, got {type(raw)}")

    vectors: List[np.ndarray] = []
    missing: List[str] = []
    dim: Optional[int] = None
    for med_id in range(len(med_id_to_drugbank)):
        dbid = med_id_to_drugbank[med_id]
        value = raw.get(dbid)
        if value is None:
            value = raw.get(str(med_id))
        arr = _extract_embedding(value)
        if arr is None or arr.size == 0:
            missing.append(dbid)
            continue
        arr = _normalize_embed(arr, l2_normalize)
        if dim is None:
            dim = int(arr.shape[0])
        elif dim != int(arr.shape[0]):
            raise ValueError(
                f"DrugBank prototype dimension mismatch for {dbid}: {arr.shape[0]} vs {dim}"
            )
        vectors.append(arr)

    if missing:
        raise ValueError(
            f"Missing semantic prototypes for {len(missing)} DrugBank labels: {missing[:20]}"
        )
    matrix = np.stack(vectors, axis=0).astype(np.float32)
    return matrix, {
        "format": "keyed_drugbank_cache",
        "num_med": int(matrix.shape[0]),
        "proto_dim": int(matrix.shape[1]),
        "missing": 0,
        "alignment": "DrugBank_ID_to_current_med_id",
    }


def collate_evidence_graph(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Pad each code family independently; actual entities and padding stay distinct."""
    if not batch:
        raise ValueError("Cannot collate an empty batch.")
    out: Dict[str, Any] = {}
    for key in [f"{view}_embed" for view in TEXT_VIEW_NAMES] + ["y", "view_mask"]:
        out[key] = torch.stack([item[key] for item in batch], dim=0)
    for role in ("d", "p"):
        matrices = [item[f"{role}_embed"] for item in batch]
        dim = int(matrices[0].shape[1])
        max_count = max(1, max(int(matrix.shape[0]) for matrix in matrices))
        padded = matrices[0].new_zeros((len(batch), max_count, dim))
        mask = torch.zeros((len(batch), max_count), dtype=torch.bool)
        for i, matrix in enumerate(matrices):
            if matrix.ndim != 2 or matrix.shape[1] != dim:
                raise ValueError(f"Inconsistent {role} entity matrix shape in minibatch")
            count = int(matrix.shape[0])
            padded[i, :count] = matrix
            mask[i, :count] = True
        out[f"{role}_embed"] = padded
        out[f"{role}_mask"] = mask
    for key in ("pid", "t", "hadm_id"):
        out[key] = torch.tensor([int(item[key]) for item in batch], dtype=torch.long)
    for key in ("d_codes", "p_codes", "d_descs", "p_descs"):
        out[key] = [list(item[key]) for item in batch]
    return out


__all__ = ["EvidenceDataset", "EvidenceSample", "ROLE_KEYS", "VIEW_NAMES", "TEXT_VIEW_NAMES",
           "collate_evidence_graph", "load_drugbank_prototypes", "load_pickle"]
