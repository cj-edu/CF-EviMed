"""Prepare MIMIC-IV for CF-EviMed.

Build the DrugBank medication vocabulary, handle versioned ICD codes,
align admissions with extracted note evidence, create source masks, and
save disjoint patient splits and DDI adjacency. Preserve supplementary
temporal and mapping metadata without changing static medication labels.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

try:
    import dill
except ImportError:  # fallback for minimal environments; pickle is enough for this script
    import pickle as dill

import numpy as np
import pandas as pd


Key = Tuple[str, str]

# 与 FLAME 公开 process.py 保持一致。
ADVERSE_DDI_TYPES: Set[int] = {112, 73, 41, 29, 23, 63, 98, 95, 111}
SYNERGISTIC_DDI_TYPE = 9
#暂时未启用扩展ddi
EXTRA_EXPLICIT_ADVERSE_TYPES = {
    0, 6, 8, 13, 15, 17, 21, 27, 30, 34,
    45, 50, 52, 53, 55, 56, 57, 58, 70, 74,
    78, 82, 83, 87, 92, 94, 96, 97, 99, 100,
    102, 106, 107, 108, 113
}

EXPANDED_ADVERSE_TYPES = (
    ADVERSE_DDI_TYPES
    | EXTRA_EXPLICIT_ADVERSE_TYPES
)

# -----------------------------------------------------------------------------
# 通用 I/O / ID 工具
# -----------------------------------------------------------------------------

def normalize_id(value: Any) -> str:
    if value is None or value is pd.NA:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value).strip()


def as_int_or_str(value: Any) -> Any:
    """输出 JSON 时，纯数字 ID 尽量写成 int；其他情况保留字符串。"""
    s = normalize_id(value)
    return int(s) if s.isdigit() else s


def to_list(values: Any) -> List[Any]:
    """把 numpy/pandas extension array/普通序列统一转为 Python list。

    V3 中 pandas StringArray 没被识别，可能把一整个 diagnosis array 当成一个 token。
    V5 显式支持 pandas ExtensionArray，避免 vocabulary 膨胀。
    """
    if values is None:
        return []
    if isinstance(values, np.ndarray):
        return values.tolist()
    if isinstance(values, pd.api.extensions.ExtensionArray):
        return values.tolist()
    if isinstance(values, (list, tuple)):
        return list(values)
    return [values]


def code_list(values: Any) -> List[str]:
    out: List[str] = []
    for value in to_list(values):
        s = normalize_id(value)
        if s:
            out.append(s)
    return out


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def dump_pickle(obj: Any, path: Path) -> None:
    ensure_parent(path)
    with path.open("wb") as f:
        dill.dump(obj, f)


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    ensure_parent(path)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def log_progress(message: str) -> None:
    print(message, flush=True)


def write_jsonl(
    rows: Sequence[Dict[str, Any]],
    path: Path,
    *,
    progress_label: Optional[str] = None,
    progress_every: int = 10000,
) -> None:
    """Write JSONL incrementally and optionally report progress."""
    ensure_parent(path)
    started = time.perf_counter()
    total = len(rows) if hasattr(rows, "__len__") else None
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for count, row in enumerate(rows, start=1):
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            if progress_label and progress_every > 0 and count % progress_every == 0:
                total_text = f"/{total:,}" if total is not None else ""
                log_progress(
                    f"    {progress_label}: {count:,}{total_text} rows written "
                    f"(elapsed={time.perf_counter() - started:.1f}s)"
                )
    if progress_label:
        total_text = f"/{total:,}" if total is not None else ""
        log_progress(
            f"    {progress_label}: completed {count:,}{total_text} rows "
            f"(elapsed={time.perf_counter() - started:.1f}s)"
        )




def read_csv_upper(path: Path, dtype: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    """Read CSV with case-insensitive dtype column mapping, then uppercase column names."""
    actual_header = pd.read_csv(path, nrows=0)
    actual_by_upper = {str(c).strip().upper(): c for c in actual_header.columns}
    dtype_actual = {}
    for key, value in (dtype or {}).items():
        actual = actual_by_upper.get(str(key).strip().upper())
        if actual is not None:
            dtype_actual[actual] = value
    df = pd.read_csv(path, dtype=dtype_actual or None, low_memory=False)
    df.columns = [str(c).strip().upper() for c in df.columns]
    return df


# -----------------------------------------------------------------------------
# 1. FLAME-compatible DrugBank medication preprocessing + STARTTIME lineage
# -----------------------------------------------------------------------------

def normalize_ndc(value: Any) -> str:
    if value is None or value is pd.NA:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    s = str(value).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s


def load_prescriptions_master(med_file: Path) -> pd.DataFrame:
    """读取 MIMIC-IV prescriptions，并保留可追溯的原始医嘱信息。

    静态 DrugBank 标签仍严格沿用 MIMIC-III V5：MAIN、有效 NDC、
    (SUBJECT_ID,HADM_ID,DRUG,NDC) 去重、NDC[:-2] 映射。

    MIMIC-IV 特有的 POE_ID/POE_SEQ/PHARMACY_ID/STOPTIME 只用于来源追踪
    和时间质量审计，不参与静态标签、Top-K 或患者 cohort 的筛选。
    """
    header = pd.read_csv(med_file, nrows=0)
    actual = {str(c).strip().lstrip("\ufeff").lower(): c for c in header.columns}
    required = {"subject_id", "hadm_id", "drug_type", "drug", "ndc"}
    missing = required - set(actual)
    if missing:
        raise ValueError(f"MIMIC-IV prescriptions.csv missing columns: {sorted(missing)}")

    # STARTTIME/STOPTIME 是标准 MIMIC-IV 字段，但允许 STARTTIME 列缺失，
    # 使静态标签仍可生成；此时所有药物的时间监督自然被 mask。
    selected = [
        "subject_id", "hadm_id", "pharmacy_id", "poe_id", "poe_seq",
        "order_provider_id", "starttime", "stoptime", "drug_type", "drug",
        "ndc", "formulary_drug_cd", "gsn", "prod_strength", "route",
    ]
    present = [name for name in selected if name in actual]
    dtype_names = {
        "pharmacy_id", "poe_id", "poe_seq", "order_provider_id", "ndc",
        "formulary_drug_cd", "gsn", "drug_type", "drug", "prod_strength", "route",
    }
    dtype = {actual[name]: "string" for name in present if name in dtype_names}
    usecols = [actual[name] for name in present]
    med = pd.read_csv(
        med_file, usecols=usecols, dtype=dtype or None,
        low_memory=False, keep_default_na=True,
    )
    med.columns = [str(c).strip().upper() for c in med.columns]

    # 为与 MIMIC-III V5 的 ROW_ID lineage 接口兼容，生成文件内稳定行序号。
    # POE_ID + POE_SEQ 是 MIMIC-IV 原生医嘱标识，优先用于跨输出回溯。
    med.insert(0, "ROW_ID", np.arange(len(med), dtype=np.int64))
    for col in [
        "PHARMACY_ID", "POE_ID", "POE_SEQ", "ORDER_PROVIDER_ID",
        "STARTTIME", "STOPTIME", "FORMULARY_DRUG_CD", "GSN",
        "PROD_STRENGTH", "ROUTE",
    ]:
        if col not in med.columns:
            med[col] = pd.NA

    for col in ["DRUG_TYPE", "DRUG", "PHARMACY_ID", "POE_ID", "POE_SEQ", "ORDER_PROVIDER_ID",
                "FORMULARY_DRUG_CD", "GSN", "PROD_STRENGTH", "ROUTE"]:
        med[col] = med[col].astype("string").str.strip()
    med["DRUG_TYPE"] = med["DRUG_TYPE"].str.upper()
    med["NDC"] = med["NDC"].map(normalize_ndc).astype("string")
    med["STARTTIME"] = pd.to_datetime(med["STARTTIME"], errors="coerce")
    med["STOPTIME"] = pd.to_datetime(med["STOPTIME"], errors="coerce")

    # 生成可读的原生医嘱键。字段缺失时保留空键，不伪造 POE 标识；ROW_ID 始终可回溯。
    poe_ok = med["POE_ID"].notna() & med["POE_ID"].ne("") & med["POE_SEQ"].notna() & med["POE_SEQ"].ne("")
    med["SOURCE_ORDER_KEY"] = pd.Series(pd.NA, index=med.index, dtype="string")
    med.loc[poe_ok, "SOURCE_ORDER_KEY"] = (
        med.loc[poe_ok, "SUBJECT_ID"].map(normalize_id).astype("string") + "::"
        + med.loc[poe_ok, "HADM_ID"].map(normalize_id).astype("string") + "::"
        + med.loc[poe_ok, "POE_ID"].astype(str) + "::"
        + med.loc[poe_ok, "POE_SEQ"].astype(str)
    )

    med["STOPTIME_BEFORE_STARTTIME"] = (
        med["STARTTIME"].notna() & med["STOPTIME"].notna()
        & (med["STOPTIME"] < med["STARTTIME"])
    )
    return med.reset_index(drop=True)


def med_process_flame_static(master: pd.DataFrame) -> pd.DataFrame:
    """MIMIC-III V5 static branch: MAIN -> SUBJECT/HADM/DRUG/NDC -> clean/deduplicate.

    STARTTIME is deliberately excluded from static labels, top-K counts and cohort.
    """
    med = master[master["DRUG_TYPE"].astype(str).str.upper() == "MAIN"].copy()
    med = med[["SUBJECT_ID", "HADM_ID", "DRUG", "NDC"]].copy()
    med["NDC"] = med["NDC"].map(normalize_ndc)
    med = med[~med["NDC"].astype(str).isin(["0", "", "<NA>", "nan", "None"])]
    med = med.dropna()
    med = med.drop_duplicates()
    med = med.sort_values(["SUBJECT_ID", "HADM_ID"]).reset_index(drop=True)
    med = med.drop_duplicates().reset_index(drop=True)
    return med


def med_process_temporal_source(master: pd.DataFrame) -> pd.DataFrame:
    """保留 MAIN 原始处方行及 MIMIC-IV 原生医嘱标识，用于时间 lineage。

    STOPTIME、POE_ID/POE_SEQ、PHARMACY_ID 等只作审计，不改变首次 STARTTIME
    的定义，也不参与静态标签或 temporal event 的实体筛选。
    """
    cols = [
        "ROW_ID", "SOURCE_ORDER_KEY", "SUBJECT_ID", "HADM_ID",
        "PHARMACY_ID", "POE_ID", "POE_SEQ", "ORDER_PROVIDER_ID",
        "STARTTIME", "STOPTIME", "STOPTIME_BEFORE_STARTTIME",
        "DRUG", "NDC", "FORMULARY_DRUG_CD", "GSN", "PROD_STRENGTH", "ROUTE",
    ]
    med = master[master["DRUG_TYPE"].astype("string").str.upper() == "MAIN"][cols].copy()
    med["NDC"] = med["NDC"].map(normalize_ndc).astype("string")
    med = med[~med["NDC"].astype(str).isin(["", "0", "<NA>", "nan", "None"])]
    med = med.dropna(subset=["SUBJECT_ID", "HADM_ID", "DRUG", "NDC"])
    med = med.sort_values(
        ["SUBJECT_ID", "HADM_ID", "STARTTIME", "ROW_ID"],
        kind="mergesort", na_position="last",
    ).reset_index(drop=True)
    return med


def process_visit_lg2(med_pd: pd.DataFrame) -> pd.DataFrame:
    """V5: retain patients with at least two medication admissions before NDC mapping."""
    visits = (
        med_pd[["SUBJECT_ID", "HADM_ID"]]
        .groupby("SUBJECT_ID")["HADM_ID"]
        .unique().reset_index()
    )
    visits["HADM_ID_Len"] = visits["HADM_ID"].map(len)
    return visits[visits["HADM_ID_Len"] > 1].reset_index(drop=True)


def _load_ndc2db(ndc2db_file: Path) -> pd.DataFrame:
    ndc2db = pd.read_csv(
        ndc2db_file,
        dtype={"NDC": "string", "drugbank_id": "string"},
        low_memory=False,
    )
    ndc2db.columns = [str(c).strip() for c in ndc2db.columns]
    if "NDC" not in ndc2db.columns or "drugbank_id" not in ndc2db.columns:
        raise ValueError("ndc2db_all.csv must contain NDC and drugbank_id columns")
    ndc2db["NDC"] = ndc2db["NDC"].astype("string").str.strip()
    ndc2db["drugbank_id"] = ndc2db["drugbank_id"].astype("string").str.strip()
    return ndc2db.dropna(subset=["NDC", "drugbank_id"]).drop_duplicates().reset_index(drop=True)


def map_ndc_to_drugbank_static_flame(
    med_static: pd.DataFrame, ndc2db_file: Path,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Exact MIMIC-III V5/FLAME mapping: NDC[:-2] -> inner merge -> drop NDC -> deduplicate."""
    ndc2db = _load_ndc2db(ndc2db_file)
    out = med_static.copy()
    out["NDC"] = out["NDC"].astype("string").map(lambda x: x[:-2])
    before_rows = len(out)
    before_unique_ndc = int(out["NDC"].nunique())
    mapped = out.merge(ndc2db, on=["NDC"], how="inner")
    mapped.drop(columns=["NDC"], inplace=True)
    mapped = mapped.drop_duplicates().reset_index(drop=True)
    return mapped, {
        "static_rows_before_ndc2db": int(before_rows),
        "static_unique_trimmed_ndc_before_ndc2db": before_unique_ndc,
        "static_rows_after_ndc2db_and_flame_dedup": int(len(mapped)),
        "static_unique_drugbank_after_ndc2db": int(mapped["drugbank_id"].nunique()),
        "static_ndc2db_note": "Exact V5 semantics: NDC[:-2] -> inner merge -> drop NDC -> drop_duplicates",
        "medication_label_space": "DrugBank entity",
    }


def map_ndc_to_drugbank_temporal_lineage(
    med_temporal: pd.DataFrame, ndc2db_file: Path,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Same NDC->DrugBank mapping as static branch, preserving raw row and STARTTIME lineage."""
    ndc2db = _load_ndc2db(ndc2db_file).rename(columns={"NDC": "NDC_MAP"})
    out = med_temporal.copy().rename(columns={"NDC": "NDC_RAW"})
    out["NDC_MAP"] = out["NDC_RAW"].astype("string").map(lambda x: x[:-2])
    mapped = out.merge(ndc2db, on="NDC_MAP", how="inner")
    mapped = mapped.drop_duplicates().reset_index(drop=True)
    stop_bad = mapped.get("STOPTIME_BEFORE_STARTTIME", pd.Series(False, index=mapped.index)).fillna(False).astype(bool)
    return mapped, {
        "temporal_source_rows_before_ndc2db": int(len(out)),
        "temporal_source_rows_after_ndc2db": int(len(mapped)),
        "temporal_source_unique_raw_rows_after_ndc2db": int(mapped["ROW_ID"].nunique()),
        "temporal_source_rows_with_valid_starttime": int(mapped["STARTTIME"].notna().sum()),
        "temporal_source_rows_missing_starttime": int(mapped["STARTTIME"].isna().sum()),
        "temporal_source_rows_with_valid_stoptime": int(mapped["STOPTIME"].notna().sum()),
        "temporal_source_rows_missing_stoptime": int(mapped["STOPTIME"].isna().sum()),
        "temporal_source_rows_stoptime_before_starttime": int(stop_bad.sum()),
        "temporal_source_unique_poe_orders": int(mapped["SOURCE_ORDER_KEY"].dropna().nunique()) if "SOURCE_ORDER_KEY" in mapped else 0,
        "temporal_ndc2db_note": "Same NDC[:-2] mapping; raw ROW_ID, POE identifiers, STARTTIME and STOPTIME are preserved for lineage",
    }


def filter_flame_top_med(
    med_pd: pd.DataFrame, k: int = 200, exact_flame_inclusive: bool = True,
) -> pd.DataFrame:
    """V5 high-frequency DrugBank filtering; exact FLAME loc[:K] is inclusive (K=200 -> up to 201)."""
    med_count = (
        med_pd.groupby(by=["drugbank_id"]).size().reset_index()
        .rename(columns={0: "count"})
        .sort_values(by=["count"], ascending=False).reset_index(drop=True)
    )
    keep_ids = med_count.loc[: int(k), "drugbank_id"] if exact_flame_inclusive else med_count.iloc[: int(k)]["drugbank_id"]
    return med_pd[med_pd["drugbank_id"].isin(keep_ids)].reset_index(drop=True)


def load_db2smiles(drugbank_info_file: Path) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    """Load DrugBank ID -> SMILES from drugbank_drugs_info.csv, matching MIMIC-III V5."""
    info = pd.read_csv(
        drugbank_info_file,
        usecols=["drugbank_id", "moldb_smiles"],
        dtype={"drugbank_id": "string", "moldb_smiles": "string"},
        low_memory=False,
    )
    info = info.dropna(subset=["drugbank_id", "moldb_smiles"]).drop_duplicates()
    info["drugbank_id"] = info["drugbank_id"].astype(str).str.strip()
    info["moldb_smiles"] = info["moldb_smiles"].astype(str).str.strip()
    info = info[(info["drugbank_id"] != "") & (info["moldb_smiles"] != "")]
    n_unique_smiles = info.groupby("drugbank_id")["moldb_smiles"].nunique()
    conflicts = n_unique_smiles[n_unique_smiles > 1]
    db2smiles_single = dict(zip(info["drugbank_id"], info["moldb_smiles"]))
    db2smiles = {dbid: [smiles] for dbid, smiles in db2smiles_single.items()}
    return db2smiles, {
        "drugbank_info_rows_after_dedup": int(len(info)),
        "drugbank_ids_with_smiles": int(len(db2smiles)),
        "drugbank_ids_with_multiple_distinct_smiles": int(len(conflicts)),
        "multiple_smiles_preview": [str(x) for x in conflicts.index[:10]],
        "structure_mapping": "drugbank_drugs_info.csv: DrugBank ID -> moldb_smiles",
    }


def load_drugbank_name_map(drugbank2name_file: Path) -> Dict[str, str]:
    df = pd.read_csv(drugbank2name_file, dtype={"drugbank_id": "string", "drug_name": "string"})
    if "drugbank_id" not in df.columns or "drug_name" not in df.columns:
        raise ValueError("drugbank2name.csv must contain drugbank_id and drug_name")
    df = df.dropna(subset=["drugbank_id", "drug_name"]).drop_duplicates()
    df["drugbank_id"] = df["drugbank_id"].astype(str).str.strip()
    df["drug_name"] = df["drug_name"].astype(str).str.strip()
    return dict(zip(df["drugbank_id"], df["drug_name"]))


# -----------------------------------------------------------------------------
# 2. FLAME-compatible diagnosis / procedure preprocessing
# -----------------------------------------------------------------------------

def with_icd_version_prefix(version: Any, code: Any) -> str:
    version_s = normalize_id(version)
    code_s = normalize_id(code).strip()
    if version_s.endswith(".0"):
        version_s = version_s[:-2]
    if not code_s:
        return ""
    return f"{version_s}:{code_s}" if version_s else code_s

def diag_process_flame(diag_file: Path) -> pd.DataFrame:
    """MIMIC-IV diagnoses: version-prefix codes and preserve seq_num ordering."""
    df = read_csv_upper(
        diag_file,
        dtype={"ICD_CODE": "string", "ICD_VERSION": "string", "SEQ_NUM": "string"},
    )
    required = {"SUBJECT_ID", "HADM_ID", "SEQ_NUM", "ICD_CODE", "ICD_VERSION"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"diagnoses_icd.csv missing columns: {sorted(missing)}")
    df = df.dropna(subset=["SUBJECT_ID", "HADM_ID", "SEQ_NUM", "ICD_CODE", "ICD_VERSION"]).copy()
    df["ICD_CODE"] = [
        with_icd_version_prefix(v, c) for v, c in zip(df["ICD_VERSION"], df["ICD_CODE"])
    ]
    df["SEQ_NUM"] = pd.to_numeric(df["SEQ_NUM"], errors="coerce")
    df = df.dropna(subset=["SEQ_NUM"])
    df = df[df["ICD_CODE"] != ""]
    df = df.sort_values(["SUBJECT_ID", "HADM_ID", "SEQ_NUM"], kind="mergesort")
    # One code per admission; retain the first seq_num if the code is repeated.
    df = df.drop_duplicates(["SUBJECT_ID", "HADM_ID", "ICD_CODE"], keep="first")
    return df[["SUBJECT_ID", "HADM_ID", "SEQ_NUM", "ICD_CODE"]].reset_index(drop=True)


def procedure_process_flame(procedure_file: Path) -> pd.DataFrame:
    """MIMIC-IV procedures: preserve chartdate and seq_num for audit; deduplicate by visit/code."""
    df = read_csv_upper(
        procedure_file,
        dtype={"ICD_CODE": "string", "ICD_VERSION": "string", "SEQ_NUM": "string", "CHARTDATE": "string"},
    )
    required = {"SUBJECT_ID", "HADM_ID", "SEQ_NUM", "ICD_CODE", "ICD_VERSION"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"procedures_icd.csv missing columns: {sorted(missing)}")
    if "CHARTDATE" not in df.columns:
        df["CHARTDATE"] = ""
    df = df.dropna(subset=["SUBJECT_ID", "HADM_ID", "SEQ_NUM", "ICD_CODE", "ICD_VERSION"]).copy()
    df["ICD_CODE"] = [
        with_icd_version_prefix(v, c) for v, c in zip(df["ICD_VERSION"], df["ICD_CODE"])
    ]
    df["SEQ_NUM"] = pd.to_numeric(df["SEQ_NUM"], errors="coerce")
    df = df.dropna(subset=["SEQ_NUM"])
    df["CHARTDATE"] = df["CHARTDATE"].fillna("").astype(str).str.strip()
    df = df[df["ICD_CODE"] != ""]
    df = df.sort_values(["SUBJECT_ID", "HADM_ID", "SEQ_NUM", "CHARTDATE"], kind="mergesort")
    df = df.drop_duplicates(["SUBJECT_ID", "HADM_ID", "ICD_CODE"], keep="first")
    return df[["SUBJECT_ID", "HADM_ID", "SEQ_NUM", "ICD_CODE", "CHARTDATE"]].reset_index(drop=True)


def filter_codes_gt_k(df: pd.DataFrame, k: int) -> Tuple[pd.DataFrame, bool]:
    """FLAME 的语义是 occurrence > K；默认 K=5，即至少出现 6 次。"""
    origin_len = len(df)
    counts = df["ICD_CODE"].value_counts()
    keep = set(counts[counts > int(k)].index)
    out = df[df["ICD_CODE"].isin(keep)].reset_index(drop=True)
    return out, len(out) != origin_len


def combine_flame_structured(
    med_pd: pd.DataFrame,
    diag_pd: pd.DataFrame,
    pro_pd: pd.DataFrame,
    min_code_occurrences: int = 5,
    require_procedure: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """V5 iterative admission intersection/code filtering, with MIMIC-IV procedure audit metadata.

    Medication labels are DrugBank IDs exactly as in MIMIC-III V5. ICD codes are
    version-prefixed because MIMIC-IV mixes ICD-9 and ICD-10. By default the
    cohort requires medication, diagnosis and procedure intersections, matching V5.
    """
    med, diag, pro = med_pd.copy(), diag_pd.copy(), pro_pd.copy()
    iterations = 0
    while True:
        iterations += 1
        med_key = med[["SUBJECT_ID", "HADM_ID"]].drop_duplicates()
        diag_key = diag[["SUBJECT_ID", "HADM_ID"]].drop_duplicates()
        keys = med_key.merge(diag_key, on=["SUBJECT_ID", "HADM_ID"], how="inner")
        if require_procedure:
            pro_key = pro[["SUBJECT_ID", "HADM_ID"]].drop_duplicates()
            keys = keys.merge(pro_key, on=["SUBJECT_ID", "HADM_ID"], how="inner")
        med = med.merge(keys, on=["SUBJECT_ID", "HADM_ID"], how="inner")
        diag = diag.merge(keys, on=["SUBJECT_ID", "HADM_ID"], how="inner")
        pro = pro.merge(keys, on=["SUBJECT_ID", "HADM_ID"], how="inner")
        diag, changed_diag = filter_codes_gt_k(diag, min_code_occurrences)
        if len(pro):
            pro, changed_pro = filter_codes_gt_k(pro, min_code_occurrences)
        else:
            changed_pro = False
        if not (changed_diag or changed_pro):
            break
        if iterations > 100:
            raise RuntimeError("Iterative MIMIC-IV code/cohort filtering did not converge")

    diag_static = diag.groupby(["SUBJECT_ID", "HADM_ID"])["ICD_CODE"].unique().reset_index()
    diag_static["ICD_CODE"] = diag_static["ICD_CODE"].map(list)
    med_static = med.groupby(["SUBJECT_ID", "HADM_ID"])["drugbank_id"].unique().reset_index()
    med_static["drugbank_id"] = med_static["drugbank_id"].map(list)
    pro_static = pro.groupby(["SUBJECT_ID", "HADM_ID"])["ICD_CODE"].unique().reset_index()
    pro_static["PRO_CODE"] = pro_static["ICD_CODE"].map(list)
    pro_static = pro_static.drop(columns=["ICD_CODE"])

    proc_event_rows = []
    if len(pro):
        for (sid, hadm), group in pro.groupby(["SUBJECT_ID", "HADM_ID"], sort=False):
            sort_cols = [c for c in ["CHARTDATE", "SEQ_NUM"] if c in group.columns]
            if sort_cols:
                group = group.sort_values(sort_cols, kind="mergesort")
            proc_event_rows.append({
                "SUBJECT_ID": sid,
                "HADM_ID": hadm,
                "procedure_events": [
                    {
                        "code": normalize_id(r["ICD_CODE"]),
                        "chartdate": normalize_id(r.get("CHARTDATE", "")),
                        "seq_num": int(r["SEQ_NUM"]) if pd.notna(r.get("SEQ_NUM")) else None,
                    }
                    for _, r in group.iterrows()
                ],
            })
    proc_events = pd.DataFrame(proc_event_rows, columns=["SUBJECT_ID", "HADM_ID", "procedure_events"])

    data = diag_static.merge(med_static, on=["SUBJECT_ID", "HADM_ID"], how="inner")
    data = data.merge(pro_static, on=["SUBJECT_ID", "HADM_ID"], how="inner" if require_procedure else "left")
    data = data.merge(proc_events, on=["SUBJECT_ID", "HADM_ID"], how="left")
    data["PRO_CODE"] = data["PRO_CODE"].apply(lambda x: x if isinstance(x, list) else [])
    data["procedure_events"] = data["procedure_events"].apply(lambda x: x if isinstance(x, list) else [])
    data["drugbank_id_num"] = data["drugbank_id"].map(len)
    data = data.sort_values(["SUBJECT_ID", "HADM_ID"], kind="mergesort").reset_index(drop=True)

    stats = {
        "combine_iterations": int(iterations),
        "structured_visits_after_iterative_filter": int(len(data)),
        "structured_patients_after_iterative_filter": int(data["SUBJECT_ID"].nunique()),
        "structured_med_space_after_iterative_filter": int(len({m for xs in data["drugbank_id"] for m in xs})),
        "structured_diag_space_after_iterative_filter": int(len({m for xs in data["ICD_CODE"] for m in xs})),
        "structured_proc_space_after_iterative_filter": int(len({m for xs in data["PRO_CODE"] for m in xs})),
        "require_procedure_visit_intersection": bool(require_procedure),
        "min_code_occurrences_strict_gt": int(min_code_occurrences),
    }
    return med.reset_index(drop=True), diag.reset_index(drop=True), pro.reset_index(drop=True), data, stats



# -----------------------------------------------------------------------------
# 3. Admission metadata + MECBI text alignment
# -----------------------------------------------------------------------------

def load_admissions_meta(path: Path) -> Dict[Key, Dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(path)
    header = pd.read_csv(path, nrows=0)
    actual = {str(c).strip().lower(): c for c in header.columns}
    required = {"subject_id", "hadm_id", "admittime", "dischtime"}
    missing = required - set(actual)
    if missing:
        raise ValueError(f"admissions.csv missing columns: {sorted(missing)}")
    df = pd.read_csv(path, usecols=[actual[x] for x in required], low_memory=False)
    df.columns = [str(c).strip().upper() for c in df.columns]
    meta: Dict[Key, Dict[str, str]] = {}
    for _, row in df.iterrows():
        sid, hadm = normalize_id(row["SUBJECT_ID"]), normalize_id(row["HADM_ID"])
        if sid and hadm:
            meta[(sid, hadm)] = {
                "admittime": normalize_id(row.get("ADMITTIME", "")),
                "dischtime": normalize_id(row.get("DISCHTIME", "")),
            }
    return meta


def enrich_and_sort_structured(data: pd.DataFrame, admissions_meta: Dict[Key, Dict[str, str]]) -> pd.DataFrame:
    """按 patient + admission time 排序，保证历史住院顺序稳定。"""
    df = data.copy()
    df["patient_id"] = df["SUBJECT_ID"].map(normalize_id)
    df["hadm_id"] = df["HADM_ID"].map(normalize_id)
    df["admittime"] = df.apply(
        lambda r: admissions_meta.get((r["patient_id"], r["hadm_id"]), {}).get("admittime", ""), axis=1
    )
    df["dischtime"] = df.apply(
        lambda r: admissions_meta.get((r["patient_id"], r["hadm_id"]), {}).get("dischtime", ""), axis=1
    )
    df["admit_dt"] = pd.to_datetime(df["admittime"], errors="coerce")
    df["disch_dt"] = pd.to_datetime(df["dischtime"], errors="coerce")
    df["patient_sort"] = pd.to_numeric(df["patient_id"], errors="coerce")
    df["hadm_sort"] = pd.to_numeric(df["hadm_id"], errors="coerce")
    return df.sort_values(
        ["patient_sort", "patient_id", "admit_dt", "disch_dt", "hadm_sort", "hadm_id"],
        kind="mergesort",
    ).reset_index(drop=True)


def load_text_rows(path: Path) -> Tuple[Dict[Key, Dict[str, Any]], Dict[str, Any]]:
    """读取 MECBI discharge parser 已经生成的 visit-level JSONL。"""
    rows: Dict[Key, Dict[str, Any]] = {}
    duplicate_keys: Counter = Counter()
    total = invalid = 0
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            total += 1
            row = json.loads(line)
            sid = normalize_id(row.get("patient_id", row.get("SUBJECT_ID", "")))
            hadm = normalize_id(row.get("hadm_id", row.get("HADM_ID", "")))
            if not sid or not hadm:
                invalid += 1
                continue
            key = (sid, hadm)
            if key in rows:
                duplicate_keys[key] += 1
                continue
            row["_source_line_no"] = line_no
            rows[key] = row
    return rows, {
        "source_text_path": str(path),
        "source_text_rows": int(total),
        "source_text_valid_key_rows": int(len(rows)),
        "source_text_invalid_key_rows": int(invalid),
        "source_text_duplicate_key_rows": int(sum(duplicate_keys.values())),
        "source_text_duplicate_keys": int(len(duplicate_keys)),
    }


def load_raw_discharge_summary_keys(path: Path) -> Tuple[Set[Key], Dict[str, Any]]:
    """Audit whether a MIMIC-IV visit has a raw DS/AD note in note/discharge.csv."""
    if not path.exists():
        return set(), {
            "raw_notes_path": str(path),
            "raw_notes_audit_available": False,
            "raw_discharge_summary_visit_keys": 0,
        }
    header = pd.read_csv(path, nrows=0)
    actual = {str(c).strip().lower(): c for c in header.columns}
    required = {"subject_id", "hadm_id", "note_type"}
    missing = required - set(actual)
    if missing:
        raise ValueError(f"MIMIC-IV discharge.csv missing columns: {sorted(missing)}")
    usecols = [actual[x] for x in required]
    keys: Set[Key] = set()
    total_rows = discharge_rows = 0
    for chunk in pd.read_csv(path, usecols=usecols, dtype="string", chunksize=200000):
        chunk.columns = [str(c).strip().upper() for c in chunk.columns]
        total_rows += len(chunk)
        note_type = chunk["NOTE_TYPE"].astype("string").str.strip().str.upper()
        sub = chunk[note_type.isin(["DS", "AD"])].dropna(subset=["SUBJECT_ID", "HADM_ID"])
        discharge_rows += len(sub)
        for sid, hadm in zip(sub["SUBJECT_ID"], sub["HADM_ID"]):
            sid_s, hadm_s = normalize_id(sid), normalize_id(hadm)
            if sid_s and hadm_s:
                keys.add((sid_s, hadm_s))
    return keys, {
        "raw_notes_path": str(path),
        "raw_notes_audit_available": True,
        "raw_note_rows": int(total_rows),
        "raw_discharge_summary_rows": int(discharge_rows),
        "raw_discharge_summary_visit_keys": int(len(keys)),
        "raw_discharge_note_types_included": ["DS", "AD"],
    }


def split_structured_by_text_availability(
    structured: pd.DataFrame,
    text_rows: Dict[Key, Dict[str, Any]],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """把结构化 cohort 显式拆成有文本与无文本两部分。

    注意：这不是“文本质量过滤”。这里只检查同一个 (SUBJECT_ID,HADM_ID)
    是否存在于 MECBI 已抽取 JSONL 中。
    """
    text_keys = set(text_rows.keys())
    mask = structured.apply(
        lambda r: (normalize_id(r["patient_id"]), normalize_id(r["hadm_id"])) in text_keys,
        axis=1,
    )
    with_text = structured[mask].copy().reset_index(drop=True)
    without_text = structured[~mask].copy().reset_index(drop=True)
    return with_text, without_text


def build_missing_text_audit(
    structured_without_text: pd.DataFrame,
    raw_discharge_keys: Set[Key],
    raw_notes_available: bool,
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for _, r in structured_without_text.iterrows():
        key = (normalize_id(r["patient_id"]), normalize_id(r["hadm_id"]))
        if not raw_notes_available:
            reason = "raw_MIMIC_IV_discharge_csv_not_audited"
        elif key in raw_discharge_keys:
            reason = "DS_or_AD_exists_but_missing_from_extracted_jsonl"
        else:
            reason = "no_DS_or_AD_note_in_discharge_csv"
        rows.append({
            "patient_id": key[0],
            "hadm_id": key[1],
            "admittime": normalize_id(r.get("admittime", "")),
            "dischtime": normalize_id(r.get("dischtime", "")),
            "missing_text_reason": reason,
        })
    return pd.DataFrame(rows)


def filter_final_min_visits(df: pd.DataFrame, min_visits: int) -> pd.DataFrame:
    if int(min_visits) <= 1:
        return df.reset_index(drop=True)
    counts = df.groupby("patient_id").size()
    keep = set(counts[counts >= int(min_visits)].index)
    return df[df["patient_id"].isin(keep)].reset_index(drop=True)


def final_visit_key_set(df: pd.DataFrame) -> Set[Key]:
    return set(zip(df["patient_id"].map(normalize_id), df["hadm_id"].map(normalize_id)))


def filter_long_table_to_visit_keys(df: pd.DataFrame, keys: Set[Key]) -> pd.DataFrame:
    sid = df["SUBJECT_ID"].map(normalize_id)
    hadm = df["HADM_ID"].map(normalize_id)
    mask = [(s, h) in keys for s, h in zip(sid, hadm)]
    return df.loc[mask].reset_index(drop=True)


# -----------------------------------------------------------------------------
# 4. Vocabulary / DrugBank entity names
# -----------------------------------------------------------------------------

class Voc:
    def __init__(self) -> None:
        self.idx2word: Dict[int, str] = {}
        self.word2idx: Dict[str, int] = {}

    def add_sentence(self, sentence: Iterable[str]) -> None:
        for word in sentence:
            if word not in self.word2idx:
                idx = len(self.word2idx)
                self.word2idx[word] = idx
                self.idx2word[idx] = word


def build_vocabs(df: pd.DataFrame) -> Tuple[Voc, Voc, Voc]:
    diag_voc, med_voc, pro_voc = Voc(), Voc(), Voc()
    for _, row in df.iterrows():
        diag_voc.add_sentence(code_list(row["ICD_CODE"]))
        med_voc.add_sentence(code_list(row["drugbank_id"]))
        pro_voc.add_sentence(code_list(row["PRO_CODE"]))
    return diag_voc, med_voc, pro_voc



def validate_drug_names(med_voc: Voc, db2name: Dict[str, str]) -> None:
    missing = [dbid for dbid in med_voc.word2idx if not normalize_id(db2name.get(dbid, ""))]
    if missing:
        raise ValueError(
            f"最终 medication vocabulary 中有 {len(missing)} 个 DrugBank ID 缺少 canonical name: {missing[:10]}"
        )



def save_medication_name_maps(med_voc: Voc, db2name: Dict[str, str], out_dir: Path) -> Dict[str, Any]:
    """保存 generative LLM 和 FLAME baseline 都方便使用的映射。"""
    out_dir.mkdir(parents=True, exist_ok=True)
    db2idx = {dbid: int(idx) for dbid, idx in med_voc.word2idx.items()}
    idx2db = {str(idx): dbid for idx, dbid in med_voc.idx2word.items()}
    idx2name = {str(idx): db2name[dbid] for idx, dbid in med_voc.idx2word.items()}

    # FLAME 的 classifier/list generation 直接按 canonical name 组织 vocabulary。
    names = [db2name[med_voc.idx2word[i]] for i in range(len(med_voc.idx2word))]
    duplicate_names = [name for name, count in Counter(names).items() if count > 1]
    if duplicate_names:
        raise ValueError(
            "DrugBank vocabulary 存在重复 canonical drug name，无法安全生成 name->idx 单值映射: "
            f"{duplicate_names[:10]}"
        )
    name2idx = {db2name[dbid]: int(idx) for dbid, idx in med_voc.word2idx.items()}

    for name, payload in (
        ("med_db2idx.json", db2idx),
        ("med_idx2db.json", idx2db),
        ("med_idx2name.json", idx2name),
        ("med_name2idx.json", name2idx),
    ):
        with (out_dir / name).open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
    return {"duplicate_canonical_names": duplicate_names, "medication_name_count": len(names)}



# -----------------------------------------------------------------------------
# 5. STARTTIME -> first initiation -> set-valued temporal medication events
# -----------------------------------------------------------------------------

def _build_final_med_entity_table(final_df: pd.DataFrame) -> pd.DataFrame:
    """Vectorized expansion: one row per unique (patient, admission, DrugBank ID)."""
    if final_df.empty:
        return pd.DataFrame(columns=["patient_id", "hadm_id", "drugbank_id"])
    base = final_df[["patient_id", "hadm_id", "drugbank_id"]].copy()
    base["patient_id"] = base["patient_id"].map(normalize_id)
    base["hadm_id"] = base["hadm_id"].map(normalize_id)
    base["drugbank_id"] = base["drugbank_id"].map(code_list)
    base = base.explode("drugbank_id", ignore_index=True)
    base["drugbank_id"] = base["drugbank_id"].map(normalize_id)
    base = base[(base["patient_id"] != "") & (base["hadm_id"] != "") & (base["drugbank_id"] != "")]
    return base.drop_duplicates(["patient_id", "hadm_id", "drugbank_id"]).reset_index(drop=True)



def _json_list(values: Iterable[Any]) -> str:
    return json.dumps([normalize_id(x) for x in values], ensure_ascii=False)


def _json_time_list(values: Iterable[Any]) -> str:
    return json.dumps(
        [pd.Timestamp(x).isoformat() if pd.notna(x) else None for x in values],
        ensure_ascii=False,
    )


def build_prescription_source_audit(
    master: pd.DataFrame,
    admissions_meta: Dict[Key, Dict[str, str]],
) -> Dict[str, Any]:
    """汇总 MIMIC-IV 原始 MAIN 处方行质量；只统计，不删行、不改标签。"""
    main = master[master["DRUG_TYPE"].astype("string").str.upper() == "MAIN"].copy()
    valid_ndc = main["NDC"].notna() & ~main["NDC"].astype(str).isin(["", "0", "<NA>", "nan", "None"])
    stop_bad = main["STOPTIME_BEFORE_STARTTIME"].fillna(False).astype(bool)

    # 用 admission key 向量化映射住院时间，避免逐行访问 admissions_meta。
    keys = list(zip(main["SUBJECT_ID"].map(normalize_id), main["HADM_ID"].map(normalize_id)))
    admit_values = [admissions_meta.get(k, {}).get("admittime", "") for k in keys]
    disch_values = [admissions_meta.get(k, {}).get("dischtime", "") for k in keys]
    admit_dt = pd.to_datetime(pd.Series(admit_values, index=main.index), errors="coerce")
    disch_dt = pd.to_datetime(pd.Series(disch_values, index=main.index), errors="coerce")
    start_before_admit = main["STARTTIME"].notna() & admit_dt.notna() & (main["STARTTIME"] < admit_dt)
    start_after_disch = main["STARTTIME"].notna() & disch_dt.notna() & (main["STARTTIME"] > disch_dt)
    stop_before_admit = main["STOPTIME"].notna() & admit_dt.notna() & (main["STOPTIME"] < admit_dt)
    stop_after_disch = main["STOPTIME"].notna() & disch_dt.notna() & (main["STOPTIME"] > disch_dt)

    poe_key = main["SOURCE_ORDER_KEY"].dropna() if "SOURCE_ORDER_KEY" in main else pd.Series(dtype="string")
    duplicate_poe_rows = int(main["SOURCE_ORDER_KEY"].notna().sum() - poe_key.nunique()) if len(poe_key) else 0
    n = int(len(main))
    def count(mask: Any) -> int:
        return int(pd.Series(mask, index=main.index).fillna(False).sum())
    def rate(value: int) -> float:
        return float(value / n) if n else 0.0

    metrics = {
        "main_prescription_rows": n,
        "main_rows_with_valid_ndc": count(valid_ndc),
        "main_rows_invalid_or_missing_ndc": count(~valid_ndc),
        "main_rows_missing_starttime": int(main["STARTTIME"].isna().sum()),
        "main_rows_missing_stoptime": int(main["STOPTIME"].isna().sum()),
        "main_rows_stoptime_before_starttime": count(stop_bad),
        "main_rows_starttime_before_admittime": count(start_before_admit),
        "main_rows_starttime_after_dischtime": count(start_after_disch),
        "main_rows_stoptime_before_admittime": count(stop_before_admit),
        "main_rows_stoptime_after_dischtime": count(stop_after_disch),
        "main_rows_missing_pharmacy_id": int(main["PHARMACY_ID"].isna().sum()),
        "main_rows_missing_poe_id": int(main["POE_ID"].isna().sum()),
        "main_rows_missing_poe_seq": int(main["POE_SEQ"].isna().sum()),
        "main_rows_with_poe_order_key": int(main["SOURCE_ORDER_KEY"].notna().sum()),
        "main_unique_poe_order_keys": int(poe_key.nunique()) if len(poe_key) else 0,
        "main_duplicate_poe_order_key_rows": duplicate_poe_rows,
        "main_unique_pharmacy_ids": int(main["PHARMACY_ID"].dropna().nunique()),
        "rates_over_main_rows": {
            "invalid_or_missing_ndc": rate(count(~valid_ndc)),
            "missing_starttime": rate(int(main["STARTTIME"].isna().sum())),
            "missing_stoptime": rate(int(main["STOPTIME"].isna().sum())),
            "stoptime_before_starttime": rate(count(stop_bad)),
            "starttime_before_admittime": rate(count(start_before_admit)),
            "starttime_after_dischtime": rate(count(start_after_disch)),
        },
        "interpretation": "Audit-only. STOPTIME anomalies and out-of-stay STARTTIME rows are not deleted and do not alter static DrugBank labels.",
    }
    return metrics


def build_temporal_medication_events(
    temporal_mapped: pd.DataFrame,
    final_df: pd.DataFrame,
    med_voc: Voc,
    db2name: Dict[str, str],
    admissions_meta: Dict[Key, Dict[str, str]],
    granularity: str = "day",
    source_rows_path: Optional[Path] = None,
) -> Tuple[
    Dict[Key, List[Dict[str, Any]]],
    pd.DataFrame,
    pd.DataFrame,
    Optional[pd.DataFrame],
    Dict[str, Any],
]:
    """高效构建最终 DrugBank 标签的 STARTTIME 事件与处方来源追踪。

    关键语义保持不变：
      * static branch 决定最终药物标签；temporal branch 只注入时间；
      * 缺失 STARTTIME 不删除静态标签，只屏蔽该实体的时间监督；
      * 一个 NDC -> 多 DrugBank ID 时共享原始处方时间；
      * 多个 NDC -> 同一 DrugBank ID 时取最早有效 STARTTIME；
      * 同一时间粒度内的药物构成无序集合。

    性能改造：
      * final entity 展开使用 explode；
      * 不再构造“每个分组一份 DataFrame.copy()”的巨大字典；
      * 不再对 first_start_df 使用两次 axis=1 apply；
      * 事件序号使用 groupby rank 向量化；
      * 完整处方来源明细单独返回 source_rows_df，lineage summary 保持一行一个静态实体。
    """
    import time
    t0 = time.perf_counter()
    def progress(message: str) -> None:
        elapsed = time.perf_counter() - t0
        print(f"    [6/{10}] {message} (elapsed={elapsed:.1f}s)", flush=True)

    if granularity not in {"day", "timestamp"}:
        raise ValueError("event granularity must be 'day' or 'timestamp'")

    progress("6a/6: expand final static DrugBank entities")
    final_entities = _build_final_med_entity_table(final_df)
    if final_entities.empty:
        raise ValueError("No final medication entities found")

    keys = ["patient_id", "hadm_id", "drugbank_id"]
    visit_keys = ["patient_id", "hadm_id"]

    progress(f"6b/6: prepare temporal rows; static entities={len(final_entities):,}, source rows={len(temporal_mapped):,}")
    temporal_cols = [
        "ROW_ID", "SOURCE_ORDER_KEY", "SUBJECT_ID", "HADM_ID", "PHARMACY_ID",
        "POE_ID", "POE_SEQ", "ORDER_PROVIDER_ID", "STARTTIME", "STOPTIME",
        "STOPTIME_BEFORE_STARTTIME", "DRUG", "NDC_RAW", "FORMULARY_DRUG_CD",
        "GSN", "PROD_STRENGTH", "ROUTE", "drugbank_id",
    ]
    keep_cols = [c for c in temporal_cols if c in temporal_mapped.columns]
    temporal = temporal_mapped[keep_cols].copy()
    temporal = temporal.rename(columns={"SUBJECT_ID": "patient_id", "HADM_ID": "hadm_id"})
    for col in keys:
        temporal[col] = temporal[col].map(normalize_id)
    if "STARTTIME" not in temporal.columns:
        temporal["STARTTIME"] = pd.NaT
    else:
        temporal["STARTTIME"] = pd.to_datetime(temporal["STARTTIME"], errors="coerce")
    if "STOPTIME" not in temporal.columns:
        temporal["STOPTIME"] = pd.NaT
    else:
        temporal["STOPTIME"] = pd.to_datetime(temporal["STOPTIME"], errors="coerce")
    for col in ["ROW_ID", "SOURCE_ORDER_KEY", "PHARMACY_ID", "POE_ID", "POE_SEQ", "ORDER_PROVIDER_ID",
                "STOPTIME_BEFORE_STARTTIME", "DRUG", "NDC_RAW", "FORMULARY_DRUG_CD", "GSN",
                "PROD_STRENGTH", "ROUTE"]:
        if col not in temporal.columns:
            temporal[col] = pd.NA

    progress("6c/6: join raw prescription rows to final static labels")
    aligned = temporal.merge(
        final_entities, on=keys, how="inner", validate="many_to_one", sort=False,
    )
    if aligned.empty:
        raise ValueError("No raw temporal prescription rows align with final DrugBank labels")
    progress(f"6c/6 complete: aligned source rows={len(aligned):,}")

    # Keep the complete source-level trace in a flat table (fast CSV output, no giant JSON arrays).
    source_cols = [
        "patient_id", "hadm_id", "drugbank_id", "ROW_ID", "SOURCE_ORDER_KEY",
        "PHARMACY_ID", "POE_ID", "POE_SEQ", "ORDER_PROVIDER_ID", "NDC_RAW",
        "DRUG", "STARTTIME", "STOPTIME", "STOPTIME_BEFORE_STARTTIME",
        "FORMULARY_DRUG_CD", "GSN", "PROD_STRENGTH", "ROUTE",
    ]
    source_rows_count = int(len(aligned))
    source_rows_df: Optional[pd.DataFrame]
    if source_rows_path is not None:
        ensure_parent(source_rows_path)
        progress(f"6c/6: write complete row-level lineage to {source_rows_path}")
        aligned.to_csv(source_rows_path, columns=[c for c in source_cols if c in aligned.columns], index=False)
        source_rows_df = None
        progress(f"6c/6 complete: wrote {source_rows_count:,} source rows")
    else:
        # Useful for direct unit tests; the full pipeline writes this table directly to disk
        # to avoid keeping a second large copy of `aligned` in memory.
        source_rows_df = aligned[[c for c in source_cols if c in aligned.columns]].copy()

    progress("6d/6: aggregate one-row-per-entity lineage summary (vectorized)")
    # Built-in groupby reductions are substantially faster than Python iteration over
    # hundreds of thousands of entity groups. Full source details remain in the flat CSV.
    lineage_agg = (
        aligned.groupby(keys, as_index=False, sort=False, observed=True)
        .agg(
            n_source_rows=("ROW_ID", "size"),
            n_source_rows_with_starttime=("STARTTIME", "count"),
            n_source_rows_with_stoptime=("STOPTIME", "count"),
            n_source_rows_stop_before_starttime=("STOPTIME_BEFORE_STARTTIME", "sum"),
            FIRST_STARTTIME=("STARTTIME", "min"),
        )
    )
    lineage_df = final_entities.merge(
        lineage_agg, on=keys, how="left", validate="one_to_one", sort=False,
    )
    lineage_df["n_source_rows"] = lineage_df["n_source_rows"].fillna(0).astype("int64")
    for col in ["n_source_rows_with_starttime", "n_source_rows_with_stoptime", "n_source_rows_stop_before_starttime"]:
        lineage_df[col] = lineage_df[col].fillna(0).astype("int64")
    n_lineage_missing_source = int((lineage_df["n_source_rows"] == 0).sum())
    if n_lineage_missing_source:
        raise ValueError(
            f"{n_lineage_missing_source} static medication entities cannot be traced back to raw PRESCRIPTIONS rows"
        )

    # Store one deterministic representative first-time order in the summary. The complete
    # row-level lineage (including all duplicate orders and ties) is written separately.
    first_source_cols = [
        "ROW_ID", "SOURCE_ORDER_KEY", "PHARMACY_ID", "POE_ID", "POE_SEQ",
        "NDC_RAW", "DRUG", "STARTTIME", "STOPTIME", "ROUTE",
    ]
    first_source = (
        aligned.loc[aligned["STARTTIME"].notna()]
        .sort_values(keys + ["STARTTIME", "ROW_ID"], kind="mergesort")
        .drop_duplicates(keys, keep="first")
        [keys + first_source_cols]
        .copy()
    )
    first_source = first_source.rename(columns={
        "ROW_ID": "_first_ROW_ID", "SOURCE_ORDER_KEY": "_first_SOURCE_ORDER_KEY",
        "PHARMACY_ID": "_first_PHARMACY_ID", "POE_ID": "_first_POE_ID",
        "POE_SEQ": "_first_POE_SEQ", "NDC_RAW": "_first_NDC_RAW",
        "DRUG": "_first_DRUG", "STARTTIME": "_first_STARTTIME",
        "STOPTIME": "_first_STOPTIME", "ROUTE": "_first_ROUTE",
    })
    lineage_df = lineage_df.merge(first_source, on=keys, how="left", validate="one_to_one", sort=False)

    def one_item_json(value: Any) -> str:
        if value is None or value is pd.NA or pd.isna(value):
            return "[]"
        return _json_list([value])

    def one_time_json(value: Any) -> str:
        if value is None or value is pd.NA or pd.isna(value):
            return "[]"
        return _json_time_list([value])

    lineage_df["drug_name"] = lineage_df["drugbank_id"].map(db2name).fillna("")
    lineage_df["has_valid_starttime"] = lineage_df["FIRST_STARTTIME"].notna()
    lineage_df["first_starttime"] = lineage_df["FIRST_STARTTIME"].map(
        lambda x: pd.Timestamp(x).isoformat() if pd.notna(x) else ""
    )
    # Legacy list-valued columns are retained as one representative first-time row;
    # use drug_temporal_source_rows.csv for the complete source-row set.
    lineage_df["source_row_ids"] = lineage_df["_first_ROW_ID"].map(one_item_json)
    lineage_df["source_order_keys"] = lineage_df["_first_SOURCE_ORDER_KEY"].map(one_item_json)
    lineage_df["source_pharmacy_ids"] = lineage_df["_first_PHARMACY_ID"].map(one_item_json)
    lineage_df["source_poe_ids"] = lineage_df["_first_POE_ID"].map(one_item_json)
    lineage_df["source_poe_seqs"] = lineage_df["_first_POE_SEQ"].map(one_item_json)
    lineage_df["source_ndcs"] = lineage_df["_first_NDC_RAW"].map(one_item_json)
    lineage_df["source_drug_names"] = lineage_df["_first_DRUG"].map(one_item_json)
    lineage_df["source_starttimes"] = lineage_df["_first_STARTTIME"].map(one_time_json)
    lineage_df["source_stoptimes"] = lineage_df["_first_STOPTIME"].map(one_time_json)
    lineage_df["source_routes"] = lineage_df["_first_ROUTE"].map(one_item_json)
    lineage_df["first_starttime_source_row_ids"] = lineage_df["_first_ROW_ID"].map(one_item_json)
    lineage_df["first_starttime_poe_ids"] = lineage_df["_first_POE_ID"].map(one_item_json)
    lineage_df["first_starttime_poe_seqs"] = lineage_df["_first_POE_SEQ"].map(one_item_json)
    lineage_df["first_starttime_pharmacy_ids"] = lineage_df["_first_PHARMACY_ID"].map(one_item_json)
    lineage_df.drop(columns=[c for c in lineage_df.columns if c.startswith("_first_")], inplace=True)
    if lineage_df.duplicated(keys).any():
        raise ValueError("drug_temporal_lineage is not one-row-per-static-entity")
    progress(f"6d/6 complete: lineage entities={len(lineage_df):,}; source rows={source_rows_count:,}")

    progress("6e/6: calculate first STARTTIME and event indices")
    first_valid = lineage_df.loc[lineage_df["has_valid_starttime"], keys + ["FIRST_STARTTIME"]].copy()
    first = final_entities.merge(first_valid, on=keys, how="left", validate="one_to_one", sort=False)
    first["has_valid_starttime"] = first["FIRST_STARTTIME"].notna()
    first["med_id"] = first["drugbank_id"].map(med_voc.word2idx)
    if first["med_id"].isna().any():
        bad = first.loc[first["med_id"].isna(), "drugbank_id"].head(5).tolist()
        raise ValueError(f"Final DrugBank IDs missing from med_voc: {bad}")
    first["med_id"] = first["med_id"].astype("int64")
    first["drug_name"] = first["drugbank_id"].map(db2name).fillna("")

    # Admission metadata is joined once and then used vectorially; no per-row dict lookup/apply.
    adm_rows = [
        {
            "patient_id": normalize_id(k[0]),
            "hadm_id": normalize_id(k[1]),
            "ADMITTIME": v.get("admittime", ""),
            "DISCHTIME": v.get("dischtime", ""),
        }
        for k, v in admissions_meta.items()
    ]
    adm_df = pd.DataFrame(adm_rows, columns=["patient_id", "hadm_id", "ADMITTIME", "DISCHTIME"])
    if not adm_df.empty:
        adm_df["ADMITTIME"] = pd.to_datetime(adm_df["ADMITTIME"], errors="coerce")
        adm_df["DISCHTIME"] = pd.to_datetime(adm_df["DISCHTIME"], errors="coerce")
        first = first.merge(adm_df, on=visit_keys, how="left", validate="many_to_one", sort=False)
    else:
        first["ADMITTIME"] = pd.NaT
        first["DISCHTIME"] = pd.NaT

    if granularity == "day":
        first["EVENT_TIME"] = first["FIRST_STARTTIME"].dt.normalize()
    else:
        first["EVENT_TIME"] = first["FIRST_STARTTIME"]
    first["day_offset_from_admission"] = (
        first["FIRST_STARTTIME"].dt.normalize() - first["ADMITTIME"].dt.normalize()
    ).dt.days.astype("Int64")

    timed = first.loc[first["has_valid_starttime"]].copy()
    event_group_cols = visit_keys + ["event_index", "EVENT_TIME"]
    if not timed.empty:
        timed = timed.sort_values(visit_keys + ["EVENT_TIME", "med_id"], kind="mergesort")
        timed["event_index"] = (
            timed.groupby(visit_keys, sort=False, observed=True)["EVENT_TIME"]
            .rank(method="dense").astype("int64") - 1
        )
        event_table = (
            timed.groupby(event_group_cols, as_index=False, sort=True, observed=True)
            .agg(
                drugbank_ids=("drugbank_id", lambda x: x.astype(str).tolist()),
                drug_ids=("med_id", lambda x: x.astype(int).tolist()),
                drug_names=("drug_name", lambda x: x.astype(str).tolist()),
                event_size=("med_id", "size"),
                day_offset_from_admission=("day_offset_from_admission", "first"),
            )
        )
    else:
        timed["event_index"] = pd.Series(dtype="int64")
        event_table = pd.DataFrame(columns=event_group_cols + [
            "drugbank_ids", "drug_ids", "drug_names", "event_size", "day_offset_from_admission"
        ])

    event_map: Dict[Key, List[Dict[str, Any]]] = {}
    for row in event_table.itertuples(index=False):
        key = (normalize_id(row.patient_id), normalize_id(row.hadm_id))
        event_map.setdefault(key, []).append({
            "event_index": int(row.event_index),
            "starttime": pd.Timestamp(row.EVENT_TIME).isoformat(),
            "day_offset_from_admission": (
                int(row.day_offset_from_admission) if pd.notna(row.day_offset_from_admission) else None
            ),
            "drugbank_ids": row.drugbank_ids,
            "drug_ids": row.drug_ids,
            "drug_names": row.drug_names,
            "unordered_within_event": True,
        })

    # Event index is already present on timed rows; a one-to-one merge avoids axis=1 apply.
    first = first.merge(
        timed[visit_keys + ["drugbank_id", "event_index"]],
        on=keys, how="left", validate="one_to_one", sort=False,
    )
    first["first_starttime"] = first["FIRST_STARTTIME"].map(
        lambda x: pd.Timestamp(x).isoformat() if pd.notna(x) else ""
    )
    first["event_time"] = first["EVENT_TIME"].map(
        lambda x: pd.Timestamp(x).isoformat() if pd.notna(x) else ""
    )
    first_start_df = first[[
        "patient_id", "hadm_id", "drugbank_id", "drug_name", "med_id",
        "has_valid_starttime", "first_starttime", "event_time", "event_index",
        "day_offset_from_admission",
    ]].copy()

    lineage_summary_cols = [
        "patient_id", "hadm_id", "drugbank_id", "n_source_rows",
        "n_source_rows_with_starttime", "n_source_rows_with_stoptime",
        "n_source_rows_stop_before_starttime", "first_starttime_source_row_ids",
        "first_starttime_poe_ids", "first_starttime_poe_seqs",
        "first_starttime_pharmacy_ids",
    ]
    first_start_df = first_start_df.merge(
        lineage_df[lineage_summary_cols], on=keys, how="left", validate="one_to_one",
    )

    # Admission-time anomalies are counted at entity level, with day-granularity semantics.
    start_day = timed["FIRST_STARTTIME"].dt.normalize()
    start_before_admit_day = int((start_day < timed["ADMITTIME"].dt.normalize()).fillna(False).sum())
    start_after_discharge_day = int((start_day > timed["DISCHTIME"].dt.normalize()).fillna(False).sum())

    visit_keys_df = final_df[["patient_id", "hadm_id"]].copy()
    visit_keys_df["patient_id"] = visit_keys_df["patient_id"].map(normalize_id)
    visit_keys_df["hadm_id"] = visit_keys_df["hadm_id"].map(normalize_id)
    visit_keys_df = visit_keys_df.drop_duplicates(visit_keys).reset_index(drop=True)
    event_counts = event_table.groupby(visit_keys, sort=False).size() if not event_table.empty else pd.Series(dtype="int64")
    visit_counts_df = visit_keys_df.merge(
        event_counts.rename("n_events").reset_index() if not event_counts.empty else pd.DataFrame(columns=visit_keys + ["n_events"]),
        on=visit_keys, how="left", validate="one_to_one",
    )
    ev = visit_counts_df["n_events"].fillna(0).to_numpy(dtype=float)
    mpe = event_table["event_size"].to_numpy(dtype=float) if not event_table.empty else np.asarray([], dtype=float)
    timed_med_total = int(event_table["event_size"].sum()) if not event_table.empty else 0
    first_event_med_total = int(
        event_table.sort_values(visit_keys + ["event_index"], kind="mergesort")
        .drop_duplicates(visit_keys)["event_size"].sum()
    ) if not event_table.empty else 0
    visits_with_multi_med_tie = int(
        event_table.loc[event_table["event_size"] > 1, visit_keys].drop_duplicates().shape[0]
    ) if not event_table.empty else 0
    missing_by_visit = (
        first.assign(_untimed=~first["has_valid_starttime"])
        .groupby(visit_keys, sort=False)["_untimed"].sum()
    )
    n_final_visits = int(len(visit_keys_df))
    visits_with_any_event = int((ev > 0).sum())
    total_static_entities = int(len(first_start_df))
    timed_entities = int(first_start_df["has_valid_starttime"].sum())
    missing_entities = total_static_entities - timed_entities

    static_keys = set(map(tuple, final_entities[keys].astype(str).values))
    timed_keys = set(map(tuple, timed[keys].astype(str).values)) if not timed.empty else set()
    extra = timed_keys - static_keys
    if extra:
        raise ValueError(f"Temporal branch introduced entities outside static FLAME labels: {list(extra)[:5]}")

    temporal_stats = {
        "event_granularity": granularity,
        "final_static_entity_assignments": total_static_entities,
        "entity_assignments_with_valid_starttime": timed_entities,
        "entity_assignments_missing_starttime": missing_entities,
        "temporal_entity_coverage": float(timed_entities / total_static_entities) if total_static_entities else 0.0,
        "final_visits": n_final_visits,
        "visits_with_temporal_events": visits_with_any_event,
        "visits_without_any_valid_temporal_event": int(n_final_visits - visits_with_any_event),
        "visits_with_at_least_one_untimed_static_drug": int((missing_by_visit > 0).sum()),
        "visits_with_ge_2_events": int(np.sum(ev >= 2)) if len(ev) else 0,
        "visits_with_ge_3_events": int(np.sum(ev >= 3)) if len(ev) else 0,
        "fraction_visits_ge_2_events": float(np.mean(ev >= 2)) if len(ev) else 0.0,
        "fraction_visits_ge_3_events": float(np.mean(ev >= 3)) if len(ev) else 0.0,
        "mean_events_per_visit": float(np.mean(ev)) if len(ev) else 0.0,
        "median_events_per_visit": float(np.median(ev)) if len(ev) else 0.0,
        "p25_events_per_visit": float(np.percentile(ev, 25)) if len(ev) else 0.0,
        "p75_events_per_visit": float(np.percentile(ev, 75)) if len(ev) else 0.0,
        "max_events_per_visit": int(np.max(ev)) if len(ev) else 0,
        "mean_drugs_per_event": float(np.mean(mpe)) if len(mpe) else 0.0,
        "median_drugs_per_event": float(np.median(mpe)) if len(mpe) else 0.0,
        "max_drugs_per_event": int(np.max(mpe)) if len(mpe) else 0,
        "fraction_visits_with_multi_drug_tie": float(visits_with_multi_med_tie / visits_with_any_event) if visits_with_any_event else 0.0,
        "fraction_timed_drugs_in_first_event": float(first_event_med_total / timed_med_total) if timed_med_total else 0.0,
        "first_start_before_admission_day_count": start_before_admit_day,
        "first_start_after_discharge_day_count": start_after_discharge_day,
        "temporal_extra_entity_count": 0,
        "static_temporal_nonidentity_note": "Timed entities are a subset of static labels; static drugs with missing STARTTIME are kept and should mask temporal loss",
        "lineage_source_rows_aligned_to_final_entities": source_rows_count,
        "lineage_entity_rows": int(len(lineage_df)),
        "lineage_entities_missing_source_rows": int(n_lineage_missing_source),
        "lineage_is_one_row_per_static_entity": bool(len(lineage_df) == len(final_entities)),
        "stage6_implementation": "vectorized entity expansion, single-pass lineage groups, vectorized admission offsets and event ranks",
    }
    progress(f"6e/6 complete: timed entities={timed_entities:,}/{total_static_entities:,}; events={len(event_table):,}")
    return event_map, first_start_df, lineage_df, source_rows_df, temporal_stats



# -----------------------------------------------------------------------------
# 6. 把 MECBI 文本字段整理成 E1/E2/E3 原始组件（不构造 prompt）
# -----------------------------------------------------------------------------

def descs_for_codes(text_row: Optional[Dict[str, Any]], kind: str, codes: Sequence[str]) -> List[str]:
    if not text_row:
        return list(codes)
    current = text_row.get("current", {}) or {}
    if kind == "diag":
        source_codes = code_list(current.get("diag_codes", []))
        source_descs = [normalize_id(x) for x in to_list(current.get("diag_descs", []))]
    else:
        source_codes = code_list(current.get("proc_codes", []))
        source_descs = [normalize_id(x) for x in to_list(current.get("proc_descs", []))]
    mapping = {c: d for c, d in zip(source_codes, source_descs) if c and d}
    return [mapping.get(code, code) for code in codes]


def default_demo(text_row: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if text_row and isinstance(text_row.get("demo"), dict):
        return text_row.get("demo", {}) or {}
    return {"age": None, "sex": ""}


def build_evidence_components(
    text_row: Optional[Dict[str, Any]],
    diag_codes: Sequence[str],
    diag_descs: Sequence[str],
    proc_codes: Sequence[str],
    proc_descs: Sequence[str],
) -> Dict[str, Any]:
    """整理当前方案的证据层级，但不在预处理阶段拼 prompt。

    E1: baseline/background + chronic + medication on admission
    E2 add: acute presentation + physical examination
    E3 add: diagnoses + procedures
    safety: allergies，单独保存，后续可在所有 cumulative stages 中保持可见

    这里保留的是“原始证据组件”，不是硬 stage label，也不使用 prescription time
    去反推某条证据发生在哪一天。
    """
    bg = (text_row or {}).get("bg_text", {}) or {}
    aux = (text_row or {}).get("aux_text", {}) or {}
    demo = default_demo(text_row)

    return {
        "E1": {
            "background": {
                "demographics": demo,
                "social_history": normalize_id(bg.get("social_history", "")),
                "family_history": normalize_id(bg.get("family_history", "")),
            },
            "chronic": normalize_id(bg.get("past_medical_history", "")),
            "med0": normalize_id(aux.get("medications_on_admission", "")),
        },
        "E2_add": {
            "acute": {
                "chief_complaint": normalize_id(bg.get("chief_complaint", "")),
                "history_of_present_illness": normalize_id(bg.get("history_of_present_illness", "")),
            },
            "exam": normalize_id(bg.get("physical_exam", "")),
        },
        "E3_add": {
            "diagnoses": [
                {"code": c, "description": d}
                for c, d in zip(diag_codes, diag_descs)
            ],
            "procedures": [
                {"code": c, "description": d}
                for c, d in zip(proc_codes, proc_descs)
            ],
        },
        "safety": {
            "allergies": normalize_id(bg.get("allergies", "")),
        },
        "stage_semantics": {
            "cumulative": ["E1", "E1+E2_add", "E1+E2_add+E3_add"],
            "safety_policy": "allergies are stored separately and may remain visible at every cumulative stage",
        },
    }


# -----------------------------------------------------------------------------
# 6b. Eight-view availability and target-independent med0 identity mapping
# -----------------------------------------------------------------------------

EVIDENCE_VIEW_ORDER = ("bg", "chronic", "acute", "exam", "med0", "safety", "d", "p")
EVIDENCE_METADATA_VERSION = 1
_MISSING_TEXT = {
    "", "-", "--", "n/a", "na", "nan", "null", "missing", "unknown",
    "not available", "not documented", "not recorded", "not assessed",
    "unable to obtain", "[missing]", "<missing>", "[unknown]",
}


def _source_text(value: Any) -> str:
    """Do not turn Python None / NaN into an apparently observed string."""
    if value is None or value is pd.NA:
        return ""
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return ""
    if isinstance(value, (list, tuple)):
        return "\n".join(_source_text(x) for x in value if _source_text(x))
    return str(value).strip()


def _match_text(value: Any) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", _source_text(value)).casefold()).strip()


def _has_source_content(value: Any) -> bool:
    if isinstance(value, dict):
        return any(_has_source_content(x) for x in value.values())
    if isinstance(value, (list, tuple)):
        return any(_has_source_content(x) for x in value)
    # Literal 'None', NKDA, and explicit negative findings are informative.
    return _match_text(value).strip(" .;:") not in _MISSING_TEXT


def _med0_source(text_row: Optional[Dict[str, Any]]) -> Tuple[str, str, str]:
    raw = _source_text(((text_row or {}).get("aux_text", {}) or {}).get("medications_on_admission"))
    cleaned = re.sub(
        r"^\s*(?:medications?\s+on\s+admission|home\s+medications?|medications?)\s*:\s*",
        "", raw, flags=re.I,
    ).strip()
    normalized = _match_text(cleaned).strip(" .;:")
    if not normalized:
        return raw, cleaned, "missing"
    if normalized in _MISSING_TEXT:
        return raw, cleaned, "unknown"
    if re.fullmatch(
        r"(?:none|nil|no medications?|no home medications?|no current medications?|"
        r"no medications? (?:on admission|at home)|not on (?:any )?medications?|"
        r"takes? no medications?)", normalized,
    ):
        return raw, cleaned, "explicit_none"
    return raw, cleaned, "present"


def build_view_availability(
    text_row: Optional[Dict[str, Any]], diag_codes: Sequence[str], proc_codes: Sequence[str],
) -> Dict[str, Any]:
    """Source availability, NOT timestamp availability or clinical positivity.

    The field membership must agree with the eight-view cache prompts. Structural
    views remain available with codes even when descriptions/text are absent.
    """
    bg = (text_row or {}).get("bg_text", {}) or {}
    demo = default_demo(text_row)
    _, _, med0_status = _med0_source(text_row)
    availability = {
        "bg": _has_source_content([demo.get("age"), demo.get("sex"),
                                   bg.get("social_history"), bg.get("family_history")]),
        "chronic": _has_source_content(bg.get("past_medical_history")),
        "acute": _has_source_content([bg.get("chief_complaint"), bg.get("history_of_present_illness")]),
        "exam": _has_source_content(bg.get("physical_exam")),
        "med0": med0_status in {"present", "explicit_none"},
        "safety": _has_source_content(bg.get("allergies")),
        "d": any(_has_source_content(x) for x in diag_codes),
        "p": any(_has_source_content(x) for x in proc_codes),
    }
    return {
        "view_order": list(EVIDENCE_VIEW_ORDER),
        "view_mask": [int(availability[v]) for v in EVIDENCE_VIEW_ORDER],
        "view_availability": availability,
        "view_mask_semantics": "1=source information observed, including explicit negatives; not a temporal mask",
        "evidence_metadata_version": EVIDENCE_METADATA_VERSION,
    }


class Med0NameMapper:
    """Conservative lexical identity mapping; never consult current target labels.

    Canonical names and optional externally supplied aliases are matched with
    word boundaries, longest first. Ambiguous aliases are quarantined BEFORE
    projecting to the task vocabulary. No fuzzy matching, dose/salt inference,
    or automatic inference of unmentioned combination ingredients is performed.
    Lexical matches do not establish a clinically verified reconciliation list.
    """

    _uncertain_context = re.compile(
        r"\b(?:not\s+(?:currently\s+)?taking|no\s+longer|stopped|discontinued|held|hold|"
        r"withheld|refused|denies|allergic|allergy|previously|formerly|used\s+to|"
        r"non[- ]?compliant|nonadherent|not\s+on|without|no|off|unclear|unsure)\b", re.I,
    )
    _dose_word = re.compile(
        r"\b(?:mg|mcg|ug|g|kg|ml|l|meq|mmol|iu|units?|tablets?|tabs?|capsules?|caps?|"
        r"po|oral|orally|iv|im|sc|sq|subcutaneous|inhaled|topical|intravenous|"
        r"daily|qd|qday|bid|tid|qid|qhs|qam|qpm|prn|qod|once|twice|three|four|"
        r"times?|per|day|days|hours?|hourly|weekly|week|monthly|month|morning|night|"
        r"bedtime|every|as|needed|with|food|and|plus|take|takes|taking|by|mouth|"
        r"dose|dosage|puffs?|drops?|patch(?:es)?|suppositor(?:y|ies)|sprays?|"
        r"one|two|half|each|at|a|an|the|of|to|q\d+h|q\d+hr)\b", re.I,
    )

    def __init__(
        self, db2name: Dict[str, str], med_voc: Voc, aliases_csv: Optional[Path] = None,
    ) -> None:
        self.db2name = dict(db2name)
        self.med_voc = med_voc
        self.aliases: Dict[str, Set[str]] = {}
        self.alias_sources: Dict[str, Set[str]] = {}
        for dbid, name in db2name.items():
            self._add_alias(name, dbid, "canonical_name")
        if aliases_csv is not None:
            alias_df = pd.read_csv(aliases_csv, dtype="string").fillna("")
            alias_df.columns = [str(x).strip().lower() for x in alias_df.columns]
            if not {"alias", "drugbank_id"}.issubset(alias_df.columns):
                raise ValueError("med0 aliases CSV requires alias and drugbank_id columns")
            for row in alias_df.to_dict(orient="records"):
                dbid = normalize_id(row["drugbank_id"]).upper()
                if dbid not in db2name:
                    raise ValueError(f"med0 alias refers to an unknown DrugBank ID: {dbid}")
                self._add_alias(row["alias"], dbid, "external_alias")
        ordered = sorted(self.aliases, key=lambda x: (-len(x), x))
        self.pattern = re.compile(
            r"(?<!\w)(?:" + "|".join(re.escape(x) for x in ordered) + r")(?!\w)"
        ) if ordered else None
        self.stats = {
            "canonical_drugbank_ids": len(db2name),
            "alias_count": len(self.aliases),
            "ambiguous_alias_count": sum(len(x) > 1 for x in self.aliases.values()),
            "external_aliases_csv": str(aliases_csv) if aliases_csv is not None else None,
            "policy": "case-insensitive boundary matching; longest first; ambiguity before vocab filtering; no target-label lookup",
        }

    def _add_alias(self, alias: Any, dbid: str, source: str) -> None:
        key = _match_text(alias)
        if not _has_source_content(key) or key in {"none", "nil"}:
            return
        self.aliases.setdefault(key, set()).add(dbid)
        self.alias_sources.setdefault(key, set()).add(source)

    @classmethod
    def _residual_has_unmapped_content(cls, residual: str) -> bool:
        residue = re.sub(r"\d+(?:\.\d+)?(?:/\d+)?", " ", residual)
        residue = cls._dose_word.sub(" ", residue)
        return bool(re.search(r"[^\W\d_]", residue, flags=re.UNICODE))

    def map_text(self, text_row: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        raw, cleaned, source_status = _med0_source(text_row)
        resolved: Set[str] = set()
        mentions: List[Dict[str, Any]] = []
        unmapped: List[Dict[str, str]] = []
        if source_status == "present":
            # Commas are retained: canonical names can contain punctuation.
            segments = [x.strip() for x in re.split(r"[\n;]+", cleaned) if x.strip()]
            for segment in segments:
                normalized = _match_text(segment)
                matches = list(self.pattern.finditer(normalized)) if self.pattern else []
                context_uncertain = bool(self._uncertain_context.search(normalized)) or "?" in normalized
                residual = list(normalized)
                for match in matches:
                    alias = match.group(0)
                    candidates = sorted(self.aliases[alias])
                    status = "context_uncertain" if context_uncertain else (
                        "matched" if len(candidates) == 1 else "ambiguous"
                    )
                    mentions.append({
                        "segment": segment, "matched_alias": alias,
                        "normalized_span": [match.start(), match.end()],
                        "candidate_drugbank_ids": candidates, "status": status,
                        "alias_sources": sorted(self.alias_sources[alias]),
                    })
                    if status == "matched":
                        resolved.add(candidates[0])
                    residual[match.start():match.end()] = " " * (match.end() - match.start())
                leftover = "".join(residual).strip()
                if not matches or self._residual_has_unmapped_content(leftover):
                    unmapped.append({"segment": segment, "residual": leftover})

        in_vocab = sorted((d for d in resolved if d in self.med_voc.word2idx),
                          key=lambda d: self.med_voc.word2idx[d])
        out_of_vocab = sorted(resolved - set(in_vocab))
        ambiguous = [x for x in mentions if x["status"] == "ambiguous"]
        uncertain = [x for x in mentions if x["status"] == "context_uncertain"]
        if source_status != "present":
            mapping_status = {"missing": "no_source", "unknown": "source_unknown",
                              "explicit_none": "explicit_none"}[source_status]
        elif ambiguous or uncertain:
            mapping_status = "review_required"
        elif unmapped:
            mapping_status = "partially_mapped" if resolved else "unmapped"
        else:
            mapping_status = "fully_mapped" if resolved else "unmapped"
        complete = mapping_status in {"fully_mapped", "explicit_none"}
        med_ids = [int(self.med_voc.word2idx[d]) for d in in_vocab]
        return {
            "text": raw, "source_status": source_status,
            "source_available": source_status in {"present", "explicit_none"},
            "drugbank_ids": in_vocab, "med_ids": med_ids,
            "drug_names": [self.db2name[d] for d in in_vocab],
            "all_resolved_drugbank_ids": sorted(resolved),
            "out_of_vocab_drugbank_ids": out_of_vocab,
            "mapping_status": mapping_status, "mapping_complete": complete,
            "novel_eval_eligible": complete,
            "matched_mentions": mentions, "unmapped_fragments": unmapped,
            "ambiguous_mention_count": len(ambiguous),
            "context_uncertain_mention_count": len(uncertain),
            "mapping_method": "lexical_dictionary_v1",
            "mapping_caveat": "identity matching only; not clinically verified medication reconciliation",
        }



def save_evidence_metadata_audit(
    aligned_rows: Sequence[Dict[str, Any]], out_dir: Path, mapper: Med0NameMapper,
) -> Dict[str, Any]:
    """Stream med0 audit CSV to avoid a second large in-memory list."""
    started = time.perf_counter()
    fragments: Counter = Counter()
    view_counts: Counter = Counter()
    source_counts: Counter = Counter()
    mapping_counts: Counter = Counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_path = out_dir / "med0_mapping_audit.csv"
    fieldnames = [
        "patient_id", "hadm_id", "source_status", "mapping_status",
        "mapping_complete", "med0_text", "med0_med_ids", "med0_drugbank_ids",
        "out_of_vocab_drugbank_ids", "matched_mentions", "unmapped_fragments",
    ]
    with audit_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for index, row in enumerate(aligned_rows, start=1):
            med0 = row["med0"]
            for view, observed in zip(EVIDENCE_VIEW_ORDER, row["view_mask"]):
                view_counts[view] += int(observed)
            source_counts[med0["source_status"]] += 1
            mapping_counts[med0["mapping_status"]] += 1
            for item in med0["unmapped_fragments"]:
                fragments[item["segment"]] += 1
            writer.writerow({
                "patient_id": row["patient_id"],
                "hadm_id": row["hadm_id"],
                "source_status": med0["source_status"],
                "mapping_status": med0["mapping_status"],
                "mapping_complete": med0["mapping_complete"],
                "med0_text": med0["text"],
                "med0_med_ids": json.dumps(med0["med_ids"]),
                "med0_drugbank_ids": json.dumps(med0["drugbank_ids"]),
                "out_of_vocab_drugbank_ids": json.dumps(med0["out_of_vocab_drugbank_ids"]),
                "matched_mentions": json.dumps(med0["matched_mentions"], ensure_ascii=False),
                "unmapped_fragments": json.dumps(med0["unmapped_fragments"], ensure_ascii=False),
            })
            if index % 10000 == 0:
                log_progress(
                    f"    [7d/7] med0 audit: {index:,}/{len(aligned_rows):,} visits "
                    f"(elapsed={time.perf_counter() - started:.1f}s)"
                )

    pd.DataFrame(
        [{"segment": segment, "count": count} for segment, count in fragments.most_common()],
        columns=["segment", "count"],
    ).to_csv(out_dir / "med0_unmapped_fragments.csv", index=False)
    stats = {
        "version": EVIDENCE_METADATA_VERSION, "view_order": list(EVIDENCE_VIEW_ORDER),
        "view_available_visit_counts": {v: int(view_counts[v]) for v in EVIDENCE_VIEW_ORDER},
        "med0_source_status_counts": dict(source_counts),
        "med0_mapping_status_counts": dict(mapping_counts),
        "med0_novel_eval_eligible_visits": sum(int(r["med0"]["novel_eval_eligible"]) for r in aligned_rows),
        "med0_dictionary": mapper.stats,
        "note": "Partial/unmapped med0 must not be treated as an empty home-medication set in strict novel-medication evaluation.",
    }
    write_json(out_dir / "evidence_metadata_stats.json", stats)
    log_progress(
        f"    [7d/7] med0 audit complete: {len(aligned_rows):,} visits "
        f"(elapsed={time.perf_counter() - started:.1f}s)"
    )
    return stats






# -----------------------------------------------------------------------------
# 7. Baseline-compatible records + rich records/aligned JSONL
# -----------------------------------------------------------------------------

def build_records_final(
    df: pd.DataFrame,
    diag_voc: Voc,
    med_voc: Voc,
    pro_voc: Voc,
    progress_every_patients: int = 1000,
) -> List[List[List[List[int]]]]:
    """传统 baseline 兼容格式：[diag_ids, proc_ids, med_ids]。

    使用单次 groupby 遍历患者，避免旧实现中每位患者都重新扫描全表。
    """
    started = time.perf_counter()
    records: List[List[List[List[int]]]] = []
    grouped = df.groupby("patient_id", sort=False, dropna=False)
    total_patients = grouped.ngroups
    total_visits = len(df)
    processed_visits = 0

    for patient_index, (patient_id, item_df) in enumerate(grouped, start=1):
        patient: List[List[List[int]]] = []
        for row in item_df.itertuples(index=False):
            diag_raw = code_list(row.ICD_CODE)
            proc_raw = code_list(row.PRO_CODE)
            med_raw = code_list(row.drugbank_id)
            patient.append([
                [diag_voc.word2idx[x] for x in diag_raw],
                [pro_voc.word2idx[x] for x in proc_raw],
                [med_voc.word2idx[x] for x in med_raw],
            ])
        records.append(patient)
        processed_visits += len(item_df)
        if progress_every_patients > 0 and (
            patient_index % progress_every_patients == 0 or patient_index == total_patients
        ):
            log_progress(
                f"    [7a/7] records_final: patients={patient_index:,}/{total_patients:,}; "
                f"visits={processed_visits:,}/{total_visits:,}; "
                f"elapsed={time.perf_counter() - started:.1f}s"
            )
    return records






def build_rich_and_aligned_text(
    df: pd.DataFrame,
    text_rows: Dict[Key, Dict[str, Any]],
    event_map: Dict[Key, List[Dict[str, Any]]],
    diag_voc: Voc,
    med_voc: Voc,
    pro_voc: Voc,
    db2name: Dict[str, str],
    med0_mapper: Optional[Med0NameMapper] = None,
    progress_every_patients: int = 500,
) -> Tuple[List[List[Dict[str, Any]]], List[Dict[str, Any]], pd.DataFrame]:
    """Build rich records and aligned text rows in patient/admission order.

    Optimizations:
      * groupby once instead of filtering the entire DataFrame per patient;
      * itertuples instead of iterrows;
      * shallow history snapshots because historical inner lists are append-only;
      * periodic progress output.
    """
    started = time.perf_counter()
    records_rich: List[List[Dict[str, Any]]] = []
    aligned_rows: List[Dict[str, Any]] = []
    key_rows: List[Dict[str, Any]] = []
    if med0_mapper is None:
        med0_mapper = Med0NameMapper(db2name, med_voc)

    grouped = df.groupby("patient_id", sort=False, dropna=False)
    total_patients = grouped.ngroups
    total_visits = len(df)
    processed_visits = 0

    for patient_index, (patient_id, item_df) in enumerate(grouped, start=1):
        patient_visits: List[Dict[str, Any]] = []
        history_diag_codes: List[List[str]] = []
        history_proc_codes: List[List[str]] = []
        history_drugbank_ids: List[List[str]] = []
        history_med_names: List[List[str]] = []
        history_diag_descs: List[List[str]] = []
        history_proc_descs: List[List[str]] = []

        patient_id_norm = normalize_id(patient_id)
        for visit_index, row in enumerate(item_df.itertuples(index=False)):
            hadm_id = normalize_id(row.hadm_id)
            key = (patient_id_norm, hadm_id)
            text_row = text_rows.get(key)

            diag_raw = code_list(row.ICD_CODE)
            proc_raw = code_list(row.PRO_CODE)
            med_raw = code_list(row.drugbank_id)
            diag_ids = [diag_voc.word2idx[x] for x in diag_raw]
            proc_ids = [pro_voc.word2idx[x] for x in proc_raw]
            med_ids = [med_voc.word2idx[x] for x in med_raw]
            med_names = [db2name[x] for x in med_raw]
            diag_descs = descs_for_codes(text_row, "diag", diag_raw)
            proc_descs = descs_for_codes(text_row, "proc", proc_raw)
            med_events = event_map.get(key, [])
            timed_med_raw = {
                dbid for event in med_events for dbid in event.get("drugbank_ids", [])
            }
            untimed_med_raw = [dbid for dbid in med_raw if dbid not in timed_med_raw]
            evidence = build_evidence_components(
                text_row, diag_raw, diag_descs, proc_raw, proc_descs
            )
            view_metadata = build_view_availability(text_row, diag_raw, proc_raw)
            med0_metadata = med0_mapper.map_text(text_row)
            med0_mask = [0] * len(med_voc.idx2word)
            for med_id in med0_metadata["med_ids"]:
                med0_mask[med_id] = 1

            admittime = normalize_id(getattr(row, "admittime", ""))
            dischtime = normalize_id(getattr(row, "dischtime", ""))
            procedure_events = list(getattr(row, "procedure_events", []) or [])
            temporal_coverage = (
                float((len(med_raw) - len(untimed_med_raw)) / len(med_raw)) if med_raw else 0.0
            )
            has_text = bool(text_row)

            rich_visit = {
                "patient_id": as_int_or_str(patient_id),
                "hadm_id": as_int_or_str(hadm_id),
                "visit_index": int(visit_index),
                "admittime": admittime,
                "dischtime": dischtime,
                "diag": diag_ids,
                "proc": proc_ids,
                "med": med_ids,
                "diag_raw": diag_raw,
                "proc_raw": proc_raw,
                "med_raw": med_raw,
                "med_names": med_names,
                "medication_events": med_events,
                "procedure_events": procedure_events,
                "untimed_med_raw": untimed_med_raw,
                "temporal_coverage": temporal_coverage,
                "has_text": has_text,
                **view_metadata,
                "med0": med0_metadata,
                "med0_mask": med0_mask,
            }
            patient_visits.append(rich_visit)

            aligned = {
                "patient_id": patient_id_norm,
                "hadm_id": hadm_id,
                "visit_index": int(visit_index),
                "chartdate": normalize_id((text_row or {}).get("chartdate", ""))
                or admittime[:10],
                "demo": default_demo(text_row),
                "history": {
                    # The inner lists are append-only and never mutated after append.
                    # Shallow copies preserve JSON content while avoiding deep-copy cost.
                    "diag_visits": list(history_diag_codes),
                    "proc_visits": list(history_proc_codes),
                    "med_visits": list(history_drugbank_ids),
                    "med_name_visits": list(history_med_names),
                    "diag_desc_visits": list(history_diag_descs),
                    "proc_desc_visits": list(history_proc_descs),
                },
                "current": {
                    "diag_codes": diag_raw,
                    "proc_codes": proc_raw,
                    "med_codes": med_raw,
                    "med_names": med_names,
                    "diag_descs": diag_descs,
                    "proc_descs": proc_descs,
                    "procedure_events": procedure_events,
                    "diag_ids": diag_ids,
                    "proc_ids": proc_ids,
                    "med_ids": med_ids,
                    "medication_events": med_events,
                    "untimed_med_codes": untimed_med_raw,
                },
                "bg_text": (text_row or {}).get("bg_text", {}) or {},
                "bg_meta": (text_row or {}).get("bg_meta", {}) or {},
                "aux_text": (text_row or {}).get("aux_text", {}) or {},
                "source_meta": (text_row or {}).get("source_meta", {}) or {},
                "evidence_components": evidence,
                **view_metadata,
                "med0": med0_metadata,
                "med0_mask": med0_mask,
                "task_meta": {
                    "patient_index": int(patient_index - 1),
                    "source_text_line_no": int((text_row or {}).get("_source_line_no", -1)),
                    "admittime": admittime,
                    "dischtime": dischtime,
                    "has_text": has_text,
                    "medication_label_space": "DrugBank entity",
                    "prescription_time_field": "MIMIC-IV prescriptions.STARTTIME",
                    "temporal_supervision": (
                        "static FLAME labels + first STARTTIME side-car; missing times are masked"
                    ),
                    "temporal_coverage": temporal_coverage,
                },
            }
            aligned_rows.append(aligned)
            key_rows.append({
                "patient_index": int(patient_index - 1),
                "patient_id": patient_id_norm,
                "hadm_id": hadm_id,
                "visit_index": int(visit_index),
                "admittime": admittime,
                "dischtime": dischtime,
                "has_text": has_text,
                "n_med_events": int(len(med_events)),
                "n_medications": int(len(med_raw)),
            })

            history_diag_codes.append(diag_raw)
            history_proc_codes.append(proc_raw)
            history_drugbank_ids.append(med_raw)
            history_med_names.append(med_names)
            history_diag_descs.append(diag_descs)
            history_proc_descs.append(proc_descs)

        records_rich.append(patient_visits)
        processed_visits += len(item_df)
        if progress_every_patients > 0 and (
            patient_index % progress_every_patients == 0 or patient_index == total_patients
        ):
            log_progress(
                f"    [7b/7] rich/aligned: patients={patient_index:,}/{total_patients:,}; "
                f"visits={processed_visits:,}/{total_visits:,}; "
                f"elapsed={time.perf_counter() - started:.1f}s"
            )

    return records_rich, aligned_rows, pd.DataFrame(key_rows)






# -----------------------------------------------------------------------------
# 8. DDI / EHR graph / BRICS（均在 DrugBank entity 空间）
# -----------------------------------------------------------------------------



def build_drugbank_ddi_matrices(
    med_voc: Voc,
    ddi_file: Path,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """按 FLAME 公开代码构造 adverse DDI 和 type=9 synergy 图。"""
    ddi_df = pd.read_csv(ddi_file)
    required = {"drug1", "drug2", "type"}
    missing = required - set(ddi_df.columns)
    if missing:
        raise ValueError(f"ddi_data_all.csv 缺少列: {sorted(missing)}")

    n = len(med_voc.idx2word)
    adverse = np.zeros((n, n), dtype=np.float64)
    synergy = np.zeros((n, n), dtype=np.float64)

    for _, row in ddi_df.iterrows():
        d1 = normalize_id(row["drug1"])
        d2 = normalize_id(row["drug2"])
        try:
            interaction_type = int(row["type"])
        except (TypeError, ValueError):
            continue
        if d1 not in med_voc.word2idx or d2 not in med_voc.word2idx or d1 == d2:
            continue
        i, j = med_voc.word2idx[d1], med_voc.word2idx[d2]
        if interaction_type in ADVERSE_DDI_TYPES:
            adverse[i, j] = adverse[j, i] = 1.0
        elif interaction_type == SYNERGISTIC_DDI_TYPE:
            synergy[i, j] = synergy[j, i] = 1.0

    return adverse, synergy, {
        "adverse_types": sorted(ADVERSE_DDI_TYPES),
        "synergistic_type": int(SYNERGISTIC_DDI_TYPE),
        "adverse_undirected_edges": int(np.sum(adverse) / 2),
        "synergy_undirected_edges": int(np.sum(synergy) / 2),
    }



def build_ehr_adjacency(records: List[List[List[List[int]]]], med_voc_size: int) -> np.ndarray:
    ehr_adj = np.zeros((med_voc_size, med_voc_size), dtype=np.float64)
    for patient in records:
        for admission in patient:
            med_set = admission[2]
            for pos_i, med_i in enumerate(med_set):
                for pos_j, med_j in enumerate(med_set):
                    if pos_j <= pos_i or med_i == med_j:
                        continue
                    ehr_adj[med_i, med_j] = 1.0
                    ehr_adj[med_j, med_i] = 1.0
    return ehr_adj



def filter_db2smiles_for_vocab(db2smiles: Dict[str, List[str]], med_voc: Voc) -> Dict[str, List[str]]:
    missing = [dbid for dbid in med_voc.word2idx if dbid not in db2smiles]
    if missing:
        raise ValueError(f"最终 medication vocabulary 中仍有 {len(missing)} 个 DBID 缺少 SMILES: {missing[:10]}")
    return {med_voc.idx2word[i]: db2smiles[med_voc.idx2word[i]] for i in range(len(med_voc.idx2word))}



def build_brics_mask(
    db2smiles: Dict[str, List[str]],
    med_voc: Voc,
) -> Tuple[np.ndarray, List[str], Dict[str, Any]]:
    """与 SafeDrug/FLAME 风格一致的 DrugBank medication -> BRICS substructure mask。"""
    try:
        from rdkit import Chem
        from rdkit.Chem import BRICS
    except ImportError as exc:
        raise RuntimeError("RDKit is required; install rdkit or use --skip-ddi-mask") from exc

    fractions: List[Set[str]] = []
    invalid_smiles = 0
    for i in range(len(med_voc.idx2word)):
        dbid = med_voc.idx2word[i]
        fragments: Set[str] = set()
        for smiles in db2smiles[dbid]:
            try:
                mol = Chem.MolFromSmiles(smiles)
                if mol is None:
                    invalid_smiles += 1
                    continue
                fragments.update(BRICS.BRICSDecompose(mol))
            except Exception:
                invalid_smiles += 1
        fractions.append(fragments)

    substructures = sorted({frac for fs in fractions for frac in fs})
    index = {frac: j for j, frac in enumerate(substructures)}
    mask = np.zeros((len(fractions), len(substructures)), dtype=np.float64)
    for i, fs in enumerate(fractions):
        for frac in fs:
            mask[i, index[frac]] = 1.0
    return mask, substructures, {
        "shape": [int(mask.shape[0]), int(mask.shape[1])],
        "nonzero_entries": int(np.count_nonzero(mask)),
        "invalid_smiles_count": int(invalid_smiles),
        "row_order": "med_voc.idx2word integer index order",
        "column_order": "sorted BRICS fragment strings",
    }



# -----------------------------------------------------------------------------
# 9. 输出表 / split / stats
# -----------------------------------------------------------------------------

def build_structured_aligned_rows(
    records_rich: Sequence[Sequence[Dict[str, Any]]],
    progress_every_patients: int = 1000,
) -> List[Dict[str, Any]]:
    started = time.perf_counter()
    rows: List[Dict[str, Any]] = []
    total_patients = len(records_rich)
    total_visits = sum(len(patient) for patient in records_rich)
    processed = 0
    for patient_index, patient in enumerate(records_rich, start=1):
        for visit in patient:
            rows.append({
                "patient_index": int(patient_index - 1),
                "patient_id": normalize_id(visit["patient_id"]),
                "hadm_id": normalize_id(visit["hadm_id"]),
                "visit_index": int(visit["visit_index"]),
                "admittime": normalize_id(visit.get("admittime", "")),
                "dischtime": normalize_id(visit.get("dischtime", "")),
                "diag_codes": list(visit["diag_raw"]),
                "proc_codes": list(visit["proc_raw"]),
                "procedure_events": list(visit.get("procedure_events", [])),
                "med_codes": list(visit["med_raw"]),
                "med_names": list(visit["med_names"]),
                "diag_ids": list(visit["diag"]),
                "proc_ids": list(visit["proc"]),
                "med_ids": list(visit["med"]),
                "medication_events": list(visit["medication_events"]),
                "untimed_med_codes": list(visit.get("untimed_med_raw", [])),
                "temporal_coverage": float(visit.get("temporal_coverage", 0.0)),
                "has_text": bool(visit.get("has_text", False)),
            })
        processed += len(patient)
        if progress_every_patients > 0 and (
            patient_index % progress_every_patients == 0 or patient_index == total_patients
        ):
            log_progress(
                f"    [7e/7] structured rows: patients={patient_index:,}/{total_patients:,}; "
                f"visits={processed:,}/{total_visits:,}; "
                f"elapsed={time.perf_counter() - started:.1f}s"
            )
    return rows






def write_structured_csv(rows: Sequence[Dict[str, Any]], path: Path) -> None:
    """Stream CSV rows to avoid duplicating the full table in memory."""
    started = time.perf_counter()
    ensure_parent(path)
    list_fields = (
        "diag_codes", "proc_codes", "procedure_events", "med_codes", "med_names",
        "diag_ids", "proc_ids", "med_ids", "medication_events", "untimed_med_codes",
    )
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for index, row in enumerate(rows, start=1):
            item = dict(row)
            for key in list_fields:
                item[key] = json.dumps(item.get(key, []), ensure_ascii=False)
            writer.writerow(item)
            if index % 10000 == 0:
                log_progress(
                    f"    [7f/7] structured CSV: {index:,}/{len(rows):,} rows "
                    f"(elapsed={time.perf_counter() - started:.1f}s)"
                )
    log_progress(
        f"    [7f/7] structured CSV complete: {len(rows):,} rows "
        f"(elapsed={time.perf_counter() - started:.1f}s)"
    )






def build_patient_split(records_rich: Sequence[Sequence[Dict[str, Any]]], seed: int, shuffle: bool) -> Dict[str, Any]:
    """MECBI/纵向任务更安全的 patient-level 4:1:1 split。"""
    patient_indices = list(range(len(records_rich)))
    if shuffle:
        rng = random.Random(int(seed))
        rng.shuffle(patient_indices)
    n = len(patient_indices)
    train_end = int(n * 2 / 3)
    val_end = train_end + int((n - train_end) / 2)
    return {
        "policy": "patient_level_4_1_1",
        "seed": int(seed),
        "shuffle": bool(shuffle),
        "train_patient_indices": patient_indices[:train_end],
        "val_patient_indices": patient_indices[train_end:val_end],
        "test_patient_indices": patient_indices[val_end:],
    }


def build_flame_row_split(key_df: pd.DataFrame) -> Dict[str, Any]:
    """复现 FLAME utils.load_data(): data4LLM 按当前行顺序直接 2/3, 1/6, 1/6 切分。"""
    n = len(key_df)
    split_point = int(n * 2 / 3)
    val_len = int((n - split_point) / 2)
    return {
        "policy": "flame_row_order_4_1_1",
        "train_row_indices": list(range(0, split_point)),
        "val_row_indices": list(range(split_point, split_point + val_len)),
        "test_row_indices": list(range(split_point + val_len, n)),
        "warning": "Row-level split is saved for FLAME reproduction. For new longitudinal models, patient-level split is safer against patient leakage.",
    }


def validate_output_key_order(
    records_rich: Sequence[Sequence[Dict[str, Any]]],
    aligned_rows: Sequence[Dict[str, Any]],
    key_df: pd.DataFrame,
) -> None:
    """Validate output order in one pass without materializing three full key lists."""
    rich_count = sum(len(patient) for patient in records_rich)
    if rich_count != len(aligned_rows) or rich_count != len(key_df):
        raise ValueError(
            "Output row count mismatch: "
            f"records_rich={rich_count}, aligned_rows={len(aligned_rows)}, key_df={len(key_df)}"
        )

    rich_iter = (
        (normalize_id(visit["patient_id"]), normalize_id(visit["hadm_id"]))
        for patient in records_rich for visit in patient
    )
    key_iter = key_df[["patient_id", "hadm_id"]].itertuples(index=False, name=None)
    for index, (rich_key, aligned_row, key_pair) in enumerate(
        zip(rich_iter, aligned_rows, key_iter), start=1
    ):
        text_key = (
            normalize_id(aligned_row["patient_id"]),
            normalize_id(aligned_row["hadm_id"]),
        )
        file_key = (normalize_id(key_pair[0]), normalize_id(key_pair[1]))
        if rich_key != text_key or rich_key != file_key:
            raise ValueError(
                f"Output order mismatch at row {index}: "
                f"records_rich={rich_key}, aligned_rows={text_key}, task_keys={file_key}"
            )





def build_stats(
    structured_before_text: pd.DataFrame,
    final_df: pd.DataFrame,
    key_df: pd.DataFrame,
    text_rows: Dict[Key, Dict[str, Any]],
    text_stats: Dict[str, Any],
    text_alignment_stats: Dict[str, Any],
    med_voc: Voc,
    diag_voc: Voc,
    pro_voc: Voc,
    mapping_stats: Dict[str, Any],
    combine_stats: Dict[str, Any],
    db2smiles_stats: Dict[str, Any],
    temporal_stats: Dict[str, Any],
    prescription_audit_stats: Dict[str, Any],
    ddi_stats: Optional[Dict[str, Any]],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    raw_keys = final_visit_key_set(structured_before_text)
    final_keys = final_visit_key_set(final_df)
    text_keys = set(text_rows.keys())
    return {
        "dataset": "MIMIC-IV",
        "medication_label_space": "DrugBank entity",
        "source": {
            "structured_logic": (
                "MIMIC-III V5-equivalent MAIN prescription filtering; NDC[:-2] -> ndc2db_all.csv "
                "-> DrugBank ID; FLAME inclusive Top-K; DrugBank SMILES filtering; iterative "
                "admission intersection and diagnosis/procedure occurrence >5. MIMIC-IV-specific "
                "adaptations are STARTTIME, lowercase prescription schema, ICD_VERSION prefix, "
                "and procedure CHARTDATE audit."
            ),
            "text_logic": "MIMIC-IV DS-primary/AD-supplement extracted JSONL; alignment by (subject_id,hadm_id)",
            "prescriptions_csv": str(args.prescriptions_csv),
            "diagnoses_csv": str(args.diagnoses_csv),
            "procedures_csv": str(args.procedures_csv),
            "admissions_csv": str(args.admissions_csv),
            "ndc2db_csv": str(args.ndc2db_csv),
            "drugbank_info_csv": str(args.drugbank_info_csv),
            "drugbank2name_csv": str(args.drugbank2name_csv),
            "text_jsonl": str(args.text_jsonl),
            "notes_csv_for_audit": str(args.notes_csv),
            "text_cohort_policy": args.text_cohort_policy,
            "final_min_visits": int(args.final_min_visits),
            "event_granularity": args.event_granularity,
            "flame_top_k_argument": int(args.flame_top_k),
            "exact_flame_topk_inclusive": bool(args.exact_flame_topk),
            "min_code_occurrences_strict_gt": int(args.min_code_occurrences),
            "require_procedure_visit_intersection": bool(args.require_procedure),
            "prescription_time_field": "MIMIC-IV prescriptions.STARTTIME",
            "prescription_stop_time_field": "MIMIC-IV prescriptions.STOPTIME (audit only)",
            "prescription_source_identifiers": ["PHARMACY_ID", "POE_ID", "POE_SEQ", "ROW_ID (generated source row index)"],
            "prescription_time_semantics": "STARTTIME is prescription order start time; it is not guaranteed to be first administration. STOPTIME is retained for audit only and never changes static labels or first-start event assignment.",
        },
        **mapping_stats,
        **combine_stats,
        **db2smiles_stats,
        **text_stats,
        **text_alignment_stats,
        "structured_visits_before_text_alignment": int(len(structured_before_text)),
        "structured_patients_before_text_alignment": int(structured_before_text["patient_id"].nunique()),
        "structured_visits_missing_extracted_text": int(len(raw_keys - text_keys)),
        "final_task_visits": int(len(final_df)),
        "final_task_patients": int(final_df["patient_id"].nunique()),
        "final_task_visits_with_text": int(key_df["has_text"].sum()) if not key_df.empty else 0,
        "text_visits_not_in_final_task": int(len(text_keys - final_keys)),
        "diag_vocab_size": int(len(diag_voc.idx2word)),
        "med_vocab_size": int(len(med_voc.idx2word)),
        "proc_vocab_size": int(len(pro_voc.idx2word)),
        "prescription_source_audit": prescription_audit_stats,
        "temporal": temporal_stats,
        "ddi": ddi_stats,
    }



# -----------------------------------------------------------------------------
# 10. 主流程
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[2] / "data" / "mimic4"
    data_root = root / "raw"
    mapping_dir = root / "mapping"
    task_dir = root / "processed"
    output_dir = task_dir / "auxiliary"

    parser = argparse.ArgumentParser(
        description="MIMIC-IV V5: FLAME-compatible DrugBank labels + MECBI text + STARTTIME events"
    )
    parser.add_argument("--data-root", type=Path, default=data_root)
    parser.add_argument("--mapping-dir", type=Path, default=mapping_dir)
    parser.add_argument("--prescriptions-csv", type=Path, default=None)
    parser.add_argument("--diagnoses-csv", type=Path, default=None)
    parser.add_argument("--procedures-csv", type=Path, default=None)
    parser.add_argument("--admissions-csv", type=Path, default=None)
    parser.add_argument("--ndc2db-csv", type=Path, default=None)
    parser.add_argument("--drugbank-info-csv", type=Path, default=None)
    parser.add_argument("--drugbank2name-csv", type=Path, default=None)
    parser.add_argument("--ddi-data-csv", type=Path, default=None)
    parser.add_argument("--med0-aliases-csv", type=Path, default=None,
                        help="Optional reviewed alias,drugbank_id CSV for admission medication identity mapping")
    parser.add_argument("--text-jsonl", type=Path, default=None,
                        help="MIMIC-IV optimized DS-primary/AD-supplement visit JSONL")
    parser.add_argument("--notes-csv", type=Path, default=None,
                        help="Optional raw MIMIC-IV discharge.csv used only for missing-text audit")

    parser.add_argument("--out-dir", type=Path, default=task_dir)
    parser.add_argument("--output-dir", type=Path, default=output_dir)
    parser.add_argument("--out-aligned-jsonl", type=Path, default=None)
    parser.add_argument("--text-cohort-policy", choices=["intersection", "structured-all"], default="intersection")
    parser.add_argument("--final-min-visits", type=int, default=1)
    parser.add_argument("--flame-top-k", type=int, default=200)
    parser.add_argument("--exact-flame-topk", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--min-code-occurrences", type=int, default=5)
    parser.add_argument("--event-granularity", choices=["day", "timestamp"], default="day")
    parser.add_argument("--seed", type=int, default=1203)
    parser.add_argument("--shuffle-patient-split", action="store_true")
    parser.add_argument("--primary-split", choices=["patient", "flame-row"], default="patient")
    parser.add_argument("--allow-no-procedure", dest="require_procedure", action="store_false",
                        help="Sensitivity option; default requires procedure intersection as in MIMIC-III V5")
    parser.set_defaults(require_procedure=True)
    parser.add_argument("--skip-ddi", action="store_true")
    parser.add_argument("--skip-ddi-mask", action="store_true")

    args = parser.parse_args()
    args.prescriptions_csv = args.prescriptions_csv or (args.data_root / "hosp" / "prescriptions.csv")
    args.diagnoses_csv = args.diagnoses_csv or (args.data_root / "hosp" / "diagnoses_icd.csv")
    args.procedures_csv = args.procedures_csv or (args.data_root / "hosp" / "procedures_icd.csv")
    args.admissions_csv = args.admissions_csv or (args.data_root / "hosp" / "admissions.csv")
    args.ndc2db_csv = args.ndc2db_csv or (args.mapping_dir / "ndc2db_all.csv")
    args.drugbank_info_csv = args.drugbank_info_csv or (args.mapping_dir / "drugbank_drugs_info.csv")
    args.drugbank2name_csv = args.drugbank2name_csv or (args.mapping_dir / "drugbank2name.csv")
    args.ddi_data_csv = args.ddi_data_csv or (args.mapping_dir / "ddi_data_all.csv")
    args.text_jsonl = args.text_jsonl or (root / "processed" / "background.jsonl")
    args.notes_csv = args.notes_csv or (args.data_root / "note" / "discharge.csv")
    args.out_aligned_jsonl = args.out_aligned_jsonl or (args.out_dir / "visits.jsonl")

    args.out_voc = args.out_dir / "voc_final.pkl"
    args.out_records_final = args.out_dir / "records_final.pkl"
    args.out_records_rich = args.out_dir / "records_rich.pkl"
    args.out_structured_pkl = args.out_dir / "structured_task_aligned.pkl"
    args.out_structured_csv = args.out_dir / "structured_task_aligned.csv"
    args.out_structured_before_text_pkl = args.out_dir / "structured_before_text.pkl"
    args.out_structured_before_text_csv = args.out_dir / "structured_before_text.csv"
    args.out_structured_with_text_pkl = args.out_dir / "structured_with_text.pkl"
    args.out_structured_with_text_csv = args.out_dir / "structured_with_text.csv"
    args.out_structured_missing_text_pkl = args.out_dir / "structured_missing_text.pkl"
    args.out_structured_missing_text_csv = args.out_dir / "structured_missing_text.csv"
    args.out_missing_text_audit_csv = args.out_dir / "missing_text_audit.csv"
    args.out_task_keys_csv = args.out_dir / "task_visit_keys.csv"
    args.out_task_keys_pkl = args.out_dir / "task_visit_keys.pkl"
    args.out_split = args.out_dir / "split.pkl"
    args.out_split_patient = args.out_dir / "split_patient.pkl"
    args.out_split_flame = args.out_dir / "split_flame_row.pkl"
    args.out_stats = args.out_dir / "task_stats.json"
    args.out_drug_first = args.out_dir / "drug_first_starttime.csv"
    args.out_drug_lineage = args.out_dir / "drug_temporal_lineage.csv"
    args.out_drug_source_rows = args.out_dir / "drug_temporal_source_rows.csv"
    args.out_med_events = args.out_dir / "medication_events.jsonl"
    args.out_ddi = args.out_dir / "ddi_A_final.pkl"
    args.out_ddi_synergy = args.out_dir / "ddi_synergistic_A_final.pkl"
    args.out_ehr_adj = args.output_dir / "ehr_adj_final.pkl"
    args.out_db2smiles = args.output_dir / "db2SMILES.pkl"
    args.out_ddi_mask = args.output_dir / "ddi_mask_H.pkl"
    args.out_substructures = args.output_dir / "substructure_smiles.pkl"
    return args



def check_inputs(args: argparse.Namespace) -> None:
    required = [
        args.prescriptions_csv, args.diagnoses_csv, args.procedures_csv, args.admissions_csv,
        args.ndc2db_csv, args.drugbank_info_csv, args.drugbank2name_csv, args.text_jsonl,
    ]
    if not args.skip_ddi:
        required.append(args.ddi_data_csv)
    if args.med0_aliases_csv is not None:
        required.append(args.med0_aliases_csv)
    missing = [str(p) for p in required if p is not None and not Path(p).exists()]
    if missing:
        raise FileNotFoundError("Missing MIMIC-IV V5 DrugBank inputs:\n  " + "\n  ".join(missing))



def main() -> None:
    args = parse_args()
    check_inputs(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("[1/10] Load MIMIC-IV prescriptions; build V5-equivalent DrugBank static and STARTTIME branches...", flush=True)
    master_med = load_prescriptions_master(args.prescriptions_csv)
    admissions_meta = load_admissions_meta(args.admissions_csv)
    prescription_audit_stats = build_prescription_source_audit(master_med, admissions_meta)

    # Static branch: same as MIMIC-III V5. STARTTIME/STOPTIME/POE never participate in static labels.
    med_static = med_process_flame_static(master_med)
    multi_visit = process_visit_lg2(med_static)
    med_static = med_static.merge(multi_visit[["SUBJECT_ID"]], on="SUBJECT_ID", how="inner").reset_index(drop=True)
    med_static, static_mapping_stats = map_ndc_to_drugbank_static_flame(med_static, args.ndc2db_csv)
    med_static = filter_flame_top_med(med_static, args.flame_top_k, args.exact_flame_topk)

    db2smiles_all, db2smiles_stats = load_db2smiles(args.drugbank_info_csv)
    before_smiles = len(med_static)
    med_static = med_static[med_static["drugbank_id"].isin(set(db2smiles_all))].reset_index(drop=True)
    db2smiles_stats["static_rows_removed_without_smiles"] = int(before_smiles - len(med_static))
    db2smiles_stats["structure_filter_order"] = "FLAME top-K -> DrugBank SMILES filter (same as MIMIC-III V5)"
    med_static = med_static.sort_values(["SUBJECT_ID", "HADM_ID"], kind="mergesort").reset_index(drop=True)

    # Temporal branch: all raw MAIN prescription rows for the same multi-visit patients;
    # missing STARTTIME is allowed and does not remove static labels.
    med_temporal_source = med_process_temporal_source(master_med)
    med_temporal_source = med_temporal_source.merge(
        multi_visit[["SUBJECT_ID"]], on="SUBJECT_ID", how="inner"
    ).reset_index(drop=True)
    med_temporal_mapped, temporal_mapping_stats = map_ndc_to_drugbank_temporal_lineage(
        med_temporal_source, args.ndc2db_csv
    )
    mapping_stats = {**static_mapping_stats, **temporal_mapping_stats}

    print("[2/10] Process MIMIC-IV version-aware diagnosis/procedure tables...", flush=True)
    diag = diag_process_flame(args.diagnoses_csv)
    pro = procedure_process_flame(args.procedures_csv)

    print("[3/10] Apply V5 iterative admission intersection and code-frequency filtering...", flush=True)
    med_long, diag_long, pro_long, structured, combine_stats = combine_flame_structured(
        med_static, diag, pro,
        min_code_occurrences=args.min_code_occurrences,
        require_procedure=args.require_procedure,
    )
    if structured.empty:
        raise RuntimeError(
            "No structured admissions remain after DrugBank medication / diagnosis / procedure filtering. "
            "Check NDC->DrugBank mapping, SMILES coverage, ICD_VERSION codes, and procedure intersection."
        )

    structured = enrich_and_sort_structured(structured, admissions_meta)
    structured = filter_final_min_visits(structured, args.final_min_visits)
    if structured.empty:
        raise RuntimeError("No structured admissions remain after final-min-visits filtering.")
    structured_before_text = structured.copy()
    dump_pickle(structured_before_text, args.out_structured_before_text_pkl)
    ensure_parent(args.out_structured_before_text_csv)
    structured_before_text.to_csv(args.out_structured_before_text_csv, index=False)

    print("[4/10] Align optimized MIMIC-IV DS/AD text JSONL and audit missing-text visits...", flush=True)
    text_rows, text_stats = load_text_rows(args.text_jsonl)
    structured_with_text, structured_missing_text = split_structured_by_text_availability(
        structured_before_text, text_rows
    )
    dump_pickle(structured_with_text, args.out_structured_with_text_pkl)
    ensure_parent(args.out_structured_with_text_csv)
    structured_with_text.to_csv(args.out_structured_with_text_csv, index=False)
    dump_pickle(structured_missing_text, args.out_structured_missing_text_pkl)
    ensure_parent(args.out_structured_missing_text_csv)
    structured_missing_text.to_csv(args.out_structured_missing_text_csv, index=False)

    raw_discharge_keys, raw_note_stats = load_raw_discharge_summary_keys(args.notes_csv)
    missing_text_audit = build_missing_text_audit(
        structured_missing_text, raw_discharge_keys,
        bool(raw_note_stats.get("raw_notes_audit_available", False)),
    )
    ensure_parent(args.out_missing_text_audit_csv)
    missing_text_audit.to_csv(args.out_missing_text_audit_csv, index=False)

    if args.text_cohort_policy == "intersection":
        structured = structured_with_text.copy()
    else:
        structured = structured_before_text.copy()
    structured = filter_final_min_visits(structured, args.final_min_visits)
    if structured.empty:
        raise RuntimeError("Final task cohort is empty after text alignment; check JSONL keys and cohort policy.")

    structured_keys = final_visit_key_set(structured_before_text)
    extracted_text_keys = set(text_rows.keys())
    raw_discharge_in_structured = structured_keys & raw_discharge_keys
    extracted_in_structured = structured_keys & extracted_text_keys
    audit_reason_counts = missing_text_audit["missing_text_reason"].value_counts().to_dict() if not missing_text_audit.empty else {}
    text_alignment_stats = {
        **raw_note_stats,
        "structured_with_extracted_text_visits": int(len(structured_with_text)),
        "structured_missing_extracted_text_visits": int(len(structured_missing_text)),
        "structured_with_raw_discharge_summary_visits": int(len(raw_discharge_in_structured)),
        "structured_raw_discharge_but_missing_extracted_jsonl": int(len(raw_discharge_in_structured - extracted_in_structured)),
        "structured_extracted_jsonl_without_raw_discharge_summary": (
            int(len(extracted_in_structured - raw_discharge_in_structured))
            if raw_note_stats.get("raw_notes_audit_available", False) else None
        ),
        "missing_text_reason_counts": {str(k): int(v) for k, v in audit_reason_counts.items()},
        "final_text_cohort_policy": args.text_cohort_policy,
    }

    final_keys = final_visit_key_set(structured)
    med_long = filter_long_table_to_visit_keys(med_long, final_keys)

    print("[5/10] Build DrugBank vocabulary and canonical medication-name maps...", flush=True)
    diag_voc, med_voc, pro_voc = build_vocabs(structured)
    db2name = load_drugbank_name_map(args.drugbank2name_csv)
    validate_drug_names(med_voc, db2name)
    name_stats = save_medication_name_maps(med_voc, db2name, args.output_dir)
    db2smiles = filter_db2smiles_for_vocab(db2smiles_all, med_voc)
    dump_pickle(db2smiles, args.out_db2smiles)

    print("[6/10] Align raw prescription STARTTIME lineage to final DrugBank labels...", flush=True)
    event_map, first_start_df, lineage_df, source_rows_df, temporal_stats = build_temporal_medication_events(
        med_temporal_mapped, structured, med_voc, db2name, admissions_meta,
        granularity=args.event_granularity,
        source_rows_path=args.out_drug_source_rows,
    )
    ensure_parent(args.out_drug_first)
    first_start_df.to_csv(args.out_drug_first, index=False)
    ensure_parent(args.out_drug_lineage)
    lineage_df.to_csv(args.out_drug_lineage, index=False)
    print(
        f"    [6/10] wrote lineage summary ({len(lineage_df):,} entities); "
        f"full source-row lineage: {args.out_drug_source_rows}", flush=True
    )

    event_rows = []
    first_by_visit = {
        (normalize_id(sid), normalize_id(hadm)): grp
        for (sid, hadm), grp in first_start_df.groupby(["patient_id", "hadm_id"], sort=False)
    }
    for _, row in structured.iterrows():
        key = (normalize_id(row["patient_id"]), normalize_id(row["hadm_id"]))
        static_dbids = code_list(row["drugbank_id"])
        visit_first = first_by_visit.get(key)
        untimed = []
        if visit_first is not None:
            untimed = visit_first.loc[
                ~visit_first["has_valid_starttime"].astype(bool), "drugbank_id"
            ].astype(str).tolist()
        event_rows.append({
            "patient_id": key[0],
            "hadm_id": key[1],
            "static_drugbank_ids": static_dbids,
            "medication_events": event_map.get(key, []),
            "untimed_drugbank_ids": untimed,
            "temporal_coverage": float((len(static_dbids) - len(untimed)) / len(static_dbids)) if static_dbids else 0.0,
        })
    write_jsonl(event_rows, args.out_med_events)

    print("[7/10] Build baseline-compatible records, rich records and aligned JSONL...", flush=True)
    stage7_started = time.perf_counter()
    med0_mapper = Med0NameMapper(db2name, med_voc, args.med0_aliases_csv)

    print("    [7a/7] Build baseline-compatible records...", flush=True)
    t = time.perf_counter()
    records_final = build_records_final(structured, diag_voc, med_voc, pro_voc)
    print(
        f"    [7a/7] complete: patients={len(records_final):,}; "
        f"visits={sum(len(x) for x in records_final):,}; elapsed={time.perf_counter() - t:.1f}s",
        flush=True,
    )

    print("    [7b/7] Build rich records and aligned text rows...", flush=True)
    t = time.perf_counter()
    records_rich, aligned_rows, key_df = build_rich_and_aligned_text(
        structured, text_rows, event_map, diag_voc, med_voc, pro_voc,
        db2name, med0_mapper=med0_mapper,
    )
    print(
        f"    [7b/7] complete: rich_patients={len(records_rich):,}; "
        f"aligned_visits={len(aligned_rows):,}; elapsed={time.perf_counter() - t:.1f}s",
        flush=True,
    )

    print("    [7c/7] Validate output key order (streaming)...", flush=True)
    t = time.perf_counter()
    validate_output_key_order(records_rich, aligned_rows, key_df)
    print(f"    [7c/7] complete (elapsed={time.perf_counter() - t:.1f}s)", flush=True)

    print("    [7d/7] Save med0 mapping audit...", flush=True)
    t = time.perf_counter()
    evidence_metadata_stats = save_evidence_metadata_audit(aligned_rows, args.out_dir, med0_mapper)
    print(f"    [7d/7] complete (elapsed={time.perf_counter() - t:.1f}s)", flush=True)

    print("    [7e/7] Build structured-aligned rows...", flush=True)
    t = time.perf_counter()
    structured_rows = build_structured_aligned_rows(records_rich)
    print(
        f"    [7e/7] complete: rows={len(structured_rows):,}; "
        f"elapsed={time.perf_counter() - t:.1f}s",
        flush=True,
    )

    print("    [7f/7] Write vocabulary and record files...", flush=True)
    t = time.perf_counter()
    dump_pickle({"diag_voc": diag_voc, "med_voc": med_voc, "pro_voc": pro_voc}, args.out_voc)
    print(f"        wrote voc_final.pkl ({time.perf_counter() - t:.1f}s)", flush=True)
    t = time.perf_counter()
    dump_pickle(records_final, args.out_records_final)
    print(f"        wrote records_final.pkl ({time.perf_counter() - t:.1f}s)", flush=True)
    t = time.perf_counter()
    dump_pickle(records_rich, args.out_records_rich)
    print(f"        wrote records_rich.pkl ({time.perf_counter() - t:.1f}s)", flush=True)
    t = time.perf_counter()
    dump_pickle(structured_rows, args.out_structured_pkl)
    print(f"        wrote structured_task_aligned.pkl ({time.perf_counter() - t:.1f}s)", flush=True)
    t = time.perf_counter()
    write_structured_csv(structured_rows, args.out_structured_csv)
    print(f"        wrote structured_task_aligned.csv ({time.perf_counter() - t:.1f}s)", flush=True)
    t = time.perf_counter()
    dump_pickle(key_df.to_dict(orient="records"), args.out_task_keys_pkl)
    print(f"        wrote task_keys.pkl ({time.perf_counter() - t:.1f}s)", flush=True)
    t = time.perf_counter()
    ensure_parent(args.out_task_keys_csv)
    key_df.to_csv(args.out_task_keys_csv, index=False)
    print(f"        wrote task_keys.csv ({time.perf_counter() - t:.1f}s)", flush=True)
    t = time.perf_counter()
    write_jsonl(
        aligned_rows, args.out_aligned_jsonl,
        progress_label="[7f/7] aligned JSONL", progress_every=10000,
    )
    print(
        f"    [7/10] complete; total step-7 elapsed={time.perf_counter() - stage7_started:.1f}s",
        flush=True,
    )

    print("[8/10] Build EHR co-occurrence and DrugBank adverse/synergy DDI matrices...", flush=True)
    ehr_adj = build_ehr_adjacency(records_final, len(med_voc.idx2word))
    dump_pickle(ehr_adj, args.out_ehr_adj)
    ddi_stats: Optional[Dict[str, Any]] = None
    if not args.skip_ddi:
        ddi_adj, ddi_synergy, ddi_stats = build_drugbank_ddi_matrices(med_voc, args.ddi_data_csv)
        dump_pickle(ddi_adj, args.out_ddi)
        dump_pickle(ddi_synergy, args.out_ddi_synergy)

    print("[9/10] Build DrugBank BRICS substructure mask...", flush=True)
    brics_stats: Optional[Dict[str, Any]] = None
    if not args.skip_ddi_mask:
        ddi_mask, substructures, brics_stats = build_brics_mask(db2smiles, med_voc)
        dump_pickle(ddi_mask, args.out_ddi_mask)
        dump_pickle(substructures, args.out_substructures)

    print("[10/10] Save patient-level and FLAME row-level splits + statistics...", flush=True)
    split_patient = build_patient_split(records_rich, args.seed, args.shuffle_patient_split)
    split_flame = build_flame_row_split(key_df)
    dump_pickle(split_patient, args.out_split_patient)
    dump_pickle(split_flame, args.out_split_flame)
    dump_pickle(split_patient if args.primary_split == "patient" else split_flame, args.out_split)

    stats = build_stats(
        structured_before_text=structured_before_text,
        final_df=structured,
        key_df=key_df,
        text_rows=text_rows,
        text_stats=text_stats,
        text_alignment_stats=text_alignment_stats,
        med_voc=med_voc,
        diag_voc=diag_voc,
        pro_voc=pro_voc,
        mapping_stats=mapping_stats,
        combine_stats=combine_stats,
        db2smiles_stats={**db2smiles_stats, **name_stats},
        temporal_stats=temporal_stats,
        prescription_audit_stats=prescription_audit_stats,
        ddi_stats=ddi_stats,
        args=args,
    )
    stats["ehr_cooccurrence_edges"] = int(np.sum(ehr_adj) / 2)
    stats["primary_split"] = args.primary_split
    stats["evidence_metadata"] = evidence_metadata_stats
    stats["outputs"] = {
        "task_dir": str(args.out_dir),
        "output_dir": str(args.output_dir),
        "aligned_text_jsonl": str(args.out_aligned_jsonl),
        "med0_mapping_audit_csv": str(args.out_dir / "med0_mapping_audit.csv"),
        "med0_unmapped_fragments_csv": str(args.out_dir / "med0_unmapped_fragments.csv"),
        "evidence_metadata_stats_json": str(args.out_dir / "evidence_metadata_stats.json"),
        "structured_before_text_pkl": str(args.out_structured_before_text_pkl),
        "structured_before_text_csv": str(args.out_structured_before_text_csv),
        "structured_with_text_pkl": str(args.out_structured_with_text_pkl),
        "structured_with_text_csv": str(args.out_structured_with_text_csv),
        "structured_missing_text_pkl": str(args.out_structured_missing_text_pkl),
        "structured_missing_text_csv": str(args.out_structured_missing_text_csv),
        "missing_text_audit_csv": str(args.out_missing_text_audit_csv),
        "medication_events_jsonl": str(args.out_med_events),
        "drug_first_starttime_csv": str(args.out_drug_first),
        "drug_temporal_lineage_csv": str(args.out_drug_lineage),
        "drug_temporal_source_rows_csv": str(args.out_drug_source_rows),
        "prescription_source_audit": "task_stats.json -> prescription_source_audit",
        "records_final": str(args.out_records_final),
        "records_rich": str(args.out_records_rich),
        "voc_final": str(args.out_voc),
        "ddi_adverse": None if args.skip_ddi else str(args.out_ddi),
        "ddi_synergy": None if args.skip_ddi else str(args.out_ddi_synergy),
        "db2smiles": str(args.out_db2smiles),
        "split_patient": str(args.out_split_patient),
        "split_flame_row": str(args.out_split_flame),
    }
    if brics_stats is not None:
        stats["brics"] = brics_stats
    write_json(args.out_stats, stats)
    print("Done.")
    print(json.dumps(stats, ensure_ascii=False, indent=2))



if __name__ == "__main__":
    main()
