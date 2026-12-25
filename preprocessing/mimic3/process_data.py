#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prepare MIMIC-III for CF-EviMed.

Build the DrugBank medication vocabulary, filter and align admission-level
diagnosis/procedure codes and extracted note evidence, create source masks,
and save disjoint patient splits and DDI adjacency. Preserve supplementary
temporal and mapping metadata without changing static medication labels.
"""

from __future__ import annotations

import argparse
import json
import random
import re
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
    """把 MIMIC 的数值/字符串 ID 统一为无多余小数点的字符串。"""
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def as_int_or_str(value: Any) -> Any:
    """输出 JSON 时，纯数字 ID 尽量写成 int；其他情况保留字符串。"""
    s = normalize_id(value)
    return int(s) if s.isdigit() else s


def to_list(values: Any) -> List[Any]:
    """把 numpy/pandas extension array/普通序列统一转为 Python list。

    V3 中 pandas StringArray 没被识别，可能把一整个 diagnosis array 当成一个 token。
    V4 显式支持 pandas ExtensionArray，避免 vocabulary 膨胀。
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


def write_jsonl(rows: Sequence[Dict[str, Any]], path: Path) -> None:
    ensure_parent(path)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_csv_upper(path: Path, dtype: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    """读取 CSV，并统一列名为大写；避免不同 MIMIC 文件大小写差异。"""
    df = pd.read_csv(path, dtype=dtype)
    df.columns = [str(c).upper() for c in df.columns]
    return df


# -----------------------------------------------------------------------------
# 1. FLAME-compatible medication preprocessing + STARTDATE 保留
# -----------------------------------------------------------------------------

def load_prescriptions_master(med_file: Path) -> pd.DataFrame:
    """读取 PRESCRIPTIONS 主表，保留静态复现和时间回溯都需要的原始字段。

    重要：这张 master 表不做 FLAME 去重，也不把 STARTDATE 当成静态 cohort 的过滤条件。
    后续从同一 master 表分出两条支路：

    - static branch：逐步复刻 FLAME，只用 SUBJECT_ID/HADM_ID/DRUG/NDC；
    - temporal branch：保留原始处方行与 STARTDATE，最终通过
      (SUBJECT_ID, HADM_ID, drugbank_id) 回连到 static branch 的最终实体标签。

    这样 STARTDATE 只是 side-car temporal annotation，不会改变 FLAME 的药物频率、
    vocabulary 或 admission cohort。
    """
    med = read_csv_upper(
        med_file,
        dtype={"NDC": "string", "GSN": "string"},
    )
    required = {"SUBJECT_ID", "HADM_ID", "STARTDATE", "DRUG_TYPE", "DRUG", "NDC"}
    missing = required - set(med.columns)
    if missing:
        raise ValueError(f"PRESCRIPTIONS.csv 缺少列: {sorted(missing)}")

    # ROW_ID 用于 lineage/debug。若输入没有 ROW_ID，则生成稳定的源行索引。
    if "ROW_ID" not in med.columns:
        med.insert(0, "ROW_ID", np.arange(len(med), dtype=np.int64))

    med["NDC"] = med["NDC"].astype("string").str.strip()
    med["STARTDATE"] = pd.to_datetime(med["STARTDATE"], errors="coerce")
    return med.reset_index(drop=True)


def med_process_flame_static(master: pd.DataFrame) -> pd.DataFrame:
    """严格复刻 FLAME 的静态 medication preprocessing 入口。

    FLAME 在任何 STARTDATE 逻辑出现之前就只保留：
        SUBJECT_ID, HADM_ID, DRUG, NDC
    然后过滤 NDC=0/缺失并 drop_duplicates。

    因此，同一 admission 中同一 DRUG+NDC 在不同日期重复开立，会在这里折叠成一条。
    这个去重结果只用于复现 FLAME 的 top-K/vocabulary/cohort，绝不用于回溯时间。
    """
    med = master[master["DRUG_TYPE"].astype(str) == "MAIN"].copy()
    med = med[["SUBJECT_ID", "HADM_ID", "DRUG", "NDC"]].copy()

    # 对齐 FLAME: NDC == "0" 删除；其余缺失字段统一 dropna；然后整行去重。
    med = med[med["NDC"] != "0"]
    med = med.dropna()
    med = med.drop_duplicates()
    med = med.sort_values(["SUBJECT_ID", "HADM_ID"]).reset_index(drop=True)
    # FLAME 原代码再次 drop_duplicates；保留这一冗余步骤以方便逐行核对。
    med = med.drop_duplicates().reset_index(drop=True)
    return med


def med_process_temporal_source(master: pd.DataFrame) -> pd.DataFrame:
    """构造不去重的 temporal source rows。

    这里保留原始处方行、NDC 与 STARTDATE。STARTDATE 缺失不会删除该药物；它只意味着
    该最终 DrugBank entity 可能没有可用 temporal label，后续 temporal loss 需要 mask。
    """
    cols = ["ROW_ID", "SUBJECT_ID", "HADM_ID", "STARTDATE", "DRUG", "NDC"]
    med = master[master["DRUG_TYPE"].astype(str) == "MAIN"][cols].copy()
    med = med[med["NDC"].notna()]
    med = med[~med["NDC"].astype(str).isin(["", "0", "<NA>"])]
    # 只要求能建立处方身份；STARTDATE 允许 NaT。
    med = med.dropna(subset=["SUBJECT_ID", "HADM_ID", "DRUG", "NDC"])
    med = med.sort_values(
        ["SUBJECT_ID", "HADM_ID", "STARTDATE", "ROW_ID"],
        kind="mergesort",
        na_position="last",
    ).reset_index(drop=True)
    return med


def process_visit_lg2(med_pd: pd.DataFrame) -> pd.DataFrame:
    """FLAME: 只保留原始处方表中至少有 2 次 admission 的患者。"""
    visits = (
        med_pd[["SUBJECT_ID", "HADM_ID"]]
        .groupby("SUBJECT_ID")["HADM_ID"]
        .unique()
        .reset_index()
    )
    visits["HADM_ID_Len"] = visits["HADM_ID"].map(len)
    return visits[visits["HADM_ID_Len"] > 1].reset_index(drop=True)


def _load_ndc2db(ndc2db_file: Path) -> pd.DataFrame:
    ndc2db = pd.read_csv(
        ndc2db_file,
        dtype={"NDC": "string", "drugbank_id": "string"},
    )
    ndc2db = ndc2db.rename(columns={c: c.strip() for c in ndc2db.columns})
    if "NDC" not in ndc2db.columns or "drugbank_id" not in ndc2db.columns:
        raise ValueError("ndc2db_all.csv 必须包含 NDC 和 drugbank_id 两列")
    ndc2db["NDC"] = ndc2db["NDC"].astype("string").str.strip()
    ndc2db["drugbank_id"] = ndc2db["drugbank_id"].astype("string").str.strip()
    return ndc2db.dropna(subset=["NDC", "drugbank_id"]).drop_duplicates().reset_index(drop=True)


def map_ndc_to_drugbank_static_flame(
    med_static: pd.DataFrame,
    ndc2db_file: Path,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """逐行复刻 FLAME `codeMapping2db()` 的静态映射语义。

    关键细节：
    1. NDC = NDC[:-2]
    2. 与 ndc2db_all.csv inner merge
    3. 删除 NDC 列
    4. 再 drop_duplicates

    第 3-4 步非常重要：如果不同原始 NDC 最终对应同一个 DRUG+DrugBank entity，
    FLAME 会在此处折叠，因而不会让不同包装/日期人为增加 top-K 频率。
    """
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
        "static_ndc2db_note": (
            "Exact FLAME semantics: NDC[:-2] -> inner merge -> drop NDC -> drop_duplicates"
        ),
    }


def map_ndc_to_drugbank_temporal_lineage(
    med_temporal: pd.DataFrame,
    ndc2db_file: Path,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """映射 temporal source rows，但保留每条原始处方的 lineage。

    与 static branch 使用同一 NDC[:-2] 映射表；不同之处是这里不删除原始 NDC、
    不按 DRUG+DrugBank 去重，也不丢 STARTDATE。若一个 NDC 映射到多个 DBID，
    会自然展开为多行并共享同一个 ROW_ID/STARTDATE。
    """
    ndc2db = _load_ndc2db(ndc2db_file).rename(columns={"NDC": "NDC_MAP"})
    out = med_temporal.copy().rename(columns={"NDC": "NDC_RAW"})
    out["NDC_MAP"] = out["NDC_RAW"].astype("string").map(lambda x: x[:-2])

    mapped = out.merge(ndc2db, on="NDC_MAP", how="inner")
    # 只去掉由重复 mapping rows 导致的完全重复，不折叠真实处方行。
    mapped = mapped.drop_duplicates().reset_index(drop=True)
    return mapped, {
        "temporal_source_rows_before_ndc2db": int(len(out)),
        "temporal_source_rows_after_ndc2db": int(len(mapped)),
        "temporal_source_unique_raw_rows_after_ndc2db": int(mapped["ROW_ID"].nunique()),
        "temporal_source_rows_with_valid_startdate": int(mapped["STARTDATE"].notna().sum()),
        "temporal_ndc2db_note": (
            "Same NDC[:-2] mapping as FLAME, but raw ROW_ID/NDC/STARTDATE are preserved for lineage"
        ),
    }


def filter_flame_top_med(
    med_pd: pd.DataFrame,
    k: int = 200,
    exact_flame_inclusive: bool = True,
) -> pd.DataFrame:
    """FLAME 高频 DrugBank entity 过滤。

    `exact_flame_inclusive=True` 时直接复刻公开代码的 `med_count.loc[:K]`；
    K=200 会包含索引 0..200（最多 201 个候选）。
    """
    med_count = (
        med_pd.groupby(by=["drugbank_id"])
        .size()
        .reset_index()
        .rename(columns={0: "count"})
        .sort_values(by=["count"], ascending=False)
        .reset_index(drop=True)
    )
    if exact_flame_inclusive:
        keep_ids = med_count.loc[: int(k), "drugbank_id"]
    else:
        keep_ids = med_count.iloc[: int(k)]["drugbank_id"]
    return med_pd[med_pd["drugbank_id"].isin(keep_ids)].reset_index(drop=True)


def load_db2smiles(drugbank_info_file: Path) -> Tuple[Dict[str, List[str]], Dict[str, Any]]:
    """读取 SafeDrug/FLAME 使用的 drugbank_drugs_info.csv，构造 DBID -> [SMILES]。

    FLAME 实际只需要 drugbank_id 和 moldb_smiles 两列。
    对同一 DrugBank ID 出现完全重复的行会去重；如果存在多个不同 SMILES，给出警告统计，
    并与 Python dict(zip(...)) 的行为一致保留最后一个，最大限度兼容 FLAME。
    """
    info = pd.read_csv(
        drugbank_info_file,
        usecols=["drugbank_id", "moldb_smiles"],
        dtype={"drugbank_id": "string", "moldb_smiles": "string"},
    )
    info = info.dropna(subset=["drugbank_id", "moldb_smiles"]).drop_duplicates()
    info["drugbank_id"] = info["drugbank_id"].astype(str).str.strip()
    info["moldb_smiles"] = info["moldb_smiles"].astype(str).str.strip()
    info = info[(info["drugbank_id"] != "") & (info["moldb_smiles"] != "")]

    n_unique_smiles = info.groupby("drugbank_id")["moldb_smiles"].nunique()
    conflicts = n_unique_smiles[n_unique_smiles > 1]

    # 与 FLAME 的 dict(zip(...)) 对齐：同一 key 多次出现时，最后一行覆盖前面。
    db2smiles_single = dict(zip(info["drugbank_id"], info["moldb_smiles"]))
    db2smiles = {dbid: [smiles] for dbid, smiles in db2smiles_single.items()}
    stats = {
        "drugbank_info_rows_after_dedup": int(len(info)),
        "drugbank_ids_with_smiles": int(len(db2smiles)),
        "drugbank_ids_with_multiple_distinct_smiles": int(len(conflicts)),
        "multiple_smiles_preview": [str(x) for x in conflicts.index[:10]],
    }
    return db2smiles, stats


def load_drugbank_name_map(drugbank2name_file: Path) -> Dict[str, str]:
    df = pd.read_csv(drugbank2name_file, dtype={"drugbank_id": "string", "drug_name": "string"})
    if "drugbank_id" not in df.columns or "drug_name" not in df.columns:
        raise ValueError("drugbank2name.csv 必须包含 drugbank_id 和 drug_name")
    df = df.dropna(subset=["drugbank_id", "drug_name"]).drop_duplicates()
    df["drugbank_id"] = df["drugbank_id"].astype(str).str.strip()
    df["drug_name"] = df["drug_name"].astype(str).str.strip()
    return dict(zip(df["drugbank_id"], df["drug_name"]))


# -----------------------------------------------------------------------------
# 2. FLAME-compatible diagnosis / procedure preprocessing
# -----------------------------------------------------------------------------

def diag_process_flame(diag_file: Path) -> pd.DataFrame:
    """尽量逐行复刻 FLAME MIMIC-III diagnosis preprocessing。"""
    df = read_csv_upper(diag_file, dtype={"ICD9_CODE": "string", "ICD_CODE": "string"})
    if "ICD9_CODE" in df.columns:
        df = df.rename(columns={"ICD9_CODE": "ICD_CODE"})
    required = {"SUBJECT_ID", "HADM_ID", "SEQ_NUM", "ICD_CODE"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"DIAGNOSES_ICD.csv 缺少列: {sorted(missing)}")

    # FLAME 在选列之前对整行 dropna；这里保留该顺序。
    df = df.dropna()
    df = df[["SUBJECT_ID", "HADM_ID", "SEQ_NUM", "ICD_CODE"]]
    df = df.drop_duplicates()
    df = df.sort_values(["SUBJECT_ID", "HADM_ID"]).reset_index(drop=True)
    return df


def procedure_process_flame(procedure_file: Path) -> pd.DataFrame:
    """逐行复刻 FLAME procedure preprocessing；注意原代码没有显式 dropna。"""
    df = read_csv_upper(procedure_file, dtype={"ICD9_CODE": "string", "ICD_CODE": "string"})
    if "ICD9_CODE" in df.columns:
        df = df.rename(columns={"ICD9_CODE": "ICD_CODE"})
    required = {"SUBJECT_ID", "HADM_ID", "SEQ_NUM", "ICD_CODE"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"PROCEDURES_ICD.csv 缺少列: {sorted(missing)}")

    df = df[["SUBJECT_ID", "HADM_ID", "SEQ_NUM", "ICD_CODE"]]
    df = df.drop_duplicates()
    df = df.sort_values(["SUBJECT_ID", "HADM_ID", "SEQ_NUM"])
    df = df.drop(columns=["SEQ_NUM"])
    df = df.drop_duplicates().reset_index(drop=True)
    return df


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
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """复现 FLAME 的迭代 admission intersection + 低频 code 过滤。

    返回 long-form 的 med/diag/pro 三张最终表，另外返回 admission-level 静态标签 data。
    保留 long-form medication 是本方案构造 STARTDATE event 的关键。
    """
    med = med_pd.copy()
    diag = diag_pd.copy()
    pro = pro_pd.copy()
    iterations = 0

    while True:
        iterations += 1
        med_key = med[["SUBJECT_ID", "HADM_ID"]].drop_duplicates()
        diag_key = diag[["SUBJECT_ID", "HADM_ID"]].drop_duplicates()
        pro_key = pro[["SUBJECT_ID", "HADM_ID"]].drop_duplicates()

        keys = med_key.merge(diag_key, on=["SUBJECT_ID", "HADM_ID"], how="inner")
        keys = keys.merge(pro_key, on=["SUBJECT_ID", "HADM_ID"], how="inner")

        med = med.merge(keys, on=["SUBJECT_ID", "HADM_ID"], how="inner")
        diag = diag.merge(keys, on=["SUBJECT_ID", "HADM_ID"], how="inner")
        pro = pro.merge(keys, on=["SUBJECT_ID", "HADM_ID"], how="inner")

        diag, changed_diag = filter_codes_gt_k(diag, min_code_occurrences)
        pro, changed_pro = filter_codes_gt_k(pro, min_code_occurrences)
        if not (changed_diag or changed_pro):
            break
        if iterations > 100:
            raise RuntimeError("FLAME iterative code/cohort filtering did not converge after 100 iterations")

    # Admission-level final sets；顺序沿当前 dataframe 中首次出现顺序，接近 FLAME pandas unique 行为。
    diag_static = (
        diag.groupby(["SUBJECT_ID", "HADM_ID"])["ICD_CODE"].unique().reset_index()
    )
    # pandas StringDtype 的 groupby.unique() 返回 StringArray；必须显式转成普通 list。
    # 否则后续 code_list()/vocabulary 可能把整个 visit 的 diagnosis array 当成一个 token。
    diag_static["ICD_CODE"] = diag_static["ICD_CODE"].map(list)
    med_static = (
        med.groupby(["SUBJECT_ID", "HADM_ID"])["drugbank_id"].unique().reset_index()
    )
    med_static["drugbank_id"] = med_static["drugbank_id"].map(list)
    pro_static = (
        pro.groupby(["SUBJECT_ID", "HADM_ID"])["ICD_CODE"].unique().reset_index()
        .rename(columns={"ICD_CODE": "PRO_CODE"})
    )
    pro_static["PRO_CODE"] = pro_static["PRO_CODE"].map(list)

    data = diag_static.merge(med_static, on=["SUBJECT_ID", "HADM_ID"], how="inner")
    data = data.merge(pro_static, on=["SUBJECT_ID", "HADM_ID"], how="inner")
    data["drugbank_id_num"] = data["drugbank_id"].map(len)

    stats = {
        "combine_iterations": int(iterations),
        "structured_visits_after_iterative_filter": int(len(data)),
        "structured_patients_after_iterative_filter": int(data["SUBJECT_ID"].nunique()),
        "structured_med_space_after_iterative_filter": int(len({m for xs in data["drugbank_id"] for m in xs})),
        "structured_diag_space_after_iterative_filter": int(len({m for xs in data["ICD_CODE"] for m in xs})),
        "structured_proc_space_after_iterative_filter": int(len({m for xs in data["PRO_CODE"] for m in xs})),
    }
    return med.reset_index(drop=True), diag.reset_index(drop=True), pro.reset_index(drop=True), data, stats


# -----------------------------------------------------------------------------
# 3. Admission metadata + MECBI text alignment
# -----------------------------------------------------------------------------

def load_admissions_meta(path: Path) -> Dict[Key, Dict[str, str]]:
    if not path.exists():
        return {}
    df = read_csv_upper(path)
    if "SUBJECT_ID" not in df.columns or "HADM_ID" not in df.columns:
        return {}
    meta: Dict[Key, Dict[str, str]] = {}
    for _, row in df.iterrows():
        sid = normalize_id(row["SUBJECT_ID"])
        hadm = normalize_id(row["HADM_ID"])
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
    """从原始 NOTEEVENTS 读取所有 Discharge summary 的 (SUBJECT_ID,HADM_ID)。

    这里只做“文本是否存在”的审计，不参与字段抽取，也不要求 DESCRIPTION == Report。
    使用 chunksize 避免一次性加载完整 NOTEEVENTS。
    """
    if not path.exists():
        return set(), {
            "raw_notes_path": str(path),
            "raw_notes_audit_available": False,
            "raw_discharge_summary_visit_keys": 0,
        }

    keys: Set[Key] = set()
    total_rows = 0
    discharge_rows = 0
    usecols = ["SUBJECT_ID", "HADM_ID", "CATEGORY"]
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=200000, low_memory=False):
        total_rows += len(chunk)
        cat = chunk["CATEGORY"].astype("string").str.strip().str.lower()
        sub = chunk[cat.eq("discharge summary")].copy()
        discharge_rows += len(sub)
        sub = sub.dropna(subset=["SUBJECT_ID", "HADM_ID"])
        for sid, hadm in zip(sub["SUBJECT_ID"], sub["HADM_ID"]):
            sid_s = normalize_id(sid)
            hadm_s = normalize_id(hadm)
            if sid_s and hadm_s:
                keys.add((sid_s, hadm_s))

    return keys, {
        "raw_notes_path": str(path),
        "raw_notes_audit_available": True,
        "raw_note_rows": int(total_rows),
        "raw_discharge_summary_rows": int(discharge_rows),
        "raw_discharge_summary_visit_keys": int(len(keys)),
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
    """为每个 structured-only visit 标记缺文本原因。

    - no_discharge_summary_in_NOTEEVENTS: 原始 NOTE 中本来就没有 discharge summary；
    - discharge_summary_exists_but_missing_from_extracted_jsonl: 原始 NOTE 有文本，但 JSONL 没写出，
      这才应继续检查 text extractor / --drop-low-quality / key 对齐。
    - raw_NOTEEVENTS_not_audited: 未提供原始 NOTEEVENTS，无法进一步判断。
    """
    rows: List[Dict[str, Any]] = []
    for _, r in structured_without_text.iterrows():
        key = (normalize_id(r["patient_id"]), normalize_id(r["hadm_id"]))
        if not raw_notes_available:
            reason = "raw_NOTEEVENTS_not_audited"
        elif key in raw_discharge_keys:
            reason = "discharge_summary_exists_but_missing_from_extracted_jsonl"
        else:
            reason = "no_discharge_summary_in_NOTEEVENTS"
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
# 4. Vocabulary / DrugBank names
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
# 5. STARTDATE -> first initiation -> set-valued temporal medication events
# -----------------------------------------------------------------------------

def _build_final_med_entity_table(final_df: pd.DataFrame) -> pd.DataFrame:
    """把最终 static medication set 展开成一行一个唯一 DrugBank entity assignment。"""
    rows: List[Dict[str, str]] = []
    for _, row in final_df.iterrows():
        sid = normalize_id(row["patient_id"])
        hadm = normalize_id(row["hadm_id"])
        for dbid in code_list(row["drugbank_id"]):
            rows.append({"patient_id": sid, "hadm_id": hadm, "drugbank_id": dbid})
    return pd.DataFrame(rows).drop_duplicates().reset_index(drop=True)


def _json_list(values: Iterable[Any]) -> str:
    return json.dumps([normalize_id(x) for x in values], ensure_ascii=False)


def build_temporal_medication_events(
    temporal_mapped: pd.DataFrame,
    final_df: pd.DataFrame,
    med_voc: Voc,
    db2name: Dict[str, str],
    admissions_meta: Dict[Key, Dict[str, str]],
    granularity: str = "day",
) -> Tuple[
    Dict[Key, List[Dict[str, Any]]],
    pd.DataFrame,
    pd.DataFrame,
    Dict[str, Any],
]:
    """从原始处方 lineage 回溯最终 DrugBank entity 的首次 STARTDATE。

    Static branch 决定“哪些 entity 是最终标签”；Temporal branch 只提供时间：

        final entity key = (SUBJECT_ID, HADM_ID, drugbank_id)
        t_first(key) = min(valid STARTDATE among all raw prescription rows mapped to key)

    因此：
    - temporal branch 绝不决定 vocabulary/cohort；
    - 一个静态 entity 可以没有有效 STARTDATE，此时保留 static supervision，但 temporal loss mask；
    - 一个 NDC -> 多 DBID 时，共享同一原始时间，天然形成 tie；
    - 多个 NDC -> 同一 DBID 时，取所有对应原始处方中的最早 STARTDATE。

    返回：
    1) event_map：仅含有有效时间的 set-valued events；
    2) first_start_df：与最终 static entity assignment 一一对应，含 has_valid_startdate；
    3) lineage_df：每个最终 entity 对应的原始 ROW_ID/NDC/DRUG/STARTDATE 来源；
    4) temporal_stats。
    """
    if granularity not in {"day", "timestamp"}:
        raise ValueError("event granularity must be 'day' or 'timestamp'")

    final_entities = _build_final_med_entity_table(final_df)
    if final_entities.empty:
        raise ValueError("No final medication entities found")

    temporal = temporal_mapped.copy()
    temporal["patient_id"] = temporal["SUBJECT_ID"].map(normalize_id)
    temporal["hadm_id"] = temporal["HADM_ID"].map(normalize_id)
    temporal["drugbank_id"] = temporal["drugbank_id"].map(normalize_id)

    # 关键 inner join：时间支路只给 static branch 最终保留的 entity 做 annotation。
    aligned = temporal.merge(
        final_entities,
        on=["patient_id", "hadm_id", "drugbank_id"],
        how="inner",
        validate="many_to_one",
    )

    # 每个 static entity 对应一条 lineage 记录。即使 STARTDATE 全缺失，也保留 source rows；
    # 理论上 source rows 本身不应缺失，因为 static/temporal 都来自同一 PRESCRIPTIONS master。
    aligned_groups = {
        (normalize_id(sid), normalize_id(hadm), normalize_id(dbid)): grp.copy()
        for (sid, hadm, dbid), grp in aligned.groupby(
            ["patient_id", "hadm_id", "drugbank_id"], sort=False
        )
    }
    lineage_rows: List[Dict[str, Any]] = []
    for _, ent in final_entities.iterrows():
        sid = normalize_id(ent["patient_id"])
        hadm = normalize_id(ent["hadm_id"])
        dbid = normalize_id(ent["drugbank_id"])
        grp = aligned_groups.get((sid, hadm, dbid))
        if grp is None:
            lineage_rows.append({
                "patient_id": sid,
                "hadm_id": hadm,
                "drugbank_id": dbid,
                "drug_name": db2name.get(dbid, ""),
                "n_source_rows": 0,
                "n_source_rows_with_startdate": 0,
                "source_row_ids": "[]",
                "source_ndcs": "[]",
                "source_drug_names": "[]",
                "source_startdates": "[]",
                "first_startdate": "",
                "has_valid_startdate": False,
            })
            continue
        grp = grp.sort_values(["STARTDATE", "ROW_ID"], kind="mergesort", na_position="last")
        valid_dates = grp["STARTDATE"].dropna()
        lineage_rows.append({
            "patient_id": sid,
            "hadm_id": hadm,
            "drugbank_id": dbid,
            "drug_name": db2name.get(dbid, ""),
            "n_source_rows": int(len(grp)),
            "n_source_rows_with_startdate": int(grp["STARTDATE"].notna().sum()),
            "source_row_ids": _json_list(grp["ROW_ID"].tolist()),
            "source_ndcs": _json_list(grp["NDC_RAW"].tolist()),
            "source_drug_names": _json_list(grp["DRUG"].tolist()),
            "source_startdates": json.dumps(
                [pd.Timestamp(x).isoformat() if pd.notna(x) else None for x in grp["STARTDATE"].tolist()],
                ensure_ascii=False,
            ),
            "first_startdate": (
                pd.Timestamp(valid_dates.min()).isoformat() if len(valid_dates) else ""
            ),
            "has_valid_startdate": bool(len(valid_dates)),
        })
    lineage_df = pd.DataFrame(lineage_rows)
    if lineage_df.duplicated(["patient_id", "hadm_id", "drugbank_id"]).any():
        raise ValueError("drug_temporal_lineage is not one-row-per-static-entity")
    n_lineage_missing_source = int((lineage_df["n_source_rows"] == 0).sum())
    if n_lineage_missing_source:
        raise ValueError(
            f"{n_lineage_missing_source} static medication entities cannot be traced back to raw PRESCRIPTIONS rows"
        )

    # 对所有最终 static entities 左连接首次有效时间，保证一行一个最终药物标签。
    valid = aligned.dropna(subset=["STARTDATE"]).copy()
    first_valid = (
        valid.groupby(["patient_id", "hadm_id", "drugbank_id"], as_index=False)["STARTDATE"]
        .min()
        .rename(columns={"STARTDATE": "FIRST_STARTDATE"})
    )
    first = final_entities.merge(
        first_valid,
        on=["patient_id", "hadm_id", "drugbank_id"],
        how="left",
        validate="one_to_one",
    )
    first["has_valid_startdate"] = first["FIRST_STARTDATE"].notna()
    first["med_id"] = first["drugbank_id"].map(med_voc.word2idx).astype(int)
    first["drug_name"] = first["drugbank_id"].map(db2name)

    if granularity == "day":
        first["EVENT_TIME"] = first["FIRST_STARTDATE"].dt.normalize()
    else:
        first["EVENT_TIME"] = first["FIRST_STARTDATE"]

    timed = first[first["has_valid_startdate"]].copy()
    timed = timed.sort_values(
        ["patient_id", "hadm_id", "EVENT_TIME", "med_id"], kind="mergesort"
    ).reset_index(drop=True)

    event_map: Dict[Key, List[Dict[str, Any]]] = {}
    event_index_by_entity: Dict[Tuple[str, str, str], int] = {}
    meds_per_event: List[int] = []
    event_counts_all_visits: List[int] = []
    first_event_med_total = 0
    timed_med_total = 0
    visits_with_multi_med_tie = 0
    start_before_admit_day = 0
    start_after_discharge_day = 0

    final_keys = [
        (normalize_id(r["patient_id"]), normalize_id(r["hadm_id"]))
        for r in final_df[["patient_id", "hadm_id"]].to_dict(orient="records")
    ]

    # 先构造有时间信息的 visits。
    for (sid, hadm), visit_first in timed.groupby(["patient_id", "hadm_id"], sort=False):
        key = (normalize_id(sid), normalize_id(hadm))
        events: List[Dict[str, Any]] = []
        admit_dt = pd.to_datetime(admissions_meta.get(key, {}).get("admittime", ""), errors="coerce")

        for event_index, (event_time, event_df) in enumerate(visit_first.groupby("EVENT_TIME", sort=True)):
            event_df = event_df.sort_values("med_id", kind="mergesort")
            dbids = event_df["drugbank_id"].astype(str).tolist()
            med_ids = event_df["med_id"].astype(int).tolist()
            names = event_df["drug_name"].astype(str).tolist()

            day_offset: Optional[int] = None
            if pd.notna(admit_dt) and pd.notna(event_time):
                day_offset = int((pd.Timestamp(event_time).normalize() - admit_dt.normalize()).days)

            events.append({
                "event_index": int(event_index),
                "startdate": pd.Timestamp(event_time).isoformat(),
                "day_offset_from_admission": day_offset,
                "drugbank_ids": dbids,
                "drug_ids": med_ids,
                "drug_names": names,
                "unordered_within_event": True,
            })
            meds_per_event.append(len(dbids))
            for dbid in dbids:
                event_index_by_entity[(key[0], key[1], dbid)] = int(event_index)

        event_map[key] = events
        timed_med_total += sum(len(e["drugbank_ids"]) for e in events)
        first_event_med_total += len(events[0]["drugbank_ids"]) if events else 0
        if any(len(e["drugbank_ids"]) > 1 for e in events):
            visits_with_multi_med_tie += 1

    # 所有最终 visits（包括完全没有有效 STARTDATE 的 visit）都进入 event-count 统计。
    for key in final_keys:
        event_counts_all_visits.append(len(event_map.get(key, [])))

    # 日粒度异常统计：同一天 00:00 vs 实际入院时刻不再错误计为“入院前”。
    for _, r in timed.iterrows():
        key = (normalize_id(r["patient_id"]), normalize_id(r["hadm_id"]))
        ts = pd.Timestamp(r["FIRST_STARTDATE"])
        admit_dt = pd.to_datetime(admissions_meta.get(key, {}).get("admittime", ""), errors="coerce")
        disch_dt = pd.to_datetime(admissions_meta.get(key, {}).get("dischtime", ""), errors="coerce")
        if pd.notna(admit_dt) and ts.normalize() < admit_dt.normalize():
            start_before_admit_day += 1
        if pd.notna(disch_dt) and ts.normalize() > disch_dt.normalize():
            start_after_discharge_day += 1

    # 写回 event_index，并保持 first_start_df 与 static entity assignments 一一对应。
    first["event_index"] = first.apply(
        lambda r: event_index_by_entity.get(
            (normalize_id(r["patient_id"]), normalize_id(r["hadm_id"]), normalize_id(r["drugbank_id"])),
            pd.NA,
        ),
        axis=1,
    )
    first["first_startdate"] = first["FIRST_STARTDATE"].map(
        lambda x: pd.Timestamp(x).isoformat() if pd.notna(x) else ""
    )
    first["event_time"] = first["EVENT_TIME"].map(
        lambda x: pd.Timestamp(x).isoformat() if pd.notna(x) else ""
    )
    first["day_offset_from_admission"] = first.apply(
        lambda r: (
            int(
                (
                    pd.Timestamp(r["FIRST_STARTDATE"]).normalize()
                    - pd.to_datetime(
                        admissions_meta.get(
                            (normalize_id(r["patient_id"]), normalize_id(r["hadm_id"])), {}
                        ).get("admittime", ""),
                        errors="coerce",
                    ).normalize()
                ).days
            )
            if pd.notna(r["FIRST_STARTDATE"])
            and pd.notna(
                pd.to_datetime(
                    admissions_meta.get(
                        (normalize_id(r["patient_id"]), normalize_id(r["hadm_id"])), {}
                    ).get("admittime", ""),
                    errors="coerce",
                )
            )
            else pd.NA
        ),
        axis=1,
    )

    first_start_df = first[[
        "patient_id", "hadm_id", "drugbank_id", "drug_name", "med_id",
        "has_valid_startdate", "first_startdate", "event_time", "event_index",
        "day_offset_from_admission",
    ]].copy()

    # 安全性检查：有时间标签的 entity 必须是 static entity 子集；绝不允许 temporal extra labels。
    static_keys = set(map(tuple, final_entities[["patient_id", "hadm_id", "drugbank_id"]].astype(str).values))
    timed_keys = set(map(tuple, timed[["patient_id", "hadm_id", "drugbank_id"]].astype(str).values))
    extra = timed_keys - static_keys
    if extra:
        raise ValueError(f"Temporal branch introduced entities outside static FLAME labels: {list(extra)[:5]}")

    ev = np.asarray(event_counts_all_visits, dtype=float)
    mpe = np.asarray(meds_per_event, dtype=float) if meds_per_event else np.asarray([], dtype=float)
    total_static_entities = int(len(first_start_df))
    timed_entities = int(first_start_df["has_valid_startdate"].sum())
    missing_entities = total_static_entities - timed_entities
    per_visit_missing = (
        first_start_df.groupby(["patient_id", "hadm_id"])["has_valid_startdate"]
        .apply(lambda s: int((~s.astype(bool)).sum()))
    )
    n_final_visits = int(len(final_keys))
    visits_with_any_event = int(sum(x > 0 for x in event_counts_all_visits))

    temporal_stats = {
        "event_granularity": granularity,
        "final_static_entity_assignments": total_static_entities,
        "entity_assignments_with_valid_startdate": timed_entities,
        "entity_assignments_missing_startdate": missing_entities,
        "temporal_entity_coverage": float(timed_entities / total_static_entities) if total_static_entities else 0.0,
        "final_visits": n_final_visits,
        "visits_with_temporal_events": visits_with_any_event,
        "visits_without_any_valid_temporal_event": int(n_final_visits - visits_with_any_event),
        "visits_with_at_least_one_untimed_static_drug": int((per_visit_missing > 0).sum()),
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
        "fraction_visits_with_multi_drug_tie": (
            float(visits_with_multi_med_tie / visits_with_any_event) if visits_with_any_event else 0.0
        ),
        "fraction_timed_drugs_in_first_event": (
            float(first_event_med_total / timed_med_total) if timed_med_total else 0.0
        ),
        "first_start_before_admission_day_count": int(start_before_admit_day),
        "first_start_after_discharge_day_count": int(start_after_discharge_day),
        "temporal_extra_entity_count": 0,
        "static_temporal_nonidentity_note": (
            "Timed entities are a subset of static labels; static drugs with missing STARTDATE are kept and should mask temporal loss"
        ),
        "lineage_source_rows_aligned_to_final_entities": int(len(aligned)),
        "lineage_entity_rows": int(len(lineage_df)),
        "lineage_entities_missing_source_rows": int(n_lineage_missing_source),
        "lineage_is_one_row_per_static_entity": bool(len(lineage_df) == len(final_entities)),
    }
    return event_map, first_start_df, lineage_df, temporal_stats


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
    audit_rows: List[Dict[str, Any]] = []
    fragments: Counter = Counter()
    view_counts: Counter = Counter()
    source_counts: Counter = Counter()
    mapping_counts: Counter = Counter()
    for row in aligned_rows:
        med0 = row["med0"]
        for view, observed in zip(EVIDENCE_VIEW_ORDER, row["view_mask"]):
            view_counts[view] += int(observed)
        source_counts[med0["source_status"]] += 1
        mapping_counts[med0["mapping_status"]] += 1
        for item in med0["unmapped_fragments"]:
            fragments[item["segment"]] += 1
        audit_rows.append({
            "patient_id": row["patient_id"], "hadm_id": row["hadm_id"],
            "source_status": med0["source_status"], "mapping_status": med0["mapping_status"],
            "mapping_complete": med0["mapping_complete"], "med0_text": med0["text"],
            "med0_med_ids": json.dumps(med0["med_ids"]),
            "med0_drugbank_ids": json.dumps(med0["drugbank_ids"]),
            "out_of_vocab_drugbank_ids": json.dumps(med0["out_of_vocab_drugbank_ids"]),
            "matched_mentions": json.dumps(med0["matched_mentions"], ensure_ascii=False),
            "unmapped_fragments": json.dumps(med0["unmapped_fragments"], ensure_ascii=False),
        })
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(audit_rows).to_csv(out_dir / "med0_mapping_audit.csv", index=False)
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
    return stats


# -----------------------------------------------------------------------------
# 7. Baseline-compatible records + rich records/aligned JSONL
# -----------------------------------------------------------------------------

def build_records_final(df: pd.DataFrame, diag_voc: Voc, med_voc: Voc, pro_voc: Voc) -> List[List[List[List[int]]]]:
    """传统 baseline 兼容格式：[diag_ids, proc_ids, med_ids]。"""
    records: List[List[List[List[int]]]] = []
    for patient_id in df["patient_id"].unique():
        item_df = df[df["patient_id"] == patient_id]
        patient: List[List[List[int]]] = []
        for _, row in item_df.iterrows():
            diag_raw = code_list(row["ICD_CODE"])
            proc_raw = code_list(row["PRO_CODE"])
            med_raw = code_list(row["drugbank_id"])
            patient.append([
                [diag_voc.word2idx[x] for x in diag_raw],
                [pro_voc.word2idx[x] for x in proc_raw],
                [med_voc.word2idx[x] for x in med_raw],
            ])
        records.append(patient)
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
) -> Tuple[List[List[Dict[str, Any]]], List[Dict[str, Any]], pd.DataFrame]:
    records_rich: List[List[Dict[str, Any]]] = []
    aligned_rows: List[Dict[str, Any]] = []
    key_rows: List[Dict[str, Any]] = []
    if med0_mapper is None:
        med0_mapper = Med0NameMapper(db2name, med_voc)

    for patient_index, patient_id in enumerate(df["patient_id"].unique()):
        item_df = df[df["patient_id"] == patient_id].reset_index(drop=True)
        patient_visits: List[Dict[str, Any]] = []

        history_diag_codes: List[List[str]] = []
        history_proc_codes: List[List[str]] = []
        history_med_codes: List[List[str]] = []
        history_med_names: List[List[str]] = []
        history_diag_descs: List[List[str]] = []
        history_proc_descs: List[List[str]] = []

        for visit_index, row in item_df.iterrows():
            hadm_id = normalize_id(row["hadm_id"])
            key = (normalize_id(patient_id), hadm_id)
            text_row = text_rows.get(key)

            diag_raw = code_list(row["ICD_CODE"])
            proc_raw = code_list(row["PRO_CODE"])
            med_raw = code_list(row["drugbank_id"])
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

            rich_visit = {
                "patient_id": as_int_or_str(patient_id),
                "hadm_id": as_int_or_str(hadm_id),
                "visit_index": int(visit_index),
                "admittime": normalize_id(row.get("admittime", "")),
                "dischtime": normalize_id(row.get("dischtime", "")),
                "diag": diag_ids,
                "proc": proc_ids,
                "med": med_ids,
                "diag_raw": diag_raw,
                "proc_raw": proc_raw,
                "med_raw": med_raw,                 # DrugBank IDs
                "med_names": med_names,             # LLM-facing canonical names
                "medication_events": med_events,    # valid STARTDATE partial order
                "untimed_med_raw": untimed_med_raw,   # static labels lacking valid STARTDATE
                "temporal_coverage": (
                    float((len(med_raw) - len(untimed_med_raw)) / len(med_raw)) if med_raw else 0.0
                ),
                "has_text": bool(text_row),
                **view_metadata,
                "med0": med0_metadata,
                "med0_mask": med0_mask,
            }
            patient_visits.append(rich_visit)

            aligned = {
                "patient_id": normalize_id(patient_id),
                "hadm_id": hadm_id,
                "visit_index": int(visit_index),
                "chartdate": normalize_id((text_row or {}).get("chartdate", ""))
                or normalize_id(row.get("admittime", ""))[:10],
                "demo": default_demo(text_row),
                "history": {
                    "diag_visits": [list(x) for x in history_diag_codes],
                    "proc_visits": [list(x) for x in history_proc_codes],
                    "med_visits": [list(x) for x in history_med_codes],
                    "med_name_visits": [list(x) for x in history_med_names],
                    "diag_desc_visits": [list(x) for x in history_diag_descs],
                    "proc_desc_visits": [list(x) for x in history_proc_descs],
                },
                "current": {
                    "diag_codes": diag_raw,
                    "proc_codes": proc_raw,
                    "med_codes": med_raw,
                    "med_names": med_names,
                    "diag_descs": diag_descs,
                    "proc_descs": proc_descs,
                    "diag_ids": diag_ids,
                    "proc_ids": proc_ids,
                    "med_ids": med_ids,
                    "medication_events": med_events,
                    "untimed_med_codes": untimed_med_raw,
                },
                # 保留 MECBI 原始抽取，便于现有 embedding/prompt 代码继续读取。
                "bg_text": (text_row or {}).get("bg_text", {}) or {},
                "bg_meta": (text_row or {}).get("bg_meta", {}) or {},
                "aux_text": (text_row or {}).get("aux_text", {}) or {},
                # 新增结构化 evidence hierarchy；训练时可据此构造 E1/E1+E2/E1+E2+E3。
                "evidence_components": evidence,
                **view_metadata,
                "med0": med0_metadata,
                "med0_mask": med0_mask,
                "task_meta": {
                    "patient_index": int(patient_index),
                    "source_text_line_no": int((text_row or {}).get("_source_line_no", -1)),
                    "admittime": normalize_id(row.get("admittime", "")),
                    "dischtime": normalize_id(row.get("dischtime", "")),
                    "has_text": bool(text_row),
                    "medication_label_space": "DrugBank entity",
                    "temporal_supervision": (
                        "static FLAME labels + first STARTDATE side-car; missing times are masked"
                    ),
                    "temporal_coverage": (
                        float((len(med_raw) - len(untimed_med_raw)) / len(med_raw)) if med_raw else 0.0
                    ),
                },
            }
            aligned_rows.append(aligned)
            key_rows.append({
                "patient_index": int(patient_index),
                "patient_id": normalize_id(patient_id),
                "hadm_id": hadm_id,
                "visit_index": int(visit_index),
                "admittime": normalize_id(row.get("admittime", "")),
                "dischtime": normalize_id(row.get("dischtime", "")),
                "has_text": bool(text_row),
                "n_med_events": int(len(med_events)),
                "n_medications": int(len(med_raw)),
            })

            history_diag_codes.append(diag_raw)
            history_proc_codes.append(proc_raw)
            history_med_codes.append(med_raw)
            history_med_names.append(med_names)
            history_diag_descs.append(diag_descs)
            history_proc_descs.append(proc_descs)

        records_rich.append(patient_visits)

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

def build_structured_aligned_rows(records_rich: Sequence[Sequence[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for patient_index, patient in enumerate(records_rich):
        for visit in patient:
            rows.append({
                "patient_index": int(patient_index),
                "patient_id": normalize_id(visit["patient_id"]),
                "hadm_id": normalize_id(visit["hadm_id"]),
                "visit_index": int(visit["visit_index"]),
                "admittime": normalize_id(visit.get("admittime", "")),
                "dischtime": normalize_id(visit.get("dischtime", "")),
                "diag_codes": list(visit["diag_raw"]),
                "proc_codes": list(visit["proc_raw"]),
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
    return rows


def write_structured_csv(rows: Sequence[Dict[str, Any]], path: Path) -> None:
    serializable: List[Dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        for key in (
            "diag_codes", "proc_codes", "med_codes", "med_names",
            "diag_ids", "proc_ids", "med_ids", "medication_events", "untimed_med_codes",
        ):
            item[key] = json.dumps(item.get(key, []), ensure_ascii=False)
        serializable.append(item)
    ensure_parent(path)
    pd.DataFrame(serializable).to_csv(path, index=False)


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
    rich_keys = [
        (normalize_id(v["patient_id"]), normalize_id(v["hadm_id"]))
        for patient in records_rich for v in patient
    ]
    text_keys = [
        (normalize_id(r["patient_id"]), normalize_id(r["hadm_id"])) for r in aligned_rows
    ]
    file_keys = [
        (normalize_id(r["patient_id"]), normalize_id(r["hadm_id"]))
        for r in key_df.to_dict(orient="records")
    ]
    if rich_keys != text_keys or rich_keys != file_keys:
        raise ValueError("Output order mismatch among records_rich / aligned JSONL / task keys")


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
    ddi_stats: Optional[Dict[str, Any]],
    args: argparse.Namespace,
) -> Dict[str, Any]:
    raw_keys = final_visit_key_set(structured_before_text)
    final_keys = final_visit_key_set(final_df)
    text_keys = set(text_rows.keys())
    return {
        "source": {
            "structured_logic": "exact FLAME static DrugBank preprocessing; STARTDATE retained only in a side-car temporal lineage branch",
            "text_logic": "MECBI deterministic discharge-summary extraction; modality availability is aligned by (SUBJECT_ID,HADM_ID)",
            "text_jsonl": str(args.text_jsonl),
            "notes_csv_for_audit": str(args.notes_csv),
            "text_cohort_policy": args.text_cohort_policy,
            "final_min_visits": int(args.final_min_visits),
            "event_granularity": args.event_granularity,
            "flame_top_k_argument": int(args.flame_top_k),
            "exact_flame_topk_inclusive": bool(args.exact_flame_topk),
            "min_code_occurrences_strict_gt": int(args.min_code_occurrences),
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
        "temporal": temporal_stats,
        "ddi": ddi_stats,
    }


# -----------------------------------------------------------------------------
# 10. 主流程
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[2] / "data" / "mimic3"
    input_dir = root / "raw"
    mapping_dir = root / "mapping"
    out_dir = root / "processed"
    output_dir = out_dir / "auxiliary"

    parser = argparse.ArgumentParser(
        description="Build FLAME-compatible DrugBank labels + MECBI evidence + STARTDATE temporal events"
    )

    # 用户当前目录约定：所有输入都在 input_cur/。
    parser.add_argument("--prescriptions-csv", type=Path, default=input_dir / "PRESCRIPTIONS.csv")
    parser.add_argument("--diagnoses-csv", type=Path, default=input_dir / "DIAGNOSES_ICD.csv")
    parser.add_argument("--procedures-csv", type=Path, default=input_dir / "PROCEDURES_ICD.csv")
    parser.add_argument("--admissions-csv", type=Path, default=input_dir / "ADMISSIONS.csv")
    parser.add_argument("--ndc2db-csv", type=Path, default=mapping_dir / "ndc2db_all.csv")
    parser.add_argument("--drugbank-info-csv", type=Path, default=mapping_dir / "drugbank_drugs_info.csv")
    parser.add_argument("--drugbank2name-csv", type=Path, default=mapping_dir / "drugbank2name.csv")
    parser.add_argument("--ddi-data-csv", type=Path, default=mapping_dir / "ddi_data_all.csv")
    parser.add_argument("--text-jsonl", type=Path, default=out_dir / "background.jsonl")
    parser.add_argument(
        "--med0-aliases-csv", type=Path, default=None,
        help="Optional reviewed alias,drugbank_id CSV for home-medication identity mapping; ambiguous aliases are quarantined",
    )
    parser.add_argument(
        "--notes-csv",
        type=Path,
        default=input_dir / "NOTEEVENTS.csv",
        help="Optional raw NOTEEVENTS.csv used only to audit why a structured visit has no extracted text",
    )

    parser.add_argument("--out-dir", type=Path, default=out_dir)
    parser.add_argument("--output-dir", type=Path, default=output_dir)
    parser.add_argument(
        "--out-aligned-jsonl",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--text-cohort-policy",
        choices=["intersection", "structured-all"],
        default="intersection",
        help=(
            "intersection: final task keeps only visits that have both structured data and extracted text (recommended); "
            "structured-all: keep all structured visits and leave missing text views empty"
        ),
    )
    parser.add_argument("--final-min-visits", type=int, default=1)
    parser.add_argument("--flame-top-k", type=int, default=200)
    parser.add_argument(
        "--exact-flame-topk",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reproduce FLAME loc[:K] inclusive behavior (K=200 -> up to 201 candidate drugs)",
    )
    parser.add_argument(
        "--min-code-occurrences",
        type=int,
        default=5,
        help="FLAME keeps diagnosis/procedure codes with occurrence count > K; default K=5",
    )
    parser.add_argument(
        "--event-granularity",
        choices=["day", "timestamp"],
        default="day",
        help="Group first medication starts by natural day (recommended) or exact timestamp",
    )
    parser.add_argument("--seed", type=int, default=1203)
    parser.add_argument("--shuffle-patient-split", action="store_true")
    parser.add_argument(
        "--primary-split",
        choices=["patient", "flame-row"],
        default="patient",
        help="split.pkl points to the selected policy; both split files are always saved",
    )
    parser.add_argument("--skip-ddi", action="store_true")
    parser.add_argument("--skip-ddi-mask", action="store_true")

    args = parser.parse_args()
    args.out_aligned_jsonl = args.out_aligned_jsonl or (args.out_dir / "visits.jsonl")

    args.out_voc = args.out_dir / "voc_final.pkl"
    args.out_records_final = args.out_dir / "records_final.pkl"
    args.out_records_rich = args.out_dir / "records_rich.pkl"
    args.out_structured_pkl = args.out_dir / "structured_task_aligned.pkl"
    args.out_structured_csv = args.out_dir / "structured_task_aligned.csv"
    # 保存“文本筛选之前”的严格 FLAME structured cohort，供复现/诊断使用。
    # 注意：这不是模型最终输入文件，而是用于检查 FLAME note cohort 与 MECBI note cohort 的中间快照。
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
    args.out_drug_first = args.out_dir / "drug_first_startdate.csv"
    args.out_drug_lineage = args.out_dir / "drug_temporal_lineage.csv"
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
        args.prescriptions_csv,
        args.diagnoses_csv,
        args.procedures_csv,
        args.admissions_csv,
        args.ndc2db_csv,
        args.drugbank_info_csv,
        args.drugbank2name_csv,
    ]
    if not args.skip_ddi:
        required.append(args.ddi_data_csv)
    if args.text_cohort_policy == "intersection":
        required.append(args.text_jsonl)
    if args.med0_aliases_csv is not None:
        required.append(args.med0_aliases_csv)
    missing = [str(p) for p in required if not Path(p).exists()]
    if missing:
        raise FileNotFoundError("Missing required input files:\n  " + "\n  ".join(missing))


def main() -> None:
    args = parse_args()
    check_inputs(args)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("[1/10] Build exact FLAME static medication branch + independent temporal lineage branch...")
    master_med = load_prescriptions_master(args.prescriptions_csv)

    # ---- Branch A: exact FLAME static medication preprocessing ----
    med_static = med_process_flame_static(master_med)
    multi_visit = process_visit_lg2(med_static)
    med_static = med_static.merge(
        multi_visit[["SUBJECT_ID"]], on="SUBJECT_ID", how="inner"
    ).reset_index(drop=True)
    med_static, static_mapping_stats = map_ndc_to_drugbank_static_flame(
        med_static, args.ndc2db_csv
    )
    med_static = filter_flame_top_med(
        med_static, args.flame_top_k, args.exact_flame_topk
    )

    db2smiles_all, db2smiles_stats = load_db2smiles(args.drugbank_info_csv)
    med_static = med_static[
        med_static["drugbank_id"].isin(set(db2smiles_all))
    ].reset_index(drop=True)
    med_static = med_static.sort_values(
        ["SUBJECT_ID", "HADM_ID"], kind="mergesort"
    ).reset_index(drop=True)

    # ---- Branch B: raw prescription lineage with STARTDATE ----
    # 同样只保留 FLAME 的 multi-visit patients，但不做日期去重、不做 top-K 计数。
    med_temporal_source = med_process_temporal_source(master_med)
    med_temporal_source = med_temporal_source.merge(
        multi_visit[["SUBJECT_ID"]], on="SUBJECT_ID", how="inner"
    ).reset_index(drop=True)
    med_temporal_mapped, temporal_mapping_stats = map_ndc_to_drugbank_temporal_lineage(
        med_temporal_source, args.ndc2db_csv
    )
    mapping_stats = {**static_mapping_stats, **temporal_mapping_stats}

    print("[2/10] FLAME diagnosis/procedure preprocessing...")
    diag = diag_process_flame(args.diagnoses_csv)
    pro = procedure_process_flame(args.procedures_csv)

    print("[3/10] Iterative admission intersection + low-frequency code filtering...")
    med_long, diag_long, pro_long, structured, combine_stats = combine_flame_structured(
        med_static,
        diag,
        pro,
        min_code_occurrences=args.min_code_occurrences,
    )

    admissions_meta = load_admissions_meta(args.admissions_csv)
    structured = enrich_and_sort_structured(structured, admissions_meta)
    structured = filter_final_min_visits(structured, args.final_min_visits)
    structured_before_text = structured.copy()

    # 持久化“尚未做模态对齐”的 structured cohort。
    # V4 将文本可用性视为独立模态条件，而不是结构化预处理的一部分。
    dump_pickle(structured_before_text, args.out_structured_before_text_pkl)
    ensure_parent(args.out_structured_before_text_csv)
    structured_before_text.to_csv(args.out_structured_before_text_csv, index=False)

    print("[4/10] Align MECBI text as a separate modality and audit structured-only visits...")
    if args.text_jsonl.exists():
        text_rows, text_stats = load_text_rows(args.text_jsonl)
    else:
        text_rows, text_stats = {}, {
            "source_text_path": str(args.text_jsonl),
            "source_text_rows": 0,
            "source_text_valid_key_rows": 0,
            "source_text_invalid_key_rows": 0,
            "source_text_duplicate_key_rows": 0,
            "source_text_duplicate_keys": 0,
        }

    # V4 核心：不要把“结构化有记录但没有文本”误认为文本规则过滤。
    # 先显式拆成 with-text / missing-text 两个 cohort，再由策略决定最终任务集合。
    structured_with_text, structured_missing_text = split_structured_by_text_availability(
        structured_before_text, text_rows
    )
    dump_pickle(structured_with_text, args.out_structured_with_text_pkl)
    ensure_parent(args.out_structured_with_text_csv)
    structured_with_text.to_csv(args.out_structured_with_text_csv, index=False)
    dump_pickle(structured_missing_text, args.out_structured_missing_text_pkl)
    ensure_parent(args.out_structured_missing_text_csv)
    structured_missing_text.to_csv(args.out_structured_missing_text_csv, index=False)

    # 原始 NOTEEVENTS 只用于说明 missing-text 的原因，不参与最终样本构造。
    raw_discharge_keys, raw_note_stats = load_raw_discharge_summary_keys(args.notes_csv)
    missing_text_audit = build_missing_text_audit(
        structured_missing_text,
        raw_discharge_keys,
        bool(raw_note_stats.get("raw_notes_audit_available", False)),
    )
    ensure_parent(args.out_missing_text_audit_csv)
    missing_text_audit.to_csv(args.out_missing_text_audit_csv, index=False)

    if args.text_cohort_policy == "intersection":
        # 当前渐进证据方法依赖文本，因此默认只保留真正同时具备结构化数据和文本的 visits。
        structured = structured_with_text.copy()
    else:
        # 仅用于敏感性/调试：保留所有 structured visits；缺失文本的 E1/E2 会为空。
        structured = structured_before_text.copy()

    structured = filter_final_min_visits(structured, args.final_min_visits)

    structured_keys = final_visit_key_set(structured_before_text)
    extracted_text_keys = set(text_rows.keys())
    raw_discharge_in_structured = structured_keys & raw_discharge_keys
    extracted_in_structured = structured_keys & extracted_text_keys
    audit_reason_counts = (
        missing_text_audit["missing_text_reason"].value_counts().to_dict()
        if not missing_text_audit.empty else {}
    )
    text_alignment_stats = {
        **raw_note_stats,
        "structured_with_extracted_text_visits": int(len(structured_with_text)),
        "structured_missing_extracted_text_visits": int(len(structured_missing_text)),
        "structured_with_raw_discharge_summary_visits": int(len(raw_discharge_in_structured)),
        "structured_raw_discharge_but_missing_extracted_jsonl": int(
            len(raw_discharge_in_structured - extracted_in_structured)
        ),
        "structured_extracted_jsonl_without_raw_discharge_summary": int(
            len(extracted_in_structured - raw_discharge_in_structured)
        ) if raw_note_stats.get("raw_notes_audit_available", False) else None,
        "missing_text_reason_counts": {str(k): int(v) for k, v in audit_reason_counts.items()},
        "final_text_cohort_policy": args.text_cohort_policy,
    }

    # 注意：static long-form med 只用于 FLAME cohort construction；时间信息从独立 temporal lineage branch 回溯。
    final_keys = final_visit_key_set(structured)
    med_long = filter_long_table_to_visit_keys(med_long, final_keys)

    print("[5/10] Build vocabularies + DrugBank canonical names...")
    diag_voc, med_voc, pro_voc = build_vocabs(structured)
    db2name = load_drugbank_name_map(args.drugbank2name_csv)
    validate_drug_names(med_voc, db2name)
    name_stats = save_medication_name_maps(med_voc, db2name, args.output_dir)

    # 重新限制 SMILES 到最终 vocabulary，并保存，便于 FLAME/SafeDrug-style baseline 直接使用。
    db2smiles = filter_db2smiles_for_vocab(db2smiles_all, med_voc)
    dump_pickle(db2smiles, args.out_db2smiles)

    print("[6/10] Align raw prescription lineage back to static labels and build first-STARTDATE events...")
    event_map, first_start_df, lineage_df, temporal_stats = build_temporal_medication_events(
        med_temporal_mapped,
        structured,
        med_voc,
        db2name,
        admissions_meta,
        granularity=args.event_granularity,
    )
    ensure_parent(args.out_drug_first)
    first_start_df.to_csv(args.out_drug_first, index=False)
    ensure_parent(args.out_drug_lineage)
    lineage_df.to_csv(args.out_drug_lineage, index=False)

    # 便于后续 DP/生成式训练独立读取：保留 static set、timed events 和 untimed labels。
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
                ~visit_first["has_valid_startdate"].astype(bool), "drugbank_id"
            ].astype(str).tolist()
        event_rows.append({
            "patient_id": key[0],
            "hadm_id": key[1],
            "static_drugbank_ids": static_dbids,
            "medication_events": event_map.get(key, []),
            "untimed_drugbank_ids": untimed,
            "temporal_coverage": (
                float((len(static_dbids) - len(untimed)) / len(static_dbids)) if static_dbids else 0.0
            ),
        })
    write_jsonl(event_rows, args.out_med_events)

    print("[7/10] Build baseline-compatible and rich records...")
    med0_mapper = Med0NameMapper(db2name, med_voc, args.med0_aliases_csv)
    records_final = build_records_final(structured, diag_voc, med_voc, pro_voc)
    records_rich, aligned_rows, key_df = build_rich_and_aligned_text(
        structured,
        text_rows,
        event_map,
        diag_voc,
        med_voc,
        pro_voc,
        db2name,
        med0_mapper=med0_mapper,
    )
    validate_output_key_order(records_rich, aligned_rows, key_df)
    evidence_metadata_stats = save_evidence_metadata_audit(aligned_rows, args.out_dir, med0_mapper)
    structured_rows = build_structured_aligned_rows(records_rich)

    dump_pickle({"diag_voc": diag_voc, "med_voc": med_voc, "pro_voc": pro_voc}, args.out_voc)
    dump_pickle(records_final, args.out_records_final)
    dump_pickle(records_rich, args.out_records_rich)
    dump_pickle(structured_rows, args.out_structured_pkl)
    write_structured_csv(structured_rows, args.out_structured_csv)
    dump_pickle(key_df.to_dict(orient="records"), args.out_task_keys_pkl)
    ensure_parent(args.out_task_keys_csv)
    key_df.to_csv(args.out_task_keys_csv, index=False)
    write_jsonl(aligned_rows, args.out_aligned_jsonl)

    print("[8/10] Build EHR co-occurrence and DrugBank DDI matrices...")
    ehr_adj = build_ehr_adjacency(records_final, len(med_voc.idx2word))
    dump_pickle(ehr_adj, args.out_ehr_adj)

    ddi_stats: Optional[Dict[str, Any]] = None
    if not args.skip_ddi:
        ddi_adj, ddi_synergy, ddi_stats = build_drugbank_ddi_matrices(med_voc, args.ddi_data_csv)
        dump_pickle(ddi_adj, args.out_ddi)
        dump_pickle(ddi_synergy, args.out_ddi_synergy)

    print("[9/10] Build optional BRICS substructure mask...")
    brics_stats: Optional[Dict[str, Any]] = None
    if not args.skip_ddi_mask:
        ddi_mask, substructures, brics_stats = build_brics_mask(db2smiles, med_voc)
        dump_pickle(ddi_mask, args.out_ddi_mask)
        dump_pickle(substructures, args.out_substructures)

    print("[10/10] Save both patient-level and FLAME row-level splits + stats...")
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
        "drug_first_startdate_csv": str(args.out_drug_first),
        "drug_temporal_lineage_csv": str(args.out_drug_lineage),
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
