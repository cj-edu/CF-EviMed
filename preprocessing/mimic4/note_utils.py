
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared MIMIC-IV preprocessing helpers for the optimized v11j pipeline.

This module provides CSV/date utilities, section-header detection, clinical
field extraction/cleaning, and admission-order helpers. It is imported by
`extract_notes.py` and is not
the pipeline entrypoint. Run that v11j script to generate the FLAME-style JSONL.

The downstream JSONL interface remains compatible with the MIMIC-III pipeline:
`demo`, `history`, `current`, `bg_text`, `bg_meta`, and `aux_text`.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections import defaultdict, Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

# MIMIC discharge summaries can exceed the default csv field size limit.
csv.field_size_limit(10**8)


@dataclass
class LineSpan:
    text: str
    start: int
    end: int


@dataclass
class HeaderAnchor:
    section: str
    level: str          # section / subsection
    header_start: int
    header_end: int
    header_text: str
    score: int
    source: str
    reasons: List[str]

# -----------------------------
# CSV utilities
# -----------------------------

def sniff_dialect(csv_path: str) -> csv.Dialect:
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        sample = f.read(65536)
    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|")
    except csv.Error:
        class Fallback(csv.excel):
            delimiter = ","
        return Fallback()


def read_csv_rows(csv_path: str) -> Iterable[dict]:
    dialect = sniff_dialect(csv_path)
    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f, dialect=dialect)
        for row in reader:
            # normalize keys to original keys but strip BOM/spaces
            clean = {}
            for k, v in row.items():
                kk = (k or "").replace("\ufeff", "").strip()
                clean[kk] = v
            yield clean



def first_present(d: dict, candidates: List[str], default: str = "") -> str:
    for c in candidates:
        if c not in d or d[c] is None:
            continue
        value = str(d[c]).strip()
        if value:
            return value
    return default



def normalize_id(x: Any) -> str:
    """Normalize CSV identifiers without changing ordinary string IDs."""
    if x is None:
        return ""
    s = str(x).strip()
    # Be tolerant of IDs that were accidentally exported through spreadsheets.
    if re.fullmatch(r"\d+\.0+", s):
        s = s.split(".", 1)[0]
    return s


# -----------------------------
# Column name helpers
# -----------------------------

SUBJECT_ID_CANDS = ["SUBJECT_ID", "subject_id", "PatientID", "patient_id"]
HADM_ID_CANDS = ["HADM_ID", "hadm_id", "EncounterID", "encounter_id", "visit_id"]
CHARTDATE_CANDS = ["CHARTDATE", "chartdate", "DATE", "date"]
CHARTTIME_CANDS = ["CHARTTIME", "charttime", "CHART_TIME", "chart_time"]
STORETIME_CANDS = ["STORETIME", "storetime", "STORE_TIME", "store_time"]
CATEGORY_CANDS = ["CATEGORY", "category"]
DESCRIPTION_CANDS = ["DESCRIPTION", "description"]
TEXT_CANDS = ["TEXT", "text", "NOTE_TEXT", "note_text"]

ADMITTIME_CANDS = ["ADMITTIME", "admittime", "ADMISSIONTIME", "admission_time"]
DISCHTIME_CANDS = ["DISCHTIME", "dischtime", "DISCHARGETIME", "discharge_time"]
DOB_CANDS = ["DOB", "dob", "DATE_OF_BIRTH", "date_of_birth"]
SEX_CANDS = ["GENDER", "gender", "SEX", "sex"]
ANCHOR_AGE_CANDS = ["anchor_age", "ANCHOR_AGE"]
ANCHOR_YEAR_CANDS = ["anchor_year", "ANCHOR_YEAR"]
ADMISSION_AGE_CANDS = ["age", "AGE", "age_at_admission", "admission_age"]

DIAG_CODE_CANDS = ["ICD9_CODE", "ICD10_CODE", "ICD_CODE", "code", "CODE", "diag_code"]
PROC_CODE_CANDS = ["ICD9_CODE", "ICD10_CODE", "ICD_CODE", "code", "CODE", "proc_code"]
SEQ_CANDS = ["SEQ_NUM", "seq_num", "SEQ", "seq"]


# -----------------------------
# Date helpers
# -----------------------------

DATE_FORMATS = [
    "%Y-%m-%d %H:%M:%S",
    "%Y-%m-%d %H:%M",
    "%Y-%m-%d",
    "%m/%d/%Y %H:%M:%S",
    "%m/%d/%Y",
]



def parse_dt(s: str) -> Optional[datetime]:
    """Parse MIMIC timestamps, including ISO and fractional-second variants."""
    s = (s or "").strip()
    if not s:
        return None
    candidate = s.replace("Z", "+00:00") if s.endswith("Z") else s
    try:
        dt = datetime.fromisoformat(candidate)
        # MIMIC timestamps are normally naive. If a custom export includes a
        # timezone, retain the displayed local wall time for within-dataset order.
        if dt.tzinfo is not None:
            dt = dt.replace(tzinfo=None)
        return dt
    except ValueError:
        pass
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def safe_age_at_admission(dob: Optional[datetime], admit: Optional[datetime]) -> Optional[int]:
    if dob is None or admit is None:
        return None
    age = admit.year - dob.year - ((admit.month, admit.day) < (dob.month, dob.day))
    # guard for deidentified oddities
    if age < 0 or age > 120:
        return None
    return age


# -----------------------------
# Section extraction
# -----------------------------

SEP = r"[\t \r\n:：\-—_/.,;()]*"

SECTION_ALIASES = {
    "chief_complaint": [
        "chief complaint", "chief complaints", "cc"
    ],
    "history_of_present_illness": [
        "history of present illness",
        "history of the present illness",
        "present illness",
        "hpi",
    ],
    "past_medical_history": [
        "past medical history",
        "past medical/surgical history",
        "past medical and surgical history",
        "past surgical history",
        "past history",
        "pmh",
        "psh",
    ],
    "allergies": [
        "allergies", "allergy", "drug allergies", "drug allergy"
    ],
    "social_history": [
        "social history", "sh"
    ],
    "family_history": [
        "family history", "fh"
    ],
    "physical_exam": [
        "physical exam",
        "physical examination",
        "pe",
        "admission physical exam",
        "admission physical examination",
        "initial physical exam",
        "initial physical examination",
        "physical exam on admission",
        "physical examination on admission",
        "physical exam upon admission",
        "physical examination upon admission",
        "physical exam at time of admission",
        "physical examination at time of admission",
        "physical exam on presentation",
        "physical examination on presentation",
        "physical exam upon presentation",
        "physical examination upon presentation",
        "physical exam on initial examination",
        "physical examination on initial examination",
        "exam on admission",
        "exam upon admission",
        "exam on presentation",
        "exam upon presentation",
        "admission pe",
        "admit pe",
        "admit h+p",
    ],
    "medications_on_admission": [
        "medications on admission",
        "medication on admission",
        "meds on admission",
        "admission medications",
        "admission medication",
        "admission meds",
        "admiting medication",
        "admiting medications",
        "admitting meds",
        "home medications",
        "home meds",
        "home medication",
        "medications prior to admission",
        "prior to admission medications",
        "pre admission medications",
        "preadmission medications",
        "pta medications",
    ],
    "medications_generic": [
        "medications",
        "medication",
        "meds",
        "medication list",
        # Ambiguous on its own in a discharge summary: route through the
        # strict generic-section admission-cue validator rather than treating
        # it as an explicit admission-medication heading.
        "current medications",
        "current medication",
        "current meds",
    ],
}

STOP_ALIASES = {
    "attending": [
        "attending",
        "attending physician",
    ],
    "major_procedure": [
        "major surgical or invasive procedure",
        "major surgical procedure",
        "major procedure",
    ],
    "review_of_systems": [
        "review of systems",
        "review of sytems",
        "ros",
    ],
    "other_medications": [
        "outpatient medications",
        "outpatient medication",
        "outpatient medicines",
        "outpatient medicine",
        "outpatient med",
        "outpatient meds",
        "preoperative medications",
        "preoperative medication",
        "preoperative meds",
        "pre-operative medications",
        "pre-operative medication",
        "pre-operative meds",
        "pre operative medications",
        "pre operative medication",
        "pre operative meds",
        "preop medications",
        "preop medication",
        "preop meds",
        "pre-op medications",
        "pre-op medication",
        "pre-op meds",
        "pre op medications",
        "pre op medication",
        "pre op meds",
    ],
    "pertinent_results": [
        "pertinent results",
        "initial labs",
        "labs on admission",
        "laboratory studies",
        "laboratory data",
        "laboratory values",
        "lab data",
        "admission laboratory data",
        "admission laboratory values",
        "admission labs",
        "laboratory data upon admission",
        "laboratory values on admission",
        "laboratory values on presentation",
        "ekg",
        "ecg",
        "electrocardiogram",
        "electrocardiography",
        "cxr",
        "chest x-ray",
        "chest xray",
        "radiology",
        "radiology/imaging",
        "imaging",
    ],
    "brief_hospital_course": [
        "brief hospital course",
        "hospital course",
        "brief description and hospital course",
        "summary of hospital course",
        "brief summary of hospitalization",
        "brief summary of hospital course",
        "concise summary of hospital course",
        "history of hospital course",
        "course",
        "icu course",
        "micu course",
        "ccu course",
        "nicu course",
        "picu course",
        "intensive care unit course",
        "medicine intensive care unit course",
        "medical intensive care unit course",
    ],
    "discharge_medications": [
        "discharge medications",
        "medications on discharge",
        "discharge meds",
        "meds on discharge",
    ],
    "discharge_diagnosis": [
        "discharge diagnosis",
        "discharge diagnoses",
        "final diagnosis",
        "final diagnoses",
    ],
    "discharge_disposition": ["disposition","discharge disposition","disposition on discharge"],
    "discharge_condition": [
        "discharge condition",
        "condition on discharge",
        "condition at discharge",
    ],
    "discharge_instructions": ["discharge instructions"],
    "discharge_status": ["discharge status", "status on discharge"],
    "facility": ["facility"],
    "completed_by": ["completed by"],
    "followup_instructions": [
        "follow-up plans",
        "followup plans",
        "follow up plans",
        "follow-up instructions",
        "followup instructions",
        "follow up instructions",
        "follow-up",
        "follow up",
    ],
    "physical_exam_discharge": [
        "physical exam on discharge",
        "physical examination on discharge",
        "physical exam upon discharge",
        "physical examination upon discharge",
        "discharge physical exam",
        "discharge physical examination",
        "upon discharge",
        "on discharge",
        "exam on d/c",
    ],
    "physical_exam_transfer": [
        "on transfer",
        "upon transfer",
        "transfer physical exam",
        "transfer physical examination",
    ],
    "medicine_consult": [
        "medicine consult",
        "consult",
    ],
}

SPECIAL_HEADER_PATTERNS: Dict[str, re.Pattern] = {
    "allergies": re.compile(r"(?im)^\s*(?:all)\s*[:：\-—]\s*"),
}

SECOND_PASS_EXTRA_STOP_ALIAS_NAMES = [
    "other_medications",
    "pertinent_results",
    "brief_hospital_course",
    "discharge_medications",
    "discharge_diagnosis",
    "discharge_disposition",
    "discharge_condition",
    "discharge_instructions",
    "discharge_status",
    "followup_instructions",
    "physical_exam_discharge",
    "physical_exam_transfer",
    "medicine_consult",
    "attending",
    "major_procedure",
    "review_of_systems",
    "facility",
    "completed_by",
]

TARGET_SECTION_SET = set(SECTION_ALIASES.keys())
ALL_HEADER_PATTERNS: Dict[str, re.Pattern] = {}

PHYSICAL_EXAM_HINT_LINE_ALIASES = [
    "on admission",
    "upon admission",
    "at time of admission",
    "admission physical exam",
    "admission physical examination",
    "initial physical exam",
    "initial physical examination",
    "initial exam",
    "admit h+p",
    "admit pe",
    "admission pe",
    "on presentation",
    "upon presentation",
]

PHYSICAL_EXAM_POSITIVE_HINT_RE = re.compile(
    r"(?is)\b(?:on\s+admission|upon\s+admission|at\s+time\s+of\s+admission|"
    r"admission\s+physical\s+exam(?:ination)?|initial\s+physical\s+exam(?:ination)?|"
    r"initial\s+exam|admit\s*h\s*\+\s*p|admit\s+pe|admission\s+pe|"
    r"on\s+presentation|upon\s+presentation)\b"
)
PHYSICAL_EXAM_NEGATIVE_HINT_RE = re.compile(
    r"(?is)\b(?:post\s*surgical\s*physical\s*exam(?:ination)?|post-surgical\s*physical\s*exam(?:ination)?|"
    r"discharge\s+physical\s+exam(?:ination)?|physical\s+exam(?:ination)?\s+on\s+discharge|"
    r"physical\s+exam(?:ination)?\s+upon\s+discharge|on\s+discharge|upon\s+discharge|"
    r"on\s+transfer|upon\s+transfer|transfer\s+physical\s+exam(?:ination)?|"
    r"consult\b|medicine\s+consult)\b"
)


def alias_to_pattern(alias: str) -> str:
    alias = alias.strip().lower()
    alias = re.sub(r"\s+", " ", alias)
    parts = [re.escape(x) for x in alias.split(" ")]
    pat = SEP.join(parts)
    return pat.replace(r"\+", r"\s*\+\s*")


def compile_aliases(alias_list: List[str]) -> re.Pattern:
    ordered = sorted(alias_list, key=lambda x: (-len(re.sub(r"\s+", " ", x.strip())), x.lower()))
    return re.compile(
        r"(?im)^\s*(?:"
        + "|".join(alias_to_pattern(a) for a in ordered)
        + r")(?:\s*[:：\-—]\s*|\s+|$)"
    )


def build_all_header_patterns() -> Dict[str, re.Pattern]:
    patterns = {}
    for name, aliases in {**SECTION_ALIASES, **STOP_ALIASES}.items():
        patterns[name] = compile_aliases(aliases)
    return patterns


def _build_second_pass_aliases(section_name: str) -> List[str]:
    aliases: List[str] = []
    for other_name, other_aliases in SECTION_ALIASES.items():
        if other_name == section_name:
            continue
        aliases.extend(other_aliases)
    for stop_name in SECOND_PASS_EXTRA_STOP_ALIAS_NAMES:
        aliases.extend(STOP_ALIASES[stop_name])
    return aliases


def build_second_pass_stop_patterns() -> Dict[str, List[re.Pattern]]:
    patterns: Dict[str, List[re.Pattern]] = {}
    for section_name in SECTION_ALIASES:
        cur_patterns: List[re.Pattern] = []
        aliases = _build_second_pass_aliases(section_name)
        if aliases:
            cur_patterns.append(compile_aliases(aliases))
        if section_name != "allergies" and "allergies" in SPECIAL_HEADER_PATTERNS:
            cur_patterns.append(SPECIAL_HEADER_PATTERNS["allergies"])
        patterns[section_name] = cur_patterns
    return patterns


ALL_HEADER_PATTERNS = build_all_header_patterns()
SECOND_PASS_STOP_PATTERNS = build_second_pass_stop_patterns()
PHYSICAL_EXAM_HINT_LINE_RE = compile_aliases(PHYSICAL_EXAM_HINT_LINE_ALIASES)
GENERIC_PHYSICAL_EXAM_HEADER_RE = compile_aliases(["physical exam", "physical examination"])


def split_lines_with_offsets(text: str) -> List[LineSpan]:
    lines: List[LineSpan] = []
    for m in re.finditer(r'.*?(?:\n|$)', text):
        raw = m.group(0)
        if raw == "":
            continue
        lines.append(LineSpan(text=raw, start=m.start(), end=m.end()))
    return lines


def skip_blank_lines(lines: List[LineSpan], idx: int) -> Optional[int]:
    j = idx
    while j < len(lines):
        if lines[j].text.strip():
            return j
        j += 1
    return None


def build_header_anchor_from_line(
    section: str,
    line: LineSpan,
    m: re.Match,
    score: int,
    source: str,
    header_end: Optional[int] = None,
    header_text: Optional[str] = None,
) -> HeaderAnchor:
    hs = line.start + m.start()
    he = header_end if header_end is not None else line.start + m.end()
    ht = header_text if header_text is not None else line.text[m.start():m.end()]
    return HeaderAnchor(
        section=section,
        level="section",
        header_start=hs,
        header_end=he,
        header_text=ht,
        score=score,
        source=source,
        reasons=[source],
    )


def collect_header_candidates(text: str) -> List[HeaderAnchor]:
    lines = split_lines_with_offsets(text)
    anchors: List[HeaderAnchor] = []

    for i, line in enumerate(lines):
        raw = line.text.rstrip("\n")
        if not raw.strip():
            continue

        for sec_name, pat in ALL_HEADER_PATTERNS.items():
            m = pat.match(raw)
            if not m:
                continue

            score = 100 + (10 if sec_name in TARGET_SECTION_SET else 0) + (m.end() - m.start())
            anchor = build_header_anchor_from_line(
                section=sec_name,
                line=line,
                m=m,
                score=score,
                source="line_header",
            )

            if sec_name == "physical_exam" and GENERIC_PHYSICAL_EXAM_HEADER_RE.match(raw):
                j = skip_blank_lines(lines, i + 1)
                if j is not None:
                    next_raw = lines[j].text.rstrip("\n")
                    m2 = PHYSICAL_EXAM_HINT_LINE_RE.match(next_raw)
                    if m2:
                        anchor.score += 20
                        anchor.reasons.append("next_line_admission_hint")

            anchors.append(anchor)

        for sec_name, pat in SPECIAL_HEADER_PATTERNS.items():
            m = pat.match(raw)
            if not m:
                continue
            anchors.append(
                build_header_anchor_from_line(
                    section=sec_name,
                    line=line,
                    m=m,
                    score=145,
                    source="short_header",
                )
            )

    return anchors


def spans_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return not (a_end <= b_start or b_end <= a_start)


def anchor_rank(a: HeaderAnchor) -> Tuple[int, int, int]:
    length = a.header_end - a.header_start
    # Prefer the most specific overlapping header. This prevents generic
    # targets like "physical exam" from swallowing "physical exam on discharge".
    return (a.score, length, -a.header_start)


def resolve_header_conflicts(anchors: List[HeaderAnchor]) -> List[HeaderAnchor]:
    if not anchors:
        return []

    anchors = sorted(anchors, key=lambda a: (a.header_start, -a.score, -(a.header_end - a.header_start)))
    resolved: List[HeaderAnchor] = []

    for cur in anchors:
        if not resolved:
            resolved.append(cur)
            continue

        prev = resolved[-1]
        if spans_overlap(prev.header_start, prev.header_end, cur.header_start, cur.header_end):
            if anchor_rank(cur) > anchor_rank(prev):
                resolved[-1] = cur
        else:
            resolved.append(cur)

    return resolved


def find_all_header_anchors(text: str) -> List[HeaderAnchor]:
    return resolve_header_conflicts(collect_header_candidates(text))


def skip_blank_chars(text: str, pos: int) -> int:
    n = len(text)
    while pos < n and text[pos] in " \t\r\n":
        pos += 1
    return pos


def serialize_header_anchor(text: str, anchor: HeaderAnchor) -> dict:
    return {
        "section": anchor.section,
        "level": anchor.level,
        "raw_start": anchor.header_start,
        "header_start": anchor.header_start,
        "header_end": anchor.header_end,
        "body_start_raw": skip_blank_chars(text, anchor.header_end),
        "header_text": anchor.header_text,
        "score": anchor.score,
        "source": anchor.source,
        "reasons": list(anchor.reasons),
    }


def trim_section_body(section_name: str, body: str) -> str:
    return (body or "").strip()


def _physical_exam_hint_from_header(header_text: str) -> Optional[str]:
    lines = [x.strip(" \t\r\n:-—：") for x in (header_text or "").splitlines() if x.strip()]
    for line in reversed(lines):
        if PHYSICAL_EXAM_POSITIVE_HINT_RE.search(line):
            return line.strip()
    return None


def extract_sections(text: str) -> Tuple[Dict[str, str], List[dict]]:
    """
    Simple section extraction:
    1) detect all candidate headers line by line,
    2) sort globally,
    3) cut each target section from its header to the next header.

    This deliberately avoids large numbers of nested stop regexes.
    """
    result = {k: "" for k in SECTION_ALIASES.keys()}
    anchors = find_all_header_anchors(text)
    if not anchors:
        return result, []

    for idx, anchor in enumerate(anchors):
        if anchor.section not in result:
            continue
        body_start = skip_blank_chars(text, anchor.header_end)
        body_end = anchors[idx + 1].header_start if idx + 1 < len(anchors) else len(text)
        body = trim_section_body(anchor.section, text[body_start:body_end])
        if anchor.section == "physical_exam":
            hint = _physical_exam_hint_from_header(anchor.header_text)
            if hint:
                lead = "\n".join(_leading_nonempty_lines(body, limit=1))
                if not PHYSICAL_EXAM_POSITIVE_HINT_RE.search(lead):
                    body = f"{hint}\n{body}".strip()
        if not result[anchor.section]:
            result[anchor.section] = body
        elif anchor.section == "physical_exam" and len(body) > len(result[anchor.section]):
            result[anchor.section] = body

    return result, [serialize_header_anchor(text, a) for a in anchors]


# -----------------------------
# Background post-processing
# -----------------------------


def _leading_nonempty_lines(text: str, limit: int = 3) -> List[str]:
    out: List[str] = []
    for line in (text or "").splitlines():
        line = line.strip()
        if not line:
            continue
        out.append(line)
        if len(out) >= limit:
            break
    return out


def _trim_at_multiline_header(body: str, stop_patterns: List[re.Pattern]) -> str:
    body = (body or "").strip()
    if not body:
        return ""
    earliest = len(body)
    for pat in stop_patterns:
        m = pat.search(body)
        if m and m.start() > 0 and m.start() < earliest:
            earliest = m.start()
    return body[:earliest].strip()


PHYSICAL_EXAM_STOP_PATTERNS: List[re.Pattern] = list(SECOND_PASS_STOP_PATTERNS["physical_exam"])
MEDICATIONS_STOP_PATTERNS: List[re.Pattern] = list(SECOND_PASS_STOP_PATTERNS["medications_on_admission"])
HPI_STOP_PATTERNS: List[re.Pattern] = list(SECOND_PASS_STOP_PATTERNS["history_of_present_illness"])
PMH_STOP_PATTERNS: List[re.Pattern] = list(SECOND_PASS_STOP_PATTERNS["past_medical_history"])
ALLERGIES_STOP_PATTERNS: List[re.Pattern] = list(SECOND_PASS_STOP_PATTERNS["allergies"])
SOCIAL_HISTORY_STOP_PATTERNS: List[re.Pattern] = list(SECOND_PASS_STOP_PATTERNS["social_history"])
FAMILY_HISTORY_STOP_PATTERNS: List[re.Pattern] = list(SECOND_PASS_STOP_PATTERNS["family_history"])
CHIEF_COMPLAINT_STOP_PATTERNS: List[re.Pattern] = list(SECOND_PASS_STOP_PATTERNS["chief_complaint"])
MEDICATIONS_GENERIC_STOP_PATTERNS: List[re.Pattern] = list(SECOND_PASS_STOP_PATTERNS["medications_generic"])

MEDS_DISCHARGE_START_RE = re.compile(
    r"(?is)^\s*(?:on\s+discharge|discharge\s+medications?|medications\s+on\s+discharge|"
    r"discharge\s+status|status\s+on\s+discharge|condition\s+(?:on|at)\s+discharge)\b"
)

MEDS_ADMISSION_HINT_RE = re.compile(
    r"(?is)\b(?:on\s+admission|prior\s+to\s+admission|admission\s+medications?|home\s+medications?|"
    r"pre\s*admission\s+medications?|preadmission\s+medications?)\b"
)

PROBABLE_ADMISSION_EXAM_RE = re.compile(
    r"(?is)\b(?:vitals?|vs\.?|temp(?:erature)?|tmax|bp|hr|rr|spo2|o2\s*sat|"
    r"general|gen:|heent|neck|cv|cardiac|lungs?|chest|abd(?:omen)?|ext(?:remities)?|"
    r"neuro(?:logical)?|skin)\b"
)


def classify_physical_exam(physical_exam_text: str) -> str:
    body = (physical_exam_text or "").strip()
    if not body:
        return "missing"

    lead = "\n".join(_leading_nonempty_lines(body, limit=3))
    if PHYSICAL_EXAM_NEGATIVE_HINT_RE.search(lead):
        return "non_admission"
    if PHYSICAL_EXAM_POSITIVE_HINT_RE.search(lead):
        return "admission"
    if PROBABLE_ADMISSION_EXAM_RE.search(lead):
        return "probable_admission"
    return "ambiguous"


def compute_bg_quality(bg_text: Dict[str, str], role: str) -> str:
    score = 0
    if bg_text["history_of_present_illness"].strip():
        score += 2
    if bg_text["past_medical_history"].strip():
        score += 2
    if bg_text["chief_complaint"].strip():
        score += 1
    if bg_text["allergies"].strip():
        score += 1
    if bg_text["social_history"].strip():
        score += 1
    if bg_text["family_history"].strip():
        score += 1
    if role in ("admission", "probable_admission"):
        score += 1

    if score >= 6:
        return "high"
    if score >= 3:
        return "medium"
    return "low"


def clean_physical_exam(text: str) -> Tuple[str, Optional[str]]:
    body = clean_simple_section("physical_exam", text, PHYSICAL_EXAM_STOP_PATTERNS)
    if not body:
        return "", None

    role = classify_physical_exam(body)
    if role not in ("admission", "probable_admission"):
        return "", f"physical_exam_role={role}"
    return body, None


def clean_medications_on_admission(text: str) -> Tuple[str, Optional[str]]:
    raw_body = trim_section_body("medications_on_admission", text)
    if not raw_body:
        return "", None

    body = clean_simple_section("medications_on_admission", raw_body, MEDICATIONS_STOP_PATTERNS)
    if not body:
        return "", "trimmed_to_empty"

    if MEDS_DISCHARGE_START_RE.match(body):
        return "", "discharge_like_start"

    discharge_hits = len(re.findall(r"(?is)\b(?:discharge|on\s+discharge)\b", body))
    has_admission_hint = bool(MEDS_ADMISSION_HINT_RE.search(body))
    if discharge_hits >= 2 and not has_admission_hint:
        return "", "discharge_like_body"

    return body, None


def _trim_at_first_blank_line(text: str) -> str:
    body = (text or "").strip()
    if not body:
        return ""
    parts = re.split(r"\n\s*\n", body, maxsplit=1)
    return parts[0].strip()

def clean_section_by_name(section_name: str, text: str) -> str:
    body = trim_section_body(section_name, text)
    if not body:
        return ""
    if section_name == "allergies":
        body = _trim_at_first_blank_line(body)
    stop_patterns = SECOND_PASS_STOP_PATTERNS.get(section_name, [])
    body = _trim_at_multiline_header(body, stop_patterns)
    return body.strip()


def clean_history_of_present_illness(text: str) -> str:
    return clean_section_by_name("history_of_present_illness", text)


def clean_simple_section(section_name: str, text: str, stop_patterns: Optional[List[re.Pattern]] = None) -> str:
    body = trim_section_body(section_name, text)
    if not body:
        return ""
    if section_name == "allergies":
        body = _trim_at_first_blank_line(body)
    patterns = stop_patterns if stop_patterns is not None else SECOND_PASS_STOP_PATTERNS.get(section_name, [])
    body = _trim_at_multiline_header(body, patterns)
    return body.strip()


def postprocess_background(raw_sections: Dict[str, str]) -> Tuple[Dict[str, str], Dict[str, Any], Dict[str, str]]:

    physical_exam_raw = raw_sections.get("physical_exam", "")
    physical_exam, physical_exam_filter_reason = clean_physical_exam(physical_exam_raw)
    physical_exam_role = classify_physical_exam(
        clean_simple_section("physical_exam", physical_exam_raw, PHYSICAL_EXAM_STOP_PATTERNS)
    )

    meds_explicit = raw_sections.get("medications_on_admission", "").strip()
    meds_generic = raw_sections.get("medications_generic", "").strip()
    meds_source_section = ""
    meds_raw = ""
    if meds_explicit:
        meds_source_section = "medications_on_admission"
        meds_raw = meds_explicit
    elif meds_generic:
        meds_source_section = "medications_generic"
        meds_raw = meds_generic

    medications_on_admission, meds_filter_reason = clean_medications_on_admission(meds_raw)

    bg_text = {
        "chief_complaint": clean_simple_section("chief_complaint", raw_sections.get("chief_complaint", ""), CHIEF_COMPLAINT_STOP_PATTERNS),
        "history_of_present_illness": clean_history_of_present_illness(raw_sections.get("history_of_present_illness", "")),
        "past_medical_history": clean_simple_section("past_medical_history", raw_sections.get("past_medical_history", ""), PMH_STOP_PATTERNS),
        "allergies": clean_simple_section("allergies", raw_sections.get("allergies", ""), ALLERGIES_STOP_PATTERNS),
        "social_history": clean_simple_section("social_history", raw_sections.get("social_history", ""), SOCIAL_HISTORY_STOP_PATTERNS),
        "family_history": clean_simple_section("family_history", raw_sections.get("family_history", ""), FAMILY_HISTORY_STOP_PATTERNS),
        "physical_exam": physical_exam,
    }

    bg_meta = {
        "physical_exam_raw": physical_exam_raw.strip(),
        "physical_exam_role": physical_exam_role,
        "physical_exam_filter_reason": physical_exam_filter_reason,
        "has_hpi": bool(bg_text["history_of_present_illness"]),
        "has_pmh": bool(bg_text["past_medical_history"]),
        "has_allergies": bool(bg_text["allergies"]),
        "has_chief_complaint": bool(bg_text["chief_complaint"]),
        "medications_on_admission_filter_reason": meds_filter_reason,
        "medications_source_section": meds_source_section,
        "bg_quality": None,
    }
    bg_meta["bg_quality"] = compute_bg_quality(bg_text, physical_exam_role)

    aux_text = {
        "medications_on_admission": medications_on_admission
    }

    return bg_text, bg_meta, aux_text


# -----------------------------
# Note selection per visit
# -----------------------------

def choose_best_note(rows: List[dict]) -> Optional[dict]:
    if not rows:
        return None

    def score(r: dict) -> Tuple[int, int, int, float, float]:
        desc = first_present(r, DESCRIPTION_CANDS, "").lower()
        text = first_present(r, TEXT_CANDS, "")
        chart_dt = parse_dt(first_present(r, CHARTTIME_CANDS, "")) or parse_dt(first_present(r, CHARTDATE_CANDS, ""))
        store_dt = parse_dt(first_present(r, STORETIME_CANDS, ""))

        desc_bonus = 0
        if desc == "report":
            desc_bonus += 20
        if "final" in desc:
            desc_bonus += 8
        if "addendum" in desc or "attending" in desc:
            desc_bonus -= 12

        time_key = int((store_dt or chart_dt).timestamp()) if (store_dt or chart_dt) else -1
        has_time = 1 if (store_dt or chart_dt) else 0
        s = desc_bonus
        s += min(len(text), 20000) / 1000.0
        return (has_time, time_key, desc_bonus, s, len(text))

    rows = sorted(rows, key=score, reverse=True)
    return rows[0]


# -----------------------------
# Structured tables
# -----------------------------


def build_patient_demo_map(
    patients_csv: Optional[str],
    admissions_csv: Optional[str],
) -> Dict[Tuple[str, str], dict]:
    """Build admission-level demographics for raw MIMIC-IV tables.

    Prefer an already-derived age on the admission row. Otherwise follow the
    official MIMIC-IV derived-age rule: anchor_age + admission_year - anchor_year.
    Without an admission timestamp, do not substitute patient-level anchor_age.
    """
    patients: Dict[str, dict] = {}
    if patients_csv:
        for row in read_csv_rows(patients_csv):
            sid = normalize_id(first_present(row, SUBJECT_ID_CANDS))
            if not sid:
                continue
            patients[sid] = {
                "sex": first_present(row, SEX_CANDS, ""),
                "anchor_age": _parse_optional_int(first_present(row, ANCHOR_AGE_CANDS, "")),
                "anchor_year": _parse_optional_int(first_present(row, ANCHOR_YEAR_CANDS, "")),
            }

    demo: Dict[Tuple[str, str], dict] = defaultdict(dict)
    if admissions_csv:
        for row in read_csv_rows(admissions_csv):
            sid = normalize_id(first_present(row, SUBJECT_ID_CANDS))
            hadm = normalize_id(first_present(row, HADM_ID_CANDS))
            if not sid or not hadm:
                continue
            patient = patients.get(sid, {})
            age = _parse_optional_int(first_present(row, ADMISSION_AGE_CANDS, ""))
            age_source = "admissions.age" if age is not None and age >= 0 else "unavailable"
            if age is None or age < 0:
                admit_dt = parse_dt(first_present(row, ADMITTIME_CANDS, ""))
                anchor_age = patient.get("anchor_age")
                anchor_year = patient.get("anchor_year")
                if anchor_age is not None and anchor_year is not None and admit_dt is not None:
                    candidate = anchor_age + (admit_dt.year - anchor_year)
                    if candidate >= 0:
                        age = candidate
                        age_source = "anchor_age_plus_admission_year_delta"
                    else:
                        age = None
                        age_source = "invalid_anchor_calculation"
            demo[(sid, hadm)] = {
                "age": age,
                "sex": patient.get("sex", ""),
                "admittime": first_present(row, ADMITTIME_CANDS, ""),
                "dischtime": first_present(row, DISCHTIME_CANDS, ""),
                "age_source": age_source,
            }
    else:
        for sid, patient in patients.items():
            demo[(sid, "")] = {
                "age": None,
                "sex": patient.get("sex", ""),
                "admittime": "",
                "dischtime": "",
                "age_source": "unavailable_without_admission_time",
            }
    return demo


def _parse_optional_int(value: Any) -> Optional[int]:
    value_s = str(value or "").strip()
    if not value_s:
        return None
    try:
        value_f = float(value_s)
    except (TypeError, ValueError):
        return None
    if not value_f.is_integer():
        return None
    return int(value_f)



def build_admissions_by_patient(
    admissions_csv: Optional[str],
    note_visit_keys: List[Tuple[str, str, str]],
) -> Dict[str, List[dict]]:
    """Return deduplicated patient admissions ordered by admission time.

    All structured admissions are retained (including admissions without a
    discharge note, because their codes may belong to later-visit history).
    Note-linked visits missing from admissions.csv are added as note-only
    records and sorted by note chart date as a fallback.
    """
    tmp: Dict[str, Dict[str, dict]] = defaultdict(dict)
    if admissions_csv:
        for row in read_csv_rows(admissions_csv):
            sid = normalize_id(first_present(row, SUBJECT_ID_CANDS))
            hadm = normalize_id(first_present(row, HADM_ID_CANDS))
            if not sid or not hadm:
                continue
            admit_raw = first_present(row, ADMITTIME_CANDS, "")
            discharge_raw = first_present(row, DISCHTIME_CANDS, "")
            admit_dt = parse_dt(admit_raw)
            discharge_dt = parse_dt(discharge_raw)
            current = tmp[sid].get(hadm)
            item = {
                "SUBJECT_ID": sid,
                "HADM_ID": hadm,
                "ADMITTIME": admit_raw,
                "DISCHTIME": discharge_raw,
                "sort_dt": admit_dt or discharge_dt,
                "admission_record_missing": False,
            }
            # Keep the first well-formed record if duplicate rows are present.
            if current is None or (current.get("sort_dt") is None and item["sort_dt"] is not None):
                tmp[sid][hadm] = item

    for sid_raw, hadm_raw, chartdate in note_visit_keys:
        sid = normalize_id(sid_raw)
        hadm = normalize_id(hadm_raw)
        if not sid or not hadm or hadm in tmp.get(sid, {}):
            continue
        tmp[sid][hadm] = {
            "SUBJECT_ID": sid,
            "HADM_ID": hadm,
            "ADMITTIME": "",
            "DISCHTIME": "",
            "sort_dt": parse_dt(chartdate),
            "admission_record_missing": True,
        }

    out: Dict[str, List[dict]] = {}
    for sid, visit_map in tmp.items():
        visits = list(visit_map.values())
        visits.sort(key=lambda x: (
            x["sort_dt"] is None,
            x["sort_dt"] or datetime.max,
            x["HADM_ID"],
        ))
        out[sid] = visits
    return out


def group_codes_by_hadm(code_csv: Optional[str], code_type: str) -> Dict[str, List[str]]:
    """
    code_type in {"diag", "proc"}
    """
    if not code_csv:
        return {}

    code_map = defaultdict(list)
    code_cands = DIAG_CODE_CANDS if code_type == "diag" else PROC_CODE_CANDS

    for row in read_csv_rows(code_csv):
        hadm = normalize_id(first_present(row, HADM_ID_CANDS))
        code = normalize_id(first_present(row, code_cands))
        if not hadm or not code:
            continue
        code_map[hadm].append(code)

    # dedup but keep order
    out = {}
    for hadm, codes in code_map.items():
        seen = set()
        clean = []
        for c in codes:
            if c not in seen:
                seen.add(c)
                clean.append(c)
        out[hadm] = clean
    return out


# -----------------------------
# Code meta
# -----------------------------

def infer_root_and_level(code: str) -> Tuple[str, int]:
    c = code.strip()
    c_alnum = re.sub(r"[^A-Za-z0-9.]", "", c)
    if "." in c_alnum:
        root = c_alnum.split(".")[0]
    else:
        # coarse heuristic
        root = c_alnum[:3] if len(c_alnum) >= 3 else c_alnum
    return root, len(c_alnum)


def build_code_meta_from_samples(samples_iter: Iterable[dict], code_field: str) -> Dict[str, dict]:
    meta = {}
    for s in samples_iter:
        codes = s.get("current", {}).get(code_field, [])
        for visit_codes in s.get("history", {}).get(code_field.replace("codes", "visits"), []):
            for c in visit_codes:
                if c not in meta:
                    root, level = infer_root_and_level(c)
                    meta[c] = {"desc": "", "root": root, "level": level}
        for c in codes:
            if c not in meta:
                root, level = infer_root_and_level(c)
                meta[c] = {"desc": "", "root": root, "level": level}
    return meta


# -----------------------------
# Main builder
# -----------------------------

def build_note_map(notes_csv: str) -> Tuple[Dict[Tuple[str, str], dict], List[Tuple[str, str, str]]]:
    grouped = defaultdict(list)
    visit_keys = []

    for row in read_csv_rows(notes_csv):
        category = first_present(row, CATEGORY_CANDS, "").lower()
        if category != "discharge summary":
            continue

        sid = normalize_id(first_present(row, SUBJECT_ID_CANDS))
        hadm = normalize_id(first_present(row, HADM_ID_CANDS))
        chartdate = first_present(row, CHARTDATE_CANDS, "")
        if not sid or not hadm:
            continue

        grouped[(sid, hadm)].append(row)
        visit_keys.append((sid, hadm, chartdate))
    print(f"Found {len(grouped)} unique visits with discharge summaries.")
    note_map = {}
    for key, rows in grouped.items():
        note_map[key] = choose_best_note(rows)

    return note_map, visit_keys


def build_visit_samples(
    notes_csv: str,
    out_jsonl: str,
    out_stats: Optional[str] = None,
    patients_csv: Optional[str] = None,
    admissions_csv: Optional[str] = None,
    diagnoses_csv: Optional[str] = None,
    procedures_csv: Optional[str] = None,
    keep_low_quality: bool = True,
):
    note_map, note_visit_keys = build_note_map(notes_csv)
    demo_map = build_patient_demo_map(patients_csv, admissions_csv)
    admissions_by_patient = build_admissions_by_patient(admissions_csv, note_visit_keys)
    diag_by_hadm = group_codes_by_hadm(diagnoses_csv, "diag")
    proc_by_hadm = group_codes_by_hadm(procedures_csv, "proc") 

    stats = {
        "n_notes": len(note_map),
        "has_hpi": 0,
        "has_pmh": 0,
        "has_allergies": 0,
        "has_social": 0,
        "has_family": 0,
        "has_cc": 0,
        "physical_exam_role": Counter(),
        "bg_quality": Counter(),
        "n_written": 0,
    }

    with open(out_jsonl, "w", encoding="utf-8") as fout:
        for patient_id, visits in admissions_by_patient.items():
            hist_diag_visits: List[List[str]] = []
            hist_proc_visits: List[List[str]] = []

            for visit_index, visit in enumerate(visits):
                hadm_id = normalize_id(visit["HADM_ID"])
                key = (patient_id, hadm_id)

                note_row = note_map.get(key)
                if not note_row:
                    # still advance history if structured visit exists, but no note
                    curr_diag = diag_by_hadm.get(hadm_id, [])
                    curr_proc = proc_by_hadm.get(hadm_id, [])
                    hist_diag_visits.append(curr_diag)
                    hist_proc_visits.append(curr_proc)
                    continue

                note_text = first_present(note_row, TEXT_CANDS, "")
                raw_sections, headers = extract_sections(note_text)
                bg_text, bg_meta, aux_text = postprocess_background(raw_sections)

                stats["has_hpi"] += int(bg_meta["has_hpi"])
                stats["has_pmh"] += int(bg_meta["has_pmh"])
                stats["has_allergies"] += int(bg_meta["has_allergies"])
                stats["has_cc"] += int(bg_meta["has_chief_complaint"])
                stats["has_social"] += int(bool(bg_text["social_history"]))
                stats["has_family"] += int(bool(bg_text["family_history"]))
                stats["physical_exam_role"][bg_meta["physical_exam_role"]] += 1
                stats["bg_quality"][bg_meta["bg_quality"]] += 1

                if (not keep_low_quality) and bg_meta["bg_quality"] == "low":
                    curr_diag = diag_by_hadm.get(hadm_id, [])
                    curr_proc = proc_by_hadm.get(hadm_id, [])
                    hist_diag_visits.append(curr_diag)
                    hist_proc_visits.append(curr_proc)
                    continue

                curr_diag = diag_by_hadm.get(hadm_id, [])
                curr_proc = proc_by_hadm.get(hadm_id, [])

                demo = demo_map.get((patient_id, hadm_id), demo_map.get((patient_id, ""), {}))
                chartdate = first_present(note_row, CHARTDATE_CANDS, "")

                sample = {
                    "patient_id": patient_id,
                    "hadm_id": hadm_id,
                    "visit_index": visit_index,
                    "chartdate": chartdate,
                    "demo": {
                        "age": demo.get("age"),
                        "sex": demo.get("sex", ""),
                    },
                    "history": {
                        "diag_visits": [list(x) for x in hist_diag_visits],
                        "proc_visits": [list(x) for x in hist_proc_visits],
                    },
                    "current": {
                        "diag_codes": list(curr_diag),
                        "proc_codes": list(curr_proc),
                    },
                    "bg_text": bg_text,
                    "bg_meta": bg_meta,
                    "aux_text": aux_text,
                }

                fout.write(json.dumps(sample, ensure_ascii=False) + "\n")
                stats["n_written"] += 1

                hist_diag_visits.append(curr_diag) 
                hist_proc_visits.append(curr_proc)

    if out_stats:
        with open(out_stats, "w", encoding="utf-8") as f:
            json.dump({
                **{k: v for k, v in stats.items() if not isinstance(v, Counter)},
                "physical_exam_role": dict(stats["physical_exam_role"]),
                "bg_quality": dict(stats["bg_quality"]),
            }, f, ensure_ascii=False, indent=2)

    return stats


# -----------------------------
# CLI
# -----------------------------

def main():
    raise SystemExit(
        "This is a shared helper module, not the MIMIC-IV pipeline entrypoint. "
        "Run extract_notes.py instead."
    )


if __name__ == "__main__":
    main()
