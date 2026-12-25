#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Extract admission-time clinical background from MIMIC-IV discharge notes.

Prefer a discharge summary (DS) as the primary note and use other notes only
to fill missing cleaned fields. Apply admission-context and medication
section rules before aligning the extracted evidence by admission.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import note_utils as base


SUBJECT_ID_CANDS = ["subject_id", "SUBJECT_ID", "PatientID", "patient_id"]
HADM_ID_CANDS = ["hadm_id", "HADM_ID", "EncounterID", "encounter_id", "visit_id"]
NOTE_TYPE_CANDS = ["note_type", "NOTE_TYPE"]
NOTE_SEQ_CANDS = ["note_seq", "NOTE_SEQ"]
CHARTTIME_CANDS = ["charttime", "CHARTTIME", "chart_time", "CHART_TIME"]
STORETIME_CANDS = ["storetime", "STORETIME", "store_time", "STORE_TIME"]
TEXT_CANDS = ["text", "TEXT", "note_text", "NOTE_TEXT"]
ADMITTIME_CANDS = ["admittime", "ADMITTIME", "admission_time", "ADMISSIONTIME"]
DISCHTIME_CANDS = ["dischtime", "DISCHTIME", "discharge_time", "DISCHARGE_TIME"]
SEX_CANDS = ["gender", "GENDER", "sex", "SEX"]
ANCHOR_AGE_CANDS = ["anchor_age", "ANCHOR_AGE"]
ANCHOR_YEAR_CANDS = ["anchor_year", "ANCHOR_YEAR"]
ADMISSION_AGE_CANDS = ["age", "AGE", "age_at_admission", "admission_age"]
SEQ_CANDS = ["seq_num", "SEQ_NUM", "seq", "SEQ"]
DIAG_CODE_CANDS = ["icd_code", "ICD_CODE", "ICD9_CODE", "ICD10_CODE", "diag_code", "code", "CODE"]
PROC_CODE_CANDS = ["icd_code", "ICD_CODE", "ICD9_CODE", "ICD10_CODE", "proc_code", "code", "CODE"]
ICD_VERSION_CANDS = ["icd_version", "ICD_VERSION", "version", "VERSION"]



def read_csv_rows(csv_path: Optional[str]):
    """Use the shared robust CSV reader (BOM, large fields, dialect handling)."""
    if not csv_path:
        return
    yield from base.read_csv_rows(str(csv_path))



def first_present(d: dict, candidates: List[str], default: str = "") -> str:
    for c in candidates:
        if c not in d or d[c] is None:
            continue
        value = str(d[c]).strip()
        if value:
            return value
    return default


def with_icd_version_prefix(version: Any, code: Any) -> str:
    code_s = str(code or "").strip()
    if not code_s:
        return ""
    version_s = str(version or "").strip()
    if version_s.endswith(".0"):
        version_s = version_s[:-2]
    return f"{version_s}:{code_s}" if version_s else code_s


def _safe_trim_at_multiline_header(body: str, stop_patterns: List[re.Pattern]) -> str:
    body = (body or "").strip()
    if not body:
        return ""

    earliest = len(body)
    offset = 0
    lines = body.splitlines(keepends=True)
    for idx, line in enumerate(lines):
        if offset >= earliest:
            break

        # Searching broad stop regexes across very long MIMIC-IV sections can
        # backtrack heavily. A three-line window is enough for header matching.
        window = "".join(lines[idx:idx + 3])
        if len(window) > 1000:
            window = window[:1000]

        for pat in stop_patterns:
            m = pat.search(window)
            if not m:
                continue
            start = offset + m.start()
            if start > 0 and start < earliest:
                earliest = start

        offset += len(line)

    return body[:earliest].strip()


base._trim_at_multiline_header = _safe_trim_at_multiline_header


PHYSICAL_EXAM_PROBABLE_CONTEXT_RE = re.compile(
    r"(?is)\b(?:prior\s+to\s+surgery|pre-?operative|preop|on\s+presentation|"
    r"upon\s+presentation|on\s+arrival|upon\s+arrival|in\s+the\s+emergency\s+department|"
    r"at\s+presentation)\b"
)

# Strong medication-level discharge cues. These are intentionally broader
# than v10/v11a because MIMIC discharge summaries often lose line breaks during
# section extraction, e.g. "INR Discharge Medications:" or "Warfarin held on
# discharge" inside a body that otherwise contains admission-medication words.
STRONG_DISCHARGE_MED_RE = re.compile(
    r"(?is)\b(?:"
    r"discharge\s+worksheet|"
    r"(?:recent\s+)?discharge\s+medications?|"
    r"discharge\s+medication\s+list|"
    r"discharge\s+prescriptions?|"
    r"medications?\s+(?:on|at|upon)\s+discharge|"
    r"meds\s+(?:on|at|upon)\s+discharge|"
    r"d\s*/\s*c\s+(?:medications?|meds)|"
    r"dc\s+(?:medications?|meds)|"
    r"at\s+(?:the\s+)?time\s+of\s+discharge|"
    r"at\s+discharge|upon\s+discharge|on\s+discharge|"
    r"this\s+discharge|after\s+discharge|"
    r"continue(?:d)?\s+.*?after\s+discharge|"
    r"discharged\s+(?:on|with)|when\s+discharged|"
    r"(?:held|hold|stopped|stop|discontinued|discontinue|resumed|resume|"
    r"restarted|restart|continued|continue)\s+.*?on\s+discharge|"
    r"no\s+medications?\s+(?:were\s+)?(?:issued|given|prescribed).*?discharge"
    r")\b"
)

STRONG_ADMISSION_MED_RE = re.compile(
    r"(?is)\b(?:"
    r"medications?\s+on\s+(?:admission|readmission|presentation)|"
    r"meds\s+on\s+admission|admission\s+medications?|admission\s+meds|"
    r"home\s+medications?|home\s+meds|"
    r"medications?\s+prior\s+to\s+admission|prior\s+to\s+admission\s+medications?|"
    r"pre\s*admission\s+medications?|preadmission\s+medications?|pta\s+(?:medications?|meds)|"
    r"at\s+home|on\s+readmission|on\s+presentation|"
    # v11d: common admission-medication variants seen in generic sections.
    r"(?:at|upon|on)\s+(?:the\s+)?time\s+of\s+admission|"
    r"(?:at|upon|on)\s+admission|"
    r"medications?\s+at\s+(?:the\s+)?time\s+of\s+admission|"
    r"outpatient\s+medications?|outpatient\s*:|"
    r"pre-?op(?:erative)?\s+medications?|preoperatively\s+(?:he|she|the\s+patient|patient)?\s*was\s+on|"
    r"the\s+patient\s+was\s+on|patient\s+was\s+on|patient\s+was\s+taking|"
    r"per\s+(?:admission|h\s*&\s*p|hpi|clinic|omr|outpatient|outside)\s+(?:note|record|records)?|"
    r"outpt\s+meds?\s*:|outpt\s+medications?\s*:|"
    r"meds?\s+as\s+outpatient|as\s+an\s+outpatient|"
    r"sent\s+from\s+nursing\s+home|from\s+nursing\s+home"
    r")\b"
)


# Section-level discharge headings. The first alternative catches normal
# headings after newlines or multiple spaces. The second catches colon-headed
# sections even when line breaks were lost, which is common after section body
# extraction, e.g. "... INR Discharge Medications: ...".
STRONG_DISCHARGE_SECTION_RE = re.compile(
    r"(?ims)(?:"
    r"(?:^|[\r\n]+|\s{2,})(?:recent\s+)?(?:"
    r"discharge\s+medications?|discharge\s+medication\s+list|"
    r"medications?\s+(?:on|at|upon)\s+discharge|"
    r"meds\s+(?:on|at|upon)\s+discharge|d\s*/\s*c\s+meds?|dc\s+meds?|"
    r"discharge\s+diagnos(?:is|es)|discharge\s+disposition|"
    r"discharge\s+condition|discharge\s+instructions|"
    r"follow-?up(?:\s+instructions)?|condition\s+(?:on|at)\s+discharge|"
    r"status\s+(?:on|at)\s+discharge|completed\s+by)\b"
    r"|"
    r"\b(?:recent\s+)?(?:"
    r"discharge\s+medications?|discharge\s+medication\s+list|"
    r"medications?\s+(?:on|at|upon)\s+discharge|"
    r"meds\s+(?:on|at|upon)\s+discharge|d\s*/\s*c\s+meds?|dc\s+meds?|"
    r"discharge\s+diagnos(?:is|es)|discharge\s+disposition|"
    r"discharge\s+condition|discharge\s+instructions|"
    r"follow-?up(?:\s+instructions)?|condition\s+(?:on|at)\s+discharge|"
    r"status\s+(?:on|at)\s+discharge|completed\s+by)\s*:"
    r")"
)

DISCHARGE_REFERENCE_ONLY_RE = re.compile(
    r"(?is)^\s*(?:same\s+as|see|refer\s+to|per)\s+(?:d\s*/\s*c|discharge)\s+"
    r"(?:medications?|meds)\b"
)

# A stricter start cue used before any admission-hint rescue. This avoids
# keeping a discharge medication section just because it later says "resume her
# admission medications".
DISCHARGE_MED_START_RE = re.compile(
    r"(?is)^\s*(?:recent\s+)?(?:"
    r"discharge\s+medications?|discharge\s+medication\s+list|"
    r"medications?\s+(?:on|at|upon)\s+discharge|"
    r"meds\s+(?:on|at|upon)\s+discharge|d\s*/\s*c\s+meds?|dc\s+meds?|"
    r"discharge\s+prescriptions?)\s*:"
)

# Generic discharge-aftercare headings are not medication lists themselves, but
# once they appear after an admission medication list, everything after them is
# no longer admission-medication content.
DISCHARGE_AFTERCARE_HEADING_RE = re.compile(
    r"(?is)\b(?:"
    r"discharge\s+diagnos(?:is|es)|discharge\s+disposition|"
    r"discharge\s+condition|discharge\s+instructions|"
    r"follow-?up(?:\s+instructions)?|condition\s+(?:on|at)\s+discharge|"
    r"status\s+(?:on|at)\s+discharge|completed\s+by)\s*:"
)


# Local item-level source tags should not make the whole list look like a
# discharge section.  Example: "ASPIRIN - (discharge med) - 81 mg daily".
ITEM_LEVEL_DISCHARGE_TAG_RE = re.compile(
    r"(?is)\s*[-–—]?\s*\((?:post\s+)?(?:d\s*/\s*c|dc|discharge)\s+med(?:ication)?s?\)\s*[-–—]?\s*"
)

# Prior-discharge-source labels inside an admission-medication section often
# mean "the list came from a prior discharge and was confirmed at admission".
# Keep the medication list, but remove the source label.
PRIOR_DISCHARGE_SOURCE_PREFIX_RE = re.compile(
    r"(?is)^\s*\(?\s*(?:"
    # Explicit prior/last/recent discharge summary or med-list source.
    r"(?:as\s+per\s+|per\s+|according\s+to\s+)?(?:last|prior|previous|recent)\s+"
    r"(?:d\s*/\s*c|dc|discharge)\s+(?:summary|summ|med(?:ication)?s?|medication\s+list)"
    r"|"
    # Abbreviated source references: per d/c summary, per dc summ from 1 week ago.
    r"(?:as\s+per\s+|per\s+)(?:d\s*/\s*c|dc|discharge)\s+(?:summary|summ)"
    r"(?:\s+from\s+[^:;\n\-]{1,80})?"
    r"|"
    # Prior discharge meds with a bracketed date and/or confirmation at admission.
    r"(?:d\s*/\s*c|dc|discharge)\s+med(?:ication)?s?\s*\[[^\]]+\]"
    r"(?:\s*,\s*confirmed(?:\s+with\s+patient)?)?"
    r"|"
    # From discharge on [date] / from prior discharge summary.
    r"from\s+(?:a\s+)?(?:last|prior|previous|recent)?\s*(?:d\s*/\s*c|dc|discharge)"
    r"(?:\s+(?:on\s+\[[^\]]+\]|summary|summ|med(?:ication)?s?))?"
    r")"
    r"[^:;\n\-]{0,120}\)?\s*[:\-]\s*"
)

NEGATED_DISCHARGE_MED_RE = re.compile(
    r"(?is)\b(?:not\s+(?:a\s+)?(?:d\s*/\s*c|dc|discharge)\s+med(?:ication)?s?|"
    r"were\s+not\s+(?:d\s*/\s*c|dc|discharge)\s+med(?:ication)?s?|"
    r"left\s+off\s+(?:the\s+)?(?:d\s*/\s*c|dc|discharge)\s+med(?:ication)?\s+list)\b"
)

NEGATIVE_MED_STATEMENT_RE = re.compile(
    r"(?is)^\s*(?:"
    r"no\s+(?:outpatient\s+|home\s+|current\s+|preadmission\s+|admission\s+|medications?\s+prior\s+to\s+admission\s+)?medications?(?:\s+prior\s+to\s+admission)?|"
    r"(?:preoperatively\s+)?(?:the\s+patient|patient|he|she)?\s*(?:was\s+)?(?:taking\s+|on\s+)?no\s+medications?(?:\s+(?:prior\s+to\s+admission|on\s+admission|at\s+home))?|"
    r"(?:the\s+patient|patient|he|she)\s+(?:was\s+taking|takes|is\s+taking|is\s+on|was\s+on)\s+no\s+(?:outpatient\s+|home\s+|current\s+)?medications?(?:\s+(?:prior\s+to\s+admission|on\s+admission|at\s+home))?|"
    r"(?:the\s+patient|patient|he|she)\s+has\s+no\s+(?:outpatient\s+|home\s+|current\s+)?medications?|"
    r"(?:the\s+patient|patient|he|she)\s+(?:does\s+not|doesn['’]?t)\s+(?:take|require)\s+(?:any\s+)?medications?(?:\s+at\s+home)?|"
    r"(?:was|is)\s+not\s+on\s+(?:any\s+)?(?:outpatient\s+|home\s+|current\s+)?medications?(?:\s+on\s+admission)?|"
    r"not\s+(?:taking|on)\s+(?:any\s+)?(?:outpatient\s+|home\s+|current\s+)?medications?|"
    r"denies\s+(?:taking\s+)?(?:any\s+)?(?:current\s+)?(?:outpatient\s+|home\s+)?medications?|"
    r"(?:at\s+home|upon\s+admission|on\s+admission|at\s+(?:the\s+)?time\s+of\s+admission)\s*[:=]\s*(?:none(?:\s+(?:taken|standing))?|unknown|not\s+known)|"
    r"none\s+at\s+home|none\s+(?:known|taken|standing)?|none|nil|n/?a|not\s+applicable|unknown|unable\s+to\s+obtain"
    r")\s*[\.;:]?\s*$"
)

# Prefix version used when a valid no-medication/unknown statement is followed
# by an unrelated section fragment, e.g. "No home medications. LABORATORY: ...".
NEGATIVE_MED_PREFIX_RE = re.compile(
    r"(?is)^\s*(?:"
    r"no\s+(?:outpatient\s+|home\s+|current\s+|preadmission\s+|admission\s+)?medications?(?:\s+prior\s+to\s+admission)?|"
    r"(?:preoperatively\s+)?(?:the\s+patient|patient|he|she)?\s*(?:was\s+)?(?:taking\s+|on\s+)?no\s+medications?(?:\s+(?:prior\s+to\s+admission|on\s+admission|at\s+home))?|"
    r"(?:the\s+patient|patient|he|she)\s+(?:was\s+taking|takes|is\s+taking|is\s+on|was\s+on)\s+no\s+(?:outpatient\s+|home\s+|current\s+)?medications?(?:\s+(?:prior\s+to\s+admission|on\s+admission|at\s+home))?|"
    r"(?:the\s+patient|patient|he|she)\s+has\s+no\s+(?:outpatient\s+|home\s+|current\s+)?medications?|"
    r"(?:the\s+patient|patient|he|she)\s+(?:does\s+not|doesn['’]?t)\s+(?:take|require)\s+(?:any\s+)?medications?(?:\s+at\s+home)?|"
    r"denies\s+(?:taking\s+)?(?:any\s+)?(?:current\s+)?(?:outpatient\s+|home\s+)?medications?|"
    r"(?:at\s+home|upon\s+admission|on\s+admission|at\s+(?:the\s+)?time\s+of\s+admission)\s*[:=]\s*(?:none(?:\s+(?:taken|standing))?|unknown|not\s+known)|"
    r"none\s+at\s+home"
    r")\s*[\.;:]?"
)

# Additional no-medication / unknown-medication statements found during v11h
# review.  This prefix regex intentionally allows trailing explanations such as
# "due to concern of interaction with ETOH" while returning only the leading
# medication-status statement.
EXTRA_NEGATIVE_MED_PREFIX_RE = re.compile(
    r"(?is)^\s*(?:"
    r"\(?\s*(?:as\s+an\s+outpatient|at\s+home|upon\s+admission|on\s+admission|"
    r"at\s+(?:the\s+)?time\s+of\s+admission|prior\s+to\s+admission)\s*\)?\s*[:=]\s*"
    r"(?:none(?:\s+(?:taken|standing))?|unknown|not\s+known|no\s+medications?|n/?a)"
    r"|unknown\s+(?:on|upon|at)\s+(?:admission|home)"
    r"|(?:the\s+patient|patient|he|she)\s+states\s+(?:that\s+)?(?:he|she|the\s+patient)?\s*"
    r"(?:does\s+not|doesn['’]?t)\s+(?:take|use|require)\s+(?:any\s+)?medications?(?:\s+at\s+home)?"
    r"(?:\s+due\s+to\s+[^.;:]*)?"
    r"|(?:the\s+patient|patient|he|she)\s+was\s+not\s+taking\s+(?:any\s+)?medications?"
    r"(?:\s+(?:at\s+(?:the\s+)?time\s+of\s+admission|prior\s+to\s+admission|at\s+home))?"
    r"|(?:preoperatively\s+)?(?:the\s+patient|patient|he|she)\s+was\s+on\s+no\s+medications?"
    r"|no\s+medications?\s+(?:on|upon|at)\s+(?:admission|home)"
    r"|none\s*,\s*refuses\s+to\s+take"
    r")\s*[.;:]?"
)

ALLERGY_ONLY_MED_LEAK_RE = re.compile(
    r"(?is)^\s*(?:nkda|nka|no\s+known\s+(?:drug\s+)?allerg(?:y|ies)|"
    r"no\s+known\s+allergies(?:\s*/\s*adverse\s+drug\s+reactions)?)\s*[.;:]?\s*$"
)

HIGH_RISK_NON_ADMISSION_MED_RE = re.compile(
    r"(?is)\b(?:"
    r"while\s+in\s+house|during\s+(?:the\s+)?(?:hospitalization|admission|hospital\s+course)|"
    r"hospital\s+course|while\s+on\s+the\s+floor|on\s+the\s+floor|"
    r"in\s+the\s+(?:ed|er|or|operating\s+room)|intra-?op(?:erative)?|post-?op(?:erative)?|"
    r"tee\b|transesophageal\s+echocardiogram|sedation|versed|fentanyl|glycopyrrolate|"
    r"car\s+seat|newborn\s+screen|state\s+newborn\s+screen|hearing\s+screen|immunizations?|"
    r"prior\s+to\s+discharge|on\s+the\s+day\s+of\s+discharge|expired|death\s+pronounced|"
    r"resume\s+taking\s+medication\s+you\s+were\s+on\s+prior\s+to\s+your\s+surgery|"
    r"please\s+(?:resume|stop|take)\b|continue\s+all\s+other\s+medications?|"
    r"new\s+medications?\s+for|post\s+procedure|after\s+surgery|before\s+surgery|"
    r"were\s+resumed|were\s+continued|discharged\s+to\s+(?:rehab|home|skilled|snf)|"
    r"have\s+been\s+added\s*:|has\s+been\s+added\s*:|"
    r"diet\s+was\s+restarted|made\s+npo|iv\s+medication"
    r")\b"
)

DOSE_OR_FREQ_RE = re.compile(
    r"(?is)\b(?:\d+(?:\.\d+)?\s*(?:mg|mcg|g|gram|grams|units?|iu|ml|mEq|meq|%|"
    r"tab(?:let)?s?|caps?(?:ule)?s?|puffs?|sprays?|patch(?:es)?|drops?|neb|inh|po|iv|sc|sq|pr|td)|"
    r"q\s*\d+\s*h|q\s*(?:d|day|hs|am|pm)|b\.?i\.?d\.?|t\.?i\.?d\.?|q\.?i\.?d\.?|"
    r"daily|nightly|weekly|monthly|bid|tid|qid|prn|gtt|once\s+a\s+day|twice\s+a\s+day|every\s+\w+\s+(?:days?|weeks?|months?))\b"
)

LIST_ITEM_RE = re.compile(r"(?m)^\s*(?:\d+\s*[\.)]|[-*•])\s*\S+")


# Common medication names/abbreviations seen frequently in MIMIC free text.
# This is not used as a clinical dictionary; it is a conservative lexical cue
# to avoid deleting short medication lists that lack dose/frequency.
COMMON_MED_NAME_RE = re.compile(
    r"(?is)\b(?:"
    r"acetaminophen|tylenol|aspirin|asa|advil|ibuprofen|motrin|naproxen|aleve|celebrex|meloxicam|mobic|indomethacin|"
    r"oxycodone|percocet|vicodin|dilaudid|hydromorphone|morphine|methadone|tramadol|ultram|fentanyl|codeine|"
    r"ativan|lorazepam|xanax|alprazolam|valium|diazepam|klonopin|clonazepam|ambien|zolpidem|trazodone|"
    r"zoloft|sertraline|prozac|fluoxetine|paxil|paroxetine|celexa|citalopram|lexapro|escitalopram|effexor|venlafaxine|"
    r"wellbutrin|bupropion|cymbalta|duloxetine|elavil|amitriptyline|nortriptyline|depakote|valproate|lithium|zyprexa|olanzapine|seroquel|quetiapine|risperdal|risperidone|haldol|haloperidol|clozaril|"
    r"lisinopril|zestril|prinivil|enalapril|vasotec|captopril|accupril|quinapril|mavik|trandolapril|losartan|cozaar|valsartan|diovan|benicar|olmesartan|"
    r"atenolol|metoprolol|lopressor|toprol|carvedilol|coreg|propranolol|nadolol|labetalol|bisoprolol|"
    r"norvasc|amlodipine|nifedipine|procardia|diltiazem|cardizem|tiazac|verapamil|felodipine|"
    r"hydrochlorothiazide|hctz|lasix|furosemide|bumex|bumetanide|torsemide|aldactone|spironolactone|maxzide|dyazide|diuril|metolazone|"
    r"digoxin|lanoxin|amiodarone|cordarone|isordil|isosorbide|imdur|nitroglycerin|ntg|plavix|clopidogrel|coumadin|warfarin|heparin|lovenox|enoxaparin|eliquis|apixaban|xarelto|rivaroxaban|"
    r"lipitor|atorvastatin|zocor|simvastatin|pravastatin|pravachol|crestor|rosuvastatin|lovastatin|zetia|ezetimibe|niacin|gemfibrozil|fenofibrate|"
    r"metformin|glucophage|glyburide|glipizide|glucotrol|avandia|rosiglitazone|actos|pioglitazone|insulin|lantus|humalog|novolog|nph|glargine|lispro|regular\s+insulin|"
    r"synthroid|levothyroxine|levoxyl|tapazole|methimazole|cytomel|"
    r"prilosec|omeprazole|prevacid|lansoprazole|protonix|pantoprazole|nexium|esomeprazole|aciphex|ranitidine|zantac|pepcid|famotidine|reglan|metoclopramide|zofran|ondansetron|compazine|prochlorperazine|"
    r"colace|docusate|senna|dulcolax|bisacodyl|miralax|lactulose|maalox|tums|milk\s+of\s+magnesia|magnesium|"
    r"albuterol|proair|ventolin|atrovent|ipratropium|combivent|duoneb|spiriva|tiotropium|advair|flovent|fluticasone|salmeterol|symbicort|singulair|montelukast|prednisone|solumedrol|methylprednisolone|dexamethasone|decadron|"
    r"neurontin|gabapentin|lyrica|pregabalin|sinemet|carbidopa|levodopa|mirapex|pramipexole|aricept|donepezil|rivastigmine|rasagiline|baclofen|flexeril|cyclobenzaprine|"
    r"dilantin|phenytoin|keppra|levetiracetam|tegretol|carbamazepine|lamictal|lamotrigine|topamax|topiramate|phenobarbital|"
    r"bactrim|sulfameth|trimethoprim|cipro|ciprofloxacin|levaquin|levofloxacin|augmentin|amoxicillin|azithromycin|zithromax|cefazolin|ceftriaxone|ceftin|cephalexin|keflex|vancomycin|zosyn|piperacillin|tazobactam|flagyl|metronidazole|doxycycline|clindamycin|daptomycin|fluconazole|diflucan|voriconazole|acyclovir|valacyclovir|"
    r"truvada|raltegravir|emtricitabine|tenofovir|retrovir|zidovudine|epivir|lamivudine|norvir|ritonavir|lexiva|fosamprenavir|viread|"
    r"folic\s+acid|thiamine|multivitamin|mvi|cyanocobalamin|vitamin\s*b12|vitamin\s*b-12|vitamin\s*d|ergocalciferol|cholecalciferol|calcium|kcl|potassium|ferrous\s+sulfate|iron|ascorbic\s+acid|vitamin\s*c|"
    r"timolol|latanoprost|xalatan|dorzolamide|levobunolol|prednisolone\s+acetate|"
    r"fosamax|alendronate|actonel|risedronate|evista|raloxifene|estradiol|premarin|flomax|tamsulosin|finasteride|oxybutynin|detrol|methenamine|"
    r"nitrofurantoin|colchicine|allopurinol|hydroxyurea|desmopressin|ddavp|nicotine|lidocaine|sucralfate|carafate|rifaximin|xifaxan|mesalamine|asacol|apriso|pancrease|creon|"
    r"senokot|sennakot|sennokot|zometa|zoledronic\s+acid|tenormin|fioricet|fiorocet|acuv(?:a|u)r|acular|sarna|cortisone\s+cream|hydrocortisone\s+cream|theophylline|ocp|cogard|corgard|nadolol|megace|megestrol|synthriod|synthroid|caco3|oscal|fosomax|fosamax|mevacor|phoslo|calcium\s+acetate|ephedrine|hydrocodone|adderall|amphetamine|calcipotriene|chlorthalidone|flexiril|atorvostatin|doxazosin|cardura|methylphenidate|ritalin|methylate|darvocet|propoxyphene|pseudoephedrine|sudafed|tyleno(?:l)?\s*3s?|tylenol\s*#?\s*3|antihyperlipidemia|antihyperlipidemic|lotensin|benazepril|fish\s+oil|naprosyn|tagamet|cimetidine|oxazepam|serax|serazapine|phytonadione|vitamin\s+k|epoetin|epogen|"
    r"excedrin(?:-pm)?|viagra|sildenafil|meclizine|pnv|prenatal\s+vitamins?|primat(?:e|i)ne(?:\s+mist)?|prolixin|fluphenazine|decanoate|ms\s*contin|roxanol|magic\s+mouthwash|concerta|linezolid|zyvox|betoptic|betaxolol|buspar|buspirone|remeron|mirtazapine|estrogen|topomax|topamax|creatine|testosterone|zyrtec|cetirizine|mvt|multivitamins?|mercaptopurine|6-?mp|6-?mercaptopurine|imodium|loperamide|arimidex|anastrozole|ortho-?35|triamterene|penicillin|pencillin|orap|pimozide|clonidine|catapres|remicade|infliximab|claritin|loratadine|coenzyme\s*q(?:10)?|cosopt|dorzolamide\s*/\s*timolol|roxicet|dapsone|nasonex|mometasone|ginkgo|gingko|gingko\s+baloba|ginkgo\s+biloba|suboxone|buprenorphine|avapro|irbesartan|benacar|benicar|chinese\s+medicine|traditional\s+chinese\s+medications?|rilutek|riluzole|combivir|sustiva|efavirenz|ibuprophen|oxaprozin|daypro|amaryl|glimepiride|proscar|proscar|finasteride|uristat|phenazopyridine|mestinol|mestinon|pyridostigmine|cellcept|mycophenolate|vitamins?|herbal\s+supplements?|supplements?|glucosamine|flonase|omeprozole|omeprazole|amytriptyline|klonipin|flumaran|dexatrim|axert|almotriptan|cosopt|voltaren|diclofenac|ppi|proton\s+pump\s+inhibitor"
    r")\b"
)

MED_LIST_SEPARATOR_RE = re.compile(r"(?is)(?:[,;]|\n|\s{2,}|\s+/\s+|\s+and\s+)")

ORDER_OR_INSTRUCTION_STYLE_RE = re.compile(
    r"(?is)\b(?:"
    r"please\s+(?:resume|stop|take)|continue\s+all\s+other\s+medications?|"
    r"new\s+medications?|were\s+(?:started|resumed|continued|added|tailored)|"
    r"was\s+(?:started|resumed|continued|added|tailored)|"
    r"have\s+been\s+added|has\s+been\s+added|tailored\s+to|"
    r"started\s+at\s+the\s+outside\s+hospital|at\s+the\s+outside\s+hospital|"
    r"discharged\s+to|post\s+procedure|after\s+surgery|before\s+surgery|"
    r"patient\s+was\s+admitted|was\s+admitted\s+to|developed\s+during|resolved\s+with|thought\s+secondary|"
    r"being\s+held\s+at\s+present|can\s+be\s+restarted|could\s+be\s+stopped|"
    r"iv\s*x\s*\d+|\bgtt\b|\bdrip\b|d5ns|normal\s+saline|made\s+npo"
    r")\b"
)


ORDER_OR_INSTRUCTION_START_RE = re.compile(
    r"(?is)^\s*(?:"
    r"please\s+(?:resume|stop|take)|take\s+[A-Za-z].*continue\s+all\s+other\s+medications?|"
    r"were\s+(?:resumed|continued|tailored)|was\s+(?:started|resumed|continued|tailored)|"
    r"and\s+was\s+started|have\s+been\s+added|has\s+been\s+added|"
    r"on\s+transfer\s*:|patient\s+was\s+admitted|was\s+admitted\s+to|"
    r"developed\s+during|resolved\s+with|thought\s+secondary"
    r")\b"
)


ADMISSION_MED_COLON_HINT_RE = re.compile(
    r"(?is)\b(?:outpatient|outpt\s+meds?|outpt\s+medications?)\b\s*:"
)


# Contexts that should be treated as strong evidence for preadmission/home meds.
# These are deliberately separated from the broader admission hint so that they
# can override generic order-style filters when the body is otherwise med-like.
HIGH_PRIORITY_ADMISSION_CONTEXT_RE = re.compile(
    r"(?is)\b(?:"
    r"medications?\s+on\s+(?:admission|readmission|presentation)|"
    r"medications?\s+at\s+(?:the\s+)?time\s+of\s+admission|"
    r"(?:at|upon|on)\s+(?:the\s+)?time\s+of\s+admission|"
    r"(?:at|upon|on)\s+admission|"
    r"home\s+(?:medications?|meds)|at\s+home|"
    r"outpatient\s+(?:medications?|meds)|outpatient\s*:|"
    r"outpt\s+(?:medications?|meds)\s*:|as\s+an\s+outpatient|"
    r"meds?\s+as\s+outpatient|"
    r"prior\s+to\s+admission|preadmission|pre\s*admission|pta\s+(?:medications?|meds)|"
    r"patient\s+(?:was\s+taking|was\s+on)|"
    r"he\s+was\s+taking|she\s+was\s+taking|"
    r"medications?\s+at\s+home"
    r")\b"
)

# Extract a home/outpatient/prior-admission subsection from mixed generic text,
# e.g. "ON TRANSFER: heparin drip ... Outpt meds: lipitor ...".  This prevents
# a transfer/ED order cluster from suppressing a later true home-med list.
HIGH_PRIORITY_SUBSECTION_START_RE = re.compile(
    r"(?is)\b(?:"
    r"at\s+home(?:\s+per\s+[^:]{1,80})?|"
    r"home\s+(?:medications?|meds)\s*(?:include|included|are|:)?|"
    r"as\s+an\s+outpatient|outpatient\s+(?:medications?|meds)?\s*(?:include|included|are|:)?|"
    r"outpt\s+(?:medications?|meds)\s*:|"
    r"prior\s+to\s+admission\s*:|"
    r"medications?\s+on\s+admission\s*(?:were|are|:)?|"
    r"medications?\s+at\s+(?:the\s+)?time\s+of\s+admission\s*(?:were|are|:)?|"
    r"patient\s+(?:was\s+taking|was\s+on)|"
    r"he\s+was\s+taking|she\s+was\s+taking"
    r")\b"
)

# These phrases can contain high-priority words such as "outpatient" or "home",
# but are not medication content. They are used only to validate extracted
# subsections, not to discard already-clean admission medication lists.
BAD_HIGH_PRIORITY_SUBSECTION_RE = re.compile(
    r"(?is)\b(?:"
    r"as\s+an\s+outpatient\s+(?:for\s+future\s+repair|to\s+return|for\s+follow\s*up|with\s+follow\s*up)|"
    r"outpatient\s+(?:clinic|follow\s*up|appointment|visit|management|workup|evaluation|repair)|"
    r"at\s+home\s+(?:care\s*givers?|services?|oxygen\s+company|vna|pt|ot)|"
    r"home\s+(?:care\s*givers?|services?|oxygen|vna)|"
    r"return\s+to\s+(?:clinic|their\s+clinic)|future\s+repair|care\s*givers?|"
    r"cardiovascular\s+system\s*:|pulmonary\s*:|renal\s*:|gi\s*:|neuro(?:logic)?\s*:|htn\s*:|diabetes\s*:|at\s+home\s+and\s+bring\s+log|bring\s+log\s+to\s+next\s+pcp|pcp\s+appt|he\s+was\s+taking\s+all\s+feeds\s+orally|taking\s+all\s+feeds\s+orally"
    r")\b"
)

# Hard discharge/post-procedure instructions should never be rescued merely
# because they mention "home medications".
ABSOLUTE_NON_ADMISSION_INSTRUCTION_RE = re.compile(
    r"(?is)\b(?:"
    r"please\s+(?:resume|stop|take)\b|"
    r"continue\s+all\s+other\s+medications?|"
    r"the\s+following\s+changes\s+were\s+made\s+to\s+your\s+medication|"
    r"new\s+prescription\s+for\s+pain\s+medication|"
    r"discharged\s+to\s+(?:rehab|home|skilled|snf)|"
    r"will\s+require\s+regular\s+follow\s+up\s+lab\s+draws|"
    r"being\s+held\s+at\s+present|can\s+be\s+restarted|could\s+be\s+stopped|"
    r"goal\s+inr\b|"
    r"post\s+procedure|after\s+surgery|before\s+surgery"
    r")\b"
)

# Headings/fragments that often trail after a true medication list due to lost
# section boundaries.  If the prefix before such a cue is medication-like, keep
# only the prefix.
RESIDUAL_COURSE_FRAGMENT_RE = re.compile(
    r"(?is)(?:"
    r"(?:^|\s)#\s*[A-Za-z][A-Za-z /-]{1,40}:|"
    r"\b(?:hospital\s+course|course\s*:|brief\s+hospital\s+course)\b|"
    r"\b(?:laborator(?:y|ies)|labs?|pertinent\s+labs?)\s*:|"
    r"\bpreoperative\s+laborator(?:y|ies)\s*:|"
    r"\bvital\s+signs\s*:|\bphysical\s+exam(?:ination)?\s*:|"
    r"\b(?:pulmonary|cardiovascular|cardiac|renal|gi|neuro|neurologic|transition(?:al)?\s+issues|code\s+status|communication)\s*:|"
    r"\btransfer\s+diagnos(?:is|es)\s*:|"
    r"\b(?:medications?\s+on\s+transfer|on\s+transfer|transfer\s+from\s+the\s+outside\s+hospital|medications?\s+at\s+the\s+outside\s+hospital)\b|"
    r"\b(?:preoperative\s+laboratories|preoperative\s+labs|taken\s+to\s+the\s+operating\s+room|patient\s+was\s+admitted|was\s+admitted\s+to|status\s+post\s+catheterization)\b|"
    r"\b(?:trops?\s+trended|ck\s+and\s+troponins|troponins?\s+were|follow\s+up\s+lab\s+draws)\b|"
    r"\b(?:new\s+medications?\s+that\s+were|new\s+medications?\s+include|in\s+the\s+hospital\s+the\s+patient\s+was\s+given)\b|"
    r"\b(?:car\s+seat|state\s+newborn\s+screen|newborn\s+screen|immunizations?|hearing\s+screen)\b"
    r")"
)

BAD_PREFIX_FRAGMENT_RE = re.compile(
    r"(?is)^\s*(?:"
    r"of\s+|and\s+|with\s+the\s+addition\s+of\s+|"
    r"sheet\s+does\s+not\s+have\s+|"
    r"were\s+were\s+adjusted|were\s+adjusted\s+accordingly|"
    r"were\s+(?:resumed|continued|tailored)|"
    r"was\s+(?:started|resumed|continued|tailored)|"
    r"coumadin\s+restarted\b|"
    r"please\s+|take\s+aspirin\b"
    r")"
)

# d/c can mean discontinued rather than discharge. These mentions should not by
# themselves make a home-med list discharge-contaminated.
D_C_DISCONTINUED_RE = re.compile(
    r"(?is)\b(?:now\s+|recently\s+|was\s+|were\s+)?(?:d\s*/\s*c|dc)\s*(?:'|e)?d\b|\bd\s*/\s*c['’]?ed\b|\bdc['’]?ed\b"
)

MED_CLASS_OR_UNCERTAIN_RE = re.compile(
    r"(?is)\b(?:"
    r"all\s+(?:anti-?hypertensive|blood\s+pressure|bp|diabetic|diabetes|cardiac|pain|psychiatric|seizure)\s+medications?|"
    r"(?:anti-?hypertensive|antihypertensives?|anti-?hyperlipidemia|anti-?hyperlipidemic|antihyperlipidemia|antihyperlipidemic|blood\s+pressure|bp|diabetic|diabetes|cardiac|pain|psychiatric|seizure)\s+(?:medications?|meds?)?|"
    r"one\s+pill\s+for\s+(?:htn|hypertension|blood\s+pressure)|unknown\s+(?:anti-?hypertensive|antihypertensive|bp|blood\s+pressure)(?:\s+med(?:ication)?)?|"
    r"(?:unknown|unk)\s+(?:medication|medications|dose|htn\s+medication|bp\s+medication)|"
    r"medications?\s+(?:not\s+known|unknown|unclear|not\s+completely\s+known)|"
    r"not\s+sure\s+(?:of|about)\s+(?:his|her|the)?\s*medications?|"
    r"eye\s+drops?|inhalers?|mdi'?s?|oral\s+contraceptives?|ocp\b|birth\s+control\s+(?:pills?|patch)|"
    r"anti-?spasmodic\s+eli(?:x|)ir|anti-?spasmodic\s+elixer|occasional\s+nsaids?\s+use|nsaids?|an\s+(?:anti-?hypertensive|blood\s+pressure)\s+of\s+unknown\s+name|(?:sleeping|pain|diet|acid|cough)\s+(?:pill|medicine)(?:\s*[-–—]?\s*(?:pt\s+)?(?:does\s+not|doesn['’]?t)\s+know\s+name)?|unknown\s+name\s+of\s+medication|medication\s+name\s+unknown|"
    r"vitamins?|multivitamins?|mvt|pnv|herbal\s+supplements?|otc\s+supplements?|supplements?|homeopathic|traditional\s+chinese\s+medications?|chinese\s+medicine|brazilian\s+medications?|tb\s+meds?|hiv\s+(?:medications?|cocktail)|anti-?seizure\s+meds?|birth\s+control|contraceptive|ppi|proton\s+pump\s+inhibitor|supplement"
    r")\b"
)


def _load_icd_desc_map(csv_path: str) -> Dict[str, str]:
    """Build version-aware ICD description lookup.

    A raw unversioned fallback is added only when the same code maps to one
    unique description across versions; ambiguous raw-code collisions are not
    silently assigned to whichever version appears first in the CSV.
    """
    if not csv_path:
        return {}

    versioned: Dict[str, str] = {}
    raw_descs: Dict[str, set] = defaultdict(set)
    for row in read_csv_rows(csv_path):
        code = first_present(row, DIAG_CODE_CANDS, "").upper()
        if not code:
            continue
        version = first_present(row, ICD_VERSION_CANDS, "")
        key = with_icd_version_prefix(version, code)
        desc = first_present(row, ["long_title", "LONG_TITLE", "short_title", "SHORT_TITLE"], "")
        if not desc:
            continue
        versioned[key] = desc
        raw_descs[code].add(desc)

    out = dict(versioned)
    for code, descriptions in raw_descs.items():
        if len(descriptions) == 1:
            out[code] = next(iter(descriptions))
    return out


def _codes_to_descs(codes: List[str], desc_map: Dict[str, str]) -> List[str]:
    return [desc_map.get(str(code).strip(), "") for code in codes]



def chartdate_from_note_row(row: dict) -> str:
    """Return the note's chart date (not the admission date)."""
    raw = first_present(row, CHARTTIME_CANDS, "")
    if not raw:
        return ""
    dt = base.parse_dt(raw)
    if dt is not None:
        return dt.date().isoformat()
    return raw.split("T", 1)[0].split(" ", 1)[0]


# -----------------------------------------------------------------------------
# MIMIC-IV discharge-note selection + field-level supplement bundle
# -----------------------------------------------------------------------------
# MIMIC-IV note/discharge.csv differs from MIMIC-III NOTEEVENTS:
#   * note_type is normally "DS" for discharge summaries;
#   * there is no DESCRIPTION == "Report" metadata field;
#   * multiple DS rows for one admission may contain a full summary, revisions,
#     or addendum-like fragments.
#
# Therefore we DO NOT use "latest note wins" and we DO NOT require a Report flag.
# The policy is:
#   1) Prefer a non-empty, non-addendum-like DS note as the PRIMARY note.
#   2) Rank primary candidates by admission-evidence section coverage, then text
#      completeness; NOTE_SEQ/time are only late tie-breakers.
#   3) If every non-empty DS row is addendum-like, use the best addendum-like row
#      as primary rather than dropping the admission.
#   4) Every other non-empty DS row is retained as a SUPPLEMENT candidate.
#   5) Each note is independently run through the same strict field cleaning.
#      Supplements may fill only fields that are still empty after primary
#      post-processing; they can never overwrite a valid primary field.
#
# This is field-level supplementation, NOT raw-text concatenation.

_ADDENDUM_NEAR_START_RE = re.compile(
    r"(?is)^\s*(?:"
    r"addendum\b|"
    r"addendum\s+to\s+(?:the\s+)?discharge\s+summary\b|"
    r"discharge\s+summary\s+addendum\b|"
    r"this\s+is\s+an?\s+addendum\b"
    r")"
)

_BG_FIELDS_FOR_SUPPLEMENT = (
    "chief_complaint",
    "history_of_present_illness",
    "past_medical_history",
    "allergies",
    "social_history",
    "family_history",
    "physical_exam",
)
_AUX_FIELDS_FOR_SUPPLEMENT = ("medications_on_admission",)

# MIMIC-IV discharge.csv usually provides NOTE_ID in addition to NOTE_SEQ.
NOTE_ID_CANDS = ["note_id", "NOTE_ID"]


def _note_text(row: dict) -> str:
    return first_present(row, TEXT_CANDS, "")


def _has_nonempty_note_text(row: dict) -> bool:
    return bool(_note_text(row).strip())


def _note_seq_value(row: dict) -> int:
    raw = first_present(row, NOTE_SEQ_CANDS, "")
    try:
        return int(float(raw)) if raw else -1
    except (TypeError, ValueError):
        return -1



def _note_time_key(row: dict) -> int:
    chart_dt = base.parse_dt(first_present(row, CHARTTIME_CANDS, ""))
    store_dt = base.parse_dt(first_present(row, STORETIME_CANDS, ""))
    dt = store_dt or chart_dt
    if dt is None:
        return -1
    return (((dt.toordinal() * 24 + dt.hour) * 60 + dt.minute) * 60 + dt.second)


def _is_addendum_like(row: dict) -> bool:
    """Detect notes whose leading content is explicitly addendum-like.

    We inspect only the beginning so that a complete discharge summary that
    merely contains an ADDENDUM section later is not demoted wholesale.
    """
    lead = _note_text(row)[:2000]
    return bool(_ADDENDUM_NEAR_START_RE.search(lead))


def _note_section_coverage(text: str) -> Tuple[int, int]:
    """Return (core_coverage, total_coverage) for ranking only.

    This is not a trust decision. A field is trusted only after it passes the
    strict postprocess_background() cleaning used for the final sample.
    """
    if not text.strip():
        return 0, 0
    try:
        sections, _ = base.extract_sections(text)
    except Exception:
        return 0, 0

    core_fields = (
        "history_of_present_illness",
        "past_medical_history",
        "allergies",
        "medications_on_admission",
    )
    all_fields = (
        "chief_complaint",
        "history_of_present_illness",
        "past_medical_history",
        "allergies",
        "social_history",
        "family_history",
        "physical_exam",
        "medications_on_admission",
    )
    core = sum(bool((sections.get(k) or "").strip()) for k in core_fields)
    total = sum(bool((sections.get(k) or "").strip()) for k in all_fields)
    return int(core), int(total)


def _note_rank(row: dict) -> Tuple[int, int, int, int, int, int]:
    """Rank MIMIC-IV DS notes without assuming latest == best.

    Ranking priority:
        non-addendum-like > core section coverage > total section coverage
        > text length > note_seq > time

    NOTE_SEQ/time are intentionally late tie-breakers. This prevents a later
    short addendum/revision from replacing a fuller primary discharge summary.
    """
    text = _note_text(row)
    core_coverage, total_coverage = _note_section_coverage(text)
    main_summary = 0 if _is_addendum_like(row) else 1
    text_len = min(len(text), 200000)
    note_seq = _note_seq_value(row)
    time_key = _note_time_key(row)
    return (
        main_summary,
        core_coverage,
        total_coverage,
        text_len,
        note_seq,
        time_key,
    )



def _note_source_info(row: dict, role: str) -> Dict[str, Any]:
    return {
        "role": role,
        "note_id": first_present(row, NOTE_ID_CANDS, ""),
        "note_type": first_present(row, NOTE_TYPE_CANDS, "").upper(),
        "note_seq": first_present(row, NOTE_SEQ_CANDS, ""),
        "charttime": first_present(row, CHARTTIME_CANDS, ""),
        "storetime": first_present(row, STORETIME_CANDS, ""),
        "addendum_like": bool(_is_addendum_like(row)),
    }



def choose_note_bundle(rows: List[dict]) -> Optional[Dict[str, Any]]:
    """Choose a DS primary and use other DS/AD notes only as field supplements.

    This adapts the MIMIC-III Report-preferred/not-required policy to MIMIC-IV:
    DS is the preferred full discharge summary; AD is an addendum and can only
    fill fields that remain empty after strict processing of the primary note.
    If no usable DS exists, the best non-empty AD is retained as an audited
    fallback rather than silently dropping the hospitalization.
    """
    if not rows:
        return None

    ds_rows = [r for r in rows if first_present(r, NOTE_TYPE_CANDS, "").upper() == "DS"]
    ad_rows = [r for r in rows if first_present(r, NOTE_TYPE_CANDS, "").upper() == "AD"]
    nonempty_ds = [r for r in ds_rows if _has_nonempty_note_text(r)]
    nonempty_ad = [r for r in ad_rows if _has_nonempty_note_text(r)]
    nonempty_ds_main = [r for r in nonempty_ds if not _is_addendum_like(r)]
    nonempty_ds_addendum_like = [r for r in nonempty_ds if _is_addendum_like(r)]

    if nonempty_ds_main:
        primary = max(nonempty_ds_main, key=_note_rank)
        selection_mode = "ds_primary_non_addendum"
        ds_supplements = [r for r in nonempty_ds if r is not primary]
        ds_supplements.sort(key=_note_rank, reverse=True)
        ad_supplements = sorted(
            nonempty_ad,
            key=lambda r: (_note_seq_value(r), _note_time_key(r), _note_rank(r)),
            reverse=True,
        )
    elif nonempty_ds:
        primary = max(nonempty_ds, key=_note_rank)
        selection_mode = "ds_addendum_like_only_primary"
        ds_supplements = [r for r in nonempty_ds if r is not primary]
        ds_supplements.sort(key=_note_rank, reverse=True)
        ad_supplements = sorted(
            nonempty_ad,
            key=lambda r: (_note_seq_value(r), _note_time_key(r), _note_rank(r)),
            reverse=True,
        )
    elif nonempty_ad:
        primary = max(nonempty_ad, key=_note_rank)
        selection_mode = "ad_only_primary"
        ds_supplements = []
        ad_supplements = [r for r in nonempty_ad if r is not primary]
        ad_supplements.sort(
            key=lambda r: (_note_seq_value(r), _note_time_key(r), _note_rank(r)),
            reverse=True,
        )
    else:
        # Preserve provenance for admissions whose DS/AD rows are all empty.
        empty_candidates = ds_rows or ad_rows
        if not empty_candidates:
            return None
        primary = max(empty_candidates, key=_note_rank)
        selection_mode = "all_candidate_text_empty"
        ds_supplements = []
        ad_supplements = []

    supplement_rows = []
    for row in ds_supplements:
        item = dict(row)
        item["_supplement_role"] = "ds_supplement"
        supplement_rows.append(item)
    for row in ad_supplements:
        item = dict(row)
        item["_supplement_role"] = "ad_supplement"
        supplement_rows.append(item)

    return {
        "primary_row": primary,
        "supplement_rows": supplement_rows,
        "selection_mode": selection_mode,
        "candidate_count": len(ds_rows) + len(ad_rows),
        "nonempty_candidate_count": len(nonempty_ds) + len(nonempty_ad),
        "main_candidate_count": len(nonempty_ds_main),
        "ds_candidate_count": len(ds_rows),
        "ds_nonempty_candidate_count": len(nonempty_ds),
        "ds_addendum_like_count": len(nonempty_ds_addendum_like),
        "ad_candidate_count": len(ad_rows),
        "ad_nonempty_candidate_count": len(nonempty_ad),
        # Compatibility field used by the primary-only adapter below.
        "addendum_candidate_count": len(nonempty_ds_addendum_like) + len(ad_rows),
        "supplement_candidate_count": len(supplement_rows),
    }


def choose_best_note(rows: List[dict]) -> Optional[dict]:
    """Backward-compatible accessor returning only the selected primary row."""
    bundle = choose_note_bundle(rows)
    if bundle is None:
        return None
    selected = dict(bundle["primary_row"])
    selected["_note_selection_mode"] = bundle["selection_mode"]
    selected["_note_candidate_count"] = bundle["candidate_count"]
    selected["_note_nonempty_candidate_count"] = bundle["nonempty_candidate_count"]
    selected["_note_main_candidate_count"] = bundle["main_candidate_count"]
    selected["_note_addendum_candidate_count"] = bundle["addendum_candidate_count"]
    selected["_note_supplement_candidate_count"] = bundle["supplement_candidate_count"]
    return selected



def _group_discharge_notes(
    notes_csv: str,
) -> Tuple[Dict[Tuple[str, str], List[dict]], List[Tuple[str, str, str]], Counter]:
    """Read only official MIMIC-IV discharge note types (DS and AD)."""
    grouped: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
    visit_keys: List[Tuple[str, str, str]] = []
    ingest_stats: Counter = Counter()

    for row in read_csv_rows(notes_csv):
        ingest_stats["input_note_rows"] += 1
        note_type = first_present(row, NOTE_TYPE_CANDS, "").upper()
        ingest_stats[f"input_note_type:{note_type or 'MISSING'}"] += 1
        if note_type not in {"DS", "AD"}:
            ingest_stats["excluded_non_discharge_note_type_rows"] += 1
            continue

        sid = base.normalize_id(first_present(row, SUBJECT_ID_CANDS))
        hadm = base.normalize_id(first_present(row, HADM_ID_CANDS))
        if not sid or not hadm:
            ingest_stats["excluded_missing_subject_or_hadm"] += 1
            continue

        chartdate = chartdate_from_note_row(row)
        grouped[(sid, hadm)].append(row)
        visit_keys.append((sid, hadm, chartdate))
        ingest_stats[f"accepted_note_type:{note_type}"] += 1

    print(
        f"Found {len(grouped)} unique visits with MIMIC-IV DS/AD notes; "
        f"accepted DS={ingest_stats.get('accepted_note_type:DS', 0)}, "
        f"AD={ingest_stats.get('accepted_note_type:AD', 0)}."
    )
    return grouped, visit_keys, ingest_stats



def build_note_bundle_map(
    notes_csv: str,
    return_stats: bool = False,
):
    """Return (subject_id, hadm_id) bundles with DS primary and AD supplements."""
    grouped, visit_keys, ingest_stats = _group_discharge_notes(notes_csv)
    bundle_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for key, rows in grouped.items():
        bundle = choose_note_bundle(rows)
        if bundle is not None:
            bundle_map[key] = bundle
    if return_stats:
        return bundle_map, visit_keys, ingest_stats
    return bundle_map, visit_keys


def build_note_map(notes_csv: str) -> Tuple[Dict[Tuple[str, str], dict], List[Tuple[str, str, str]]]:
    """Backward-compatible primary-only map.

    New field-supplement-aware callers should use build_note_bundle_map().
    """
    bundle_map, visit_keys = build_note_bundle_map(notes_csv)
    note_map: Dict[Tuple[str, str], dict] = {}
    for key, bundle in bundle_map.items():
        primary = dict(bundle["primary_row"])
        primary["_note_selection_mode"] = bundle["selection_mode"]
        primary["_note_candidate_count"] = bundle["candidate_count"]
        primary["_note_nonempty_candidate_count"] = bundle["nonempty_candidate_count"]
        primary["_note_main_candidate_count"] = bundle["main_candidate_count"]
        primary["_note_addendum_candidate_count"] = bundle["addendum_candidate_count"]
        primary["_note_supplement_candidate_count"] = bundle["supplement_candidate_count"]
        note_map[key] = primary
    return note_map, visit_keys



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


def _mimic4_age_at_admission(patient: dict, admission_row: dict) -> Tuple[Optional[int], str]:
    """Resolve age for one hospitalization, never reuse patient-level age as-is.

    Priority: a precomputed visit-level age on the admissions row; otherwise
    the official MIMIC-IV derived-age formula anchor_age + year(admittime) -
    anchor_year. The formula intentionally follows MIT-LCP age.sql, including
    the 91 top-coded anchor_age convention.
    """
    admission_age = _parse_optional_int(first_present(admission_row, ADMISSION_AGE_CANDS, ""))
    if admission_age is not None and admission_age >= 0:
        return admission_age, "admissions.age"

    anchor_age = patient.get("anchor_age")
    anchor_year = patient.get("anchor_year")
    admit_dt = base.parse_dt(first_present(admission_row, ADMITTIME_CANDS, ""))
    if anchor_age is None or anchor_year is None or admit_dt is None:
        return None, "unavailable"

    age = anchor_age + (admit_dt.year - anchor_year)
    if age < 0:
        return None, "invalid_anchor_calculation"
    return age, "anchor_age_plus_admission_year_delta"


def build_patient_demo_map(
    patients_csv: Optional[str],
    admissions_csv: Optional[str],
    admission_age_csv: Optional[str] = None,
) -> Dict[Tuple[str, str], dict]:
    """Join patient demographics to each admission using (subject_id, hadm_id).

    admission_age_csv is optional and may contain an externally precomputed
    age table keyed by subject_id + hadm_id. Standard MIMIC-IV admissions.csv
    does not contain age, so the fallback is the official anchor calculation.
    """
    patients: Dict[str, dict] = {}
    if patients_csv:
        for row in read_csv_rows(patients_csv):
            sid = base.normalize_id(first_present(row, SUBJECT_ID_CANDS))
            if not sid:
                continue
            patients[sid] = {
                "sex": first_present(row, SEX_CANDS, ""),
                "anchor_age": _parse_optional_int(first_present(row, ANCHOR_AGE_CANDS, "")),
                "anchor_year": _parse_optional_int(first_present(row, ANCHOR_YEAR_CANDS, "")),
            }

    precomputed_age: Dict[Tuple[str, str], int] = {}
    if admission_age_csv:
        for row in read_csv_rows(admission_age_csv):
            sid = base.normalize_id(first_present(row, SUBJECT_ID_CANDS))
            hadm = base.normalize_id(first_present(row, HADM_ID_CANDS))
            age = _parse_optional_int(first_present(row, ADMISSION_AGE_CANDS, ""))
            if sid and hadm and age is not None and age >= 0:
                precomputed_age[(sid, hadm)] = age

    demo: Dict[Tuple[str, str], dict] = defaultdict(dict)
    if admissions_csv:
        for row in read_csv_rows(admissions_csv):
            sid = base.normalize_id(first_present(row, SUBJECT_ID_CANDS))
            hadm = base.normalize_id(first_present(row, HADM_ID_CANDS))
            if not sid or not hadm:
                continue
            patient = patients.get(sid, {})
            if (sid, hadm) in precomputed_age:
                age, age_source = precomputed_age[(sid, hadm)], "admission_age_csv"
            else:
                age, age_source = _mimic4_age_at_admission(patient, row)
            demo[(sid, hadm)] = {
                "age": age,
                "sex": patient.get("sex", ""),
                "admittime": first_present(row, ADMITTIME_CANDS, ""),
                "dischtime": first_present(row, DISCHTIME_CANDS, ""),
                "age_source": age_source,
            }
    else:
        # Without admission time, anchor_age is not an admission-specific age.
        for sid, patient in patients.items():
            demo[(sid, "")] = {
                "age": None,
                "sex": patient.get("sex", ""),
                "admittime": "",
                "dischtime": "",
                "age_source": "unavailable_without_admission_time",
            }
    return demo



def build_admissions_by_patient(
    admissions_csv: Optional[str],
    note_visit_keys: List[Tuple[str, str, str]],
) -> Dict[str, List[dict]]:
    """Compatibility wrapper around the shared, deduplicating visit mapper."""
    return base.build_admissions_by_patient(admissions_csv, note_visit_keys)



def group_codes_by_hadm(code_csv: Optional[str], code_type: str) -> Dict[str, List[str]]:
    """Group ICD codes by admission, preserving the official seq_num order.

    For diagnoses, seq_num is the billing priority. For procedures it is the
    assigned within-stay sequence/priority; it is not treated as an exact event
    timestamp. The code string retains icd_version to prevent ICD-9/10 clashes.
    """
    if not code_csv:
        return {}

    code_cands = DIAG_CODE_CANDS if code_type == "diag" else PROC_CODE_CANDS
    rows_by_hadm: Dict[str, List[Tuple[bool, int, int, str]]] = defaultdict(list)
    for row_idx, row in enumerate(read_csv_rows(code_csv)):
        hadm = base.normalize_id(first_present(row, HADM_ID_CANDS))
        raw_code = base.normalize_id(first_present(row, code_cands)).upper()
        version = base.normalize_id(first_present(row, ICD_VERSION_CANDS))
        code = with_icd_version_prefix(version, raw_code)
        if not hadm or not code:
            continue
        seq_raw = first_present(row, SEQ_CANDS, "")
        seq_num = _parse_optional_int(seq_raw)
        rows_by_hadm[hadm].append((seq_num is None, seq_num if seq_num is not None else 10**9, row_idx, code))

    out: Dict[str, List[str]] = {}
    for hadm, items in rows_by_hadm.items():
        items.sort(key=lambda x: (x[0], x[1], x[2]))
        seen = set()
        ordered_codes = []
        for _, _, _, code in items:
            if code not in seen:
                seen.add(code)
                ordered_codes.append(code)
        out[hadm] = ordered_codes
    return out


def _format_progress(current: int, total: int, width: int = 30) -> str:
    if total <= 0:
        return f"wrote {current} samples"
    ratio = min(max(current / total, 0.0), 1.0)
    filled = int(width * ratio)
    bar = "#" * filled + "-" * (width - filled)
    return f"[{bar}] wrote {current}/{total} samples ({ratio * 100:.1f}%)"


def classify_physical_exam(physical_exam_text: str) -> str:
    body = (physical_exam_text or "").strip()
    if not body:
        return "missing"

    lead = "\n".join(base._leading_nonempty_lines(body, limit=4))
    if base.PHYSICAL_EXAM_NEGATIVE_HINT_RE.search(lead):
        return "non_admission"
    if base.PHYSICAL_EXAM_POSITIVE_HINT_RE.search(lead):
        return "admission"
    if PHYSICAL_EXAM_PROBABLE_CONTEXT_RE.search(lead):
        return "probable_admission"
    if base.PROBABLE_ADMISSION_EXAM_RE.search(lead):
        return "probable_admission"
    return "ambiguous"


def clean_physical_exam(text: str) -> Tuple[str, Optional[str]]:
    body = base.clean_simple_section("physical_exam", text, base.PHYSICAL_EXAM_STOP_PATTERNS)
    if not body:
        return "", None

    role = classify_physical_exam(body)
    # V11 keeps ambiguous exams instead of deleting them, because many
    # admission-style exams in MIMIC lack explicit admission markers.
    if role == "non_admission":
        return "", "physical_exam_role=non_admission"
    return body, None


def _has_strong_admission_med_hint(text: str) -> bool:
    body = text or ""
    return bool(
        STRONG_ADMISSION_MED_RE.search(body)
        or ADMISSION_MED_COLON_HINT_RE.search(body)
        or base.MEDS_ADMISSION_HINT_RE.search(body)
    )


def _has_high_priority_admission_context(text: str) -> bool:
    return bool(HIGH_PRIORITY_ADMISSION_CONTEXT_RE.search(text or ""))


def _is_absolute_non_admission_instruction(text: str) -> bool:
    return bool(ABSOLUTE_NON_ADMISSION_INSTRUCTION_RE.search(text or ""))


def _strip_dc_discontinued_mentions(text: str) -> str:
    return D_C_DISCONTINUED_RE.sub("discontinued", text or "")


def _has_med_entity_or_dose(text: str) -> bool:
    """True when text contains actual drug/class content, not just a cue or list number."""
    body = text or ""
    return bool(
        _extract_valid_negative_med_statement(body)
        or MED_CLASS_OR_UNCERTAIN_RE.search(body)
        or COMMON_MED_NAME_RE.search(body)
        or DOSE_OR_FREQ_RE.search(body)
    )


def _has_real_med_content(text: str, source_section: str = "") -> bool:
    """Return True only when text contains actual medication content.

    This is stricter than _looks_like_medication_text because high-priority cue
    words alone (e.g., "outpatient medications") or numbered system headings
    should not be sufficient for subsection extraction.
    """
    body = (text or "").strip()
    if not body:
        return False
    if _extract_valid_negative_med_statement(body):
        return True
    if re.match(r"(?is)^\s*(?:outpatient\s+(?:medications?|meds)?|home\s+(?:medications?|meds)?|at\s+home|as\s+an\s+outpatient)\s*[\.;:]?\s*$", body):
        return False
    if BAD_HIGH_PRIORITY_SUBSECTION_RE.search(body):
        # Allow only when a real drug/class/dose appears before the bad cue.
        # Do not let prefixes such as "outpatient medications. 2." count just
        # because they contain a numeric section marker.
        bad = BAD_HIGH_PRIORITY_SUBSECTION_RE.search(body)
        prefix = body[:bad.start()].strip(" .;:\n\t") if bad else ""
        return bool(prefix and _has_med_entity_or_dose(prefix))
    if MED_CLASS_OR_UNCERTAIN_RE.search(body):
        return True
    if _looks_like_med_name_list(body, source_section):
        return True
    score = _medication_structure_score(body)
    if source_section == "medications_generic":
        return score >= 2 and _has_med_entity_or_dose(body)
    return score >= 1


def _extract_high_priority_admission_subsection(text: str, source_section: str = "") -> Tuple[str, Optional[str]]:
    """Extract home/outpatient/admission-med subsection from mixed generic text."""
    body = (text or "").strip()
    if source_section != "medications_generic" or not body:
        return body, None
    if _has_high_priority_admission_context(body) and HIGH_PRIORITY_SUBSECTION_START_RE.match(body):
        # Cue-only or non-medical outpatient/home fragments should not be
        # accepted merely because they start with a high-priority phrase.
        if _has_real_med_content(body, source_section="medications_generic"):
            return body, None
        return body, None
    match = HIGH_PRIORITY_SUBSECTION_START_RE.search(body)
    if not match:
        return body, None
    # Do not erase a preceding discharge/post-procedure instruction such as
    # "Please resume your home medications".  That instruction should remain
    # visible to the absolute-instruction filter below.
    pre_match = body[:match.start()]
    if _is_absolute_non_admission_instruction(pre_match):
        return body, None
    candidate = body[match.start():].strip(" :;-\n\t")
    if candidate and _has_real_med_content(candidate, source_section="medications_generic"):
        return candidate, "extracted_high_priority_admission_subsection"
    return body, None


def _trim_at_residual_course_fragment(body: str, source_section: str = "") -> Tuple[str, Optional[str]]:
    """Trim hospital-course/lab/follow-up fragments after a med-like prefix."""
    text = (body or "").strip()
    if not text:
        return "", None
    match = RESIDUAL_COURSE_FRAGMENT_RE.search(text)
    if not match:
        return text, None
    prefix = text[:match.start()].strip(" .;:\n\t")
    prefix = _cleanup_trailing_med_fragment(prefix)
    if not prefix:
        return text, None
    if _extract_valid_negative_med_statement(prefix) or _looks_like_medication_text(prefix, source_section=source_section):
        return prefix, "truncated_at_residual_course_fragment"
    return text, None


def _cleanup_trailing_med_fragment(text: str) -> str:
    """Remove dangling parentheticals/connectives created by truncation.

    v11f cut at any unmatched "(", which incorrectly removed valid medication
    list tails such as insulin entries after "Lasix 20 mg daily (except ...".
    v11g trims an unmatched parenthesis only when the trailing text is short and
    not medication-like.
    """
    body = (text or "").strip(" .;:\n\t")
    if not body:
        return ""
    last_open = body.rfind("(")
    last_close = body.rfind(")")
    if last_open > last_close:
        tail = body[last_open + 1 :].strip()
        if len(tail) <= 80 and not _has_real_med_content(tail, source_section="medications_on_admission"):
            body = body[:last_open].strip(" .;:\n\t")
    body = re.sub(r"(?is)\s+\b(?:and|or|are|is|was|were|with|for)\b\s*$", "", body).strip(" .;:\n\t")
    return body

def _strip_local_discharge_tags(text: str) -> str:
    """Remove local discharge-med labels while preserving the medication item."""
    body = "".join(
        ITEM_LEVEL_DISCHARGE_TAG_RE.sub(" - ", line)
        for line in (text or "").splitlines(keepends=True)
    )
    body = re.sub(r"(?is)\s+-\s+-\s+", " - ", body)
    body = re.sub(r"(?is)[ \t]{2,}", " ", body)
    return body.strip()


def _strip_prior_discharge_source_prefix(text: str, source_section: str = "") -> Tuple[str, Optional[str]]:
    """Remove prior-discharge source labels used as admission-med evidence.

    This is intentionally stricter than a plain "Discharge Medications:" start:
    only prior/last/recent/per-summary/date-confirmed source labels are stripped.
    The remaining medication list is then validated before being kept.
    """
    body = (text or "").strip()
    if source_section not in {"medications_on_admission", "medications_generic"} or not body:
        return body, None

    match = PRIOR_DISCHARGE_SOURCE_PREFIX_RE.match(body)
    if not match:
        return body, None

    rest = body[match.end():].strip()
    validation_source = "medications_on_admission" if source_section == "medications_on_admission" else "medications_generic"
    if rest and _looks_like_medication_text(rest, source_section=validation_source):
        return rest, "removed_prior_discharge_source_label"
    return body, None


def _looks_like_valid_negative_med_statement(text: str) -> bool:
    return bool(NEGATIVE_MED_STATEMENT_RE.match(text or ""))


def _extract_valid_negative_med_statement(text: str) -> Optional[str]:
    """Return a complete leading no-medication/unknown statement if present.

    This protects valid semantics such as "AT HOME: None" and "No home
    medications. LABORATORY: ..." from being converted to an empty field or to
    a misleading cue-only fragment.
    """
    body = (text or "").strip()
    if not body:
        return None
    if _looks_like_valid_negative_med_statement(body):
        return body
    extra = EXTRA_NEGATIVE_MED_PREFIX_RE.match(body)
    if extra:
        stmt = extra.group(0).strip(" ;:\n\t")
        if stmt:
            return stmt
    match = NEGATIVE_MED_PREFIX_RE.match(body)
    if not match:
        return None
    stmt = match.group(0).strip(" ;:\n\t")
    if not stmt:
        return None
    # Avoid returning a bare "None" from arbitrary text; require medication or
    # admission/home context unless the whole body already matched above.
    if re.match(r"(?is)^none\.?$", stmt) and not re.search(r"(?is)\b(?:home|admission|medication|outpatient|prior\s+to\s+admission)\b", body[: max(match.end(), 80)]):
        return None
    return stmt


def _common_med_name_count(text: str) -> int:
    body = text or ""
    return len(set(m.group(0).lower() for m in COMMON_MED_NAME_RE.finditer(body)))


def _looks_like_med_name_list(text: str, source_section: str = "") -> bool:
    """Recognize short drug-name lists that lack dose/frequency.

    MIMIC-III often has bodies such as "synthroid, KCL, lisinopril" or
    "Lipitor Zetia" after the section heading was stripped. These are valid
    medications-on-admission even without explicit units.
    """
    body = (text or "").strip()
    if not body:
        return False
    if MED_CLASS_OR_UNCERTAIN_RE.search(body):
        return True
    common_count = _common_med_name_count(body)
    if common_count >= 3:
        return True
    if common_count >= 2 and (MED_LIST_SEPARATOR_RE.search(body) or len(body.split()) <= 18):
        return True
    # Single-drug short entries are acceptable in explicit admission sections,
    # and in generic sections when supported by dose/frequency/admission cue.
    if common_count >= 1:
        if source_section == "medications_on_admission" and len(body) <= 180:
            return True
        if (
            DOSE_OR_FREQ_RE.search(body)
            or _has_strong_admission_med_hint(body)
            or len(body.split()) <= 4
            or re.search(r"(?is)\b(?:dose|recently\s+(?:increased|decreased)|last\s+dose)\b", body)
        ):
            return True
    return False


def _is_order_or_instruction_style(text: str) -> bool:
    body = text or ""
    if ORDER_OR_INSTRUCTION_STYLE_RE.search(body):
        return True
    # Generic med rescue should not keep ED/transfer IV order clusters.
    if re.search(r"(?is)\bon\s+transfer\s*:", body) and re.search(r"(?is)\b(?:iv|x\s*1|gtt|drip|d5ns|morphine|zofran|protonix)\b", body):
        return True
    return False


def _starts_order_or_instruction_style(text: str) -> bool:
    body = text or ""
    return bool(ORDER_OR_INSTRUCTION_START_RE.search(body))


def _medication_structure_score(text: str) -> int:
    """A conservative lexical/structure score for medication-list-like text."""
    body = text or ""
    score = 0
    score += min(4, len(DOSE_OR_FREQ_RE.findall(body)))
    score += min(3, len(LIST_ITEM_RE.findall(body)))
    # Inline enumerations after section extraction often become "1. Drug ... 2. Drug ...".
    score += min(3, len(re.findall(r"(?is)(?:^|\s)\d+\s*[\.)]\s*[A-Za-z][A-Za-z0-9\-\[\]/]+", body)))
    # Common medication-list separators in MIMIC notes.
    score += min(2, len(re.findall(r"(?is)\b(?:po|iv|inh|nas|td|subq|sq)\b", body)))
    # Short lists that only contain medication names and no dose/frequency.
    score += min(3, _common_med_name_count(body))
    return score


def _looks_like_medication_text(text: str, source_section: str = "") -> bool:
    body = (text or "").strip()
    if not body:
        return False
    if _extract_valid_negative_med_statement(body):
        return True
    if BAD_PREFIX_FRAGMENT_RE.match(body) and not _has_high_priority_admission_context(body):
        return False
    if MED_CLASS_OR_UNCERTAIN_RE.search(body):
        return True
    # Pure connective fragments are not medication lists.
    if re.match(r"(?is)^\s*(?:-|were\s+made|were\s+continued|as|being|from|\(?from|\(?based|per\s+\[\*\*[^\]]+\*\*\]|identical\s+to|the\s+same\s+as)\s*\.?\s*$", body):
        return False
    if re.match(r"(?is)^\s*(?:(?:at|upon|on)\s+admission|admission|outpatient|outpt\s+meds?)\s*[:=\-]?\s*$", body):
        return False
    # Very short strings can still be valid single meds/abbreviations, e.g. ASA.
    if len(body) < 12 and not (DOSE_OR_FREQ_RE.search(body) or _looks_like_med_name_list(body, source_section)):
        return False
    if _has_strong_admission_med_hint(body):
        return True
    if _looks_like_med_name_list(body, source_section):
        return True
    # Explicit admission-medication sections can contain a single medication or one structured entry.
    threshold = 1 if source_section == "medications_on_admission" else 2
    return _medication_structure_score(body) >= threshold


def _generic_can_be_rescued_as_med_list(body: str) -> bool:
    """Allow generic Medications sections that are probably true med lists."""
    text = (body or "").strip()
    if not text:
        return False
    if _extract_valid_negative_med_statement(text):
        return True
    if _is_absolute_non_admission_instruction(text):
        return False
    if STRONG_DISCHARGE_MED_RE.search(text) or DISCHARGE_AFTERCARE_HEADING_RE.search(text):
        return False
    high_priority = _has_high_priority_admission_context(text)
    if (HIGH_RISK_NON_ADMISSION_MED_RE.search(text) or _is_order_or_instruction_style(text)) and not high_priority:
        return False
    return _looks_like_medication_text(text, source_section="medications_generic")

def _trim_at_strong_discharge_section(body: str) -> Tuple[str, Optional[str]]:
    match = STRONG_DISCHARGE_SECTION_RE.search(body or "")
    if not match:
        return body.strip(), None

    trimmed = body[: match.start()].strip()
    if not trimmed:
        return "", "discharge_like_start"
    return trimmed, "truncated_at_discharge_section"


def _trim_before_discharge_med_cue(body: str, source_section: str = "") -> Tuple[str, Optional[str]]:
    """Trim at the first strong discharge-medication cue if safe.

    Important distinction:
    - For an explicit medications_on_admission section, the section heading has
      usually already been stripped by section extraction, so the surviving list
      may not contain words like "admission", "home", or "current".  In that
      case, a non-empty prefix before a discharge cue should be preserved.
    - For a generic Medications section, the prefix must still contain a strong
      admission/home-medication hint; otherwise ordinary discharge-course text
      before an inline "on discharge" phrase could be misclassified as home
      medications.
    """
    text = (body or "").strip()
    if not text:
        return "", None

    heading = STRONG_DISCHARGE_SECTION_RE.search(text)
    cue = STRONG_DISCHARGE_MED_RE.search(text)
    matches = [m for m in (heading, cue) if m is not None]
    if not matches:
        return text, None

    first = min(matches, key=lambda m: m.start())
    is_inline_cue = cue is not None and cue.start() == first.start() and (
        heading is None or cue.start() < heading.start()
    )

    cut_pos = first.start()
    if is_inline_cue:
        # For inline expressions such as "Warfarin held on discharge", a safe
        # sentence/list boundary is preferred. If no boundary is present, explicit
        # admission-medication sections keep the prefix up to the cue because the
        # source section itself is the admission signal. Generic sections remain
        # strict and may be dropped below if no admission hint survives.
        pre = text[: first.start()].rstrip()
        boundary_positions = [pre.rfind("\n"), pre.rfind("."), pre.rfind(";")]
        boundary = max(boundary_positions)
        if boundary >= 0:
            cut_pos = boundary + 1
        elif source_section != "medications_on_admission":
            cut_pos = 0

    prefix = text[:cut_pos].strip()
    if not prefix:
        return "", "discharge_like_start" if first.start() == 0 else "discharge_like_body"

    if source_section == "medications_on_admission":
        return prefix, "truncated_before_discharge_med_cue"

    # Generic sections need an explicit surviving admission/home cue.
    if _has_strong_admission_med_hint(prefix):
        return prefix, "truncated_before_discharge_med_cue"

    return "", "discharge_like_body"


def clean_medications_on_admission(text: str, source_section: str = "") -> Tuple[str, Optional[str]]:
    raw_body = base.trim_section_body("medications_on_admission", text)
    if not raw_body:
        return "", None

    body = base.clean_simple_section("medications_on_admission", raw_body, base.MEDICATIONS_STOP_PATTERNS)
    if not body:
        return "", "trimmed_to_empty"

    if ALLERGY_ONLY_MED_LEAK_RE.match(body):
        return "", "allergy_only_in_medications"

    body = _strip_local_discharge_tags(body)
    body, source_label_reason = _strip_prior_discharge_source_prefix(body, source_section)

    # Preserve complete or leading negative/unknown medication statements before
    # high-priority subsection extraction. Otherwise "No outpatient medications"
    # can be transformed into the false positive fragment "outpatient medications".
    negative_statement = _extract_valid_negative_med_statement(body)
    if negative_statement:
        if source_section == "medications_generic" and not _has_strong_admission_med_hint(body):
            return "", "generic_negative_without_admission_context"
        return negative_statement.strip(), source_label_reason or "negative_med_statement"

    # For mixed generic text, recover a later home/outpatient/admission-med
    # subsection before broad transfer/order filters are applied.
    body, subsection_reason = _extract_high_priority_admission_subsection(body, source_section)
    if subsection_reason:
        source_label_reason = source_label_reason or subsection_reason

    # Drop obvious discharge-medication bodies before looking for admission
    # hints. Discharge instructions frequently say "resume admission meds",
    # which should not rescue the whole discharge section.
    if base.MEDS_DISCHARGE_START_RE.match(body) or DISCHARGE_MED_START_RE.match(body):
        return "", "discharge_like_start"

    if DISCHARGE_REFERENCE_ONLY_RE.match(body):
        return "", "references_discharge_medications_only"

    # Do not treat negated mentions such as "not discharge meds" or
    # "left off Discharge Med List" as discharge-medication contamination.
    skip_discharge_trim = bool(NEGATED_DISCHARGE_MED_RE.search(body))

    if skip_discharge_trim:
        trim_reason = source_label_reason
    else:
        body, trim_reason = _trim_before_discharge_med_cue(body, source_section)
        trim_reason = source_label_reason or trim_reason
    if not body:
        return "", trim_reason or "trimmed_to_empty"

    body, trim_reason_2 = _trim_at_strong_discharge_section(body)
    trim_reason = trim_reason or trim_reason_2
    if not body:
        return "", trim_reason or "trimmed_to_empty"

    body, trim_reason_3 = _trim_at_residual_course_fragment(body, source_section)
    trim_reason = trim_reason or trim_reason_3
    if not body:
        return "", trim_reason or "trimmed_to_empty"

    has_admission_hint = _has_strong_admission_med_hint(body)

    # A generic section can contain broad words like "outpatient" or "at home"
    # without being a medication list (e.g., outpatient clinic/future repair or
    # home care givers).  If the admission cue exists but no real medication
    # content follows, do not let the cue alone rescue the body.
    if source_section == "medications_generic" and has_admission_hint and not _has_real_med_content(body, source_section="medications_generic"):
        return "", "generic_admission_hint_without_med_content"

    body_for_discharge_count = _strip_dc_discontinued_mentions(body)
    discharge_hits = len(re.findall(r"(?is)\b(?:discharg\w*|d\s*/\s*c|dc)\b", body_for_discharge_count))
    has_strong_discharge_cue = bool(STRONG_DISCHARGE_MED_RE.search(body))
    has_aftercare_heading = bool(DISCHARGE_AFTERCARE_HEADING_RE.search(body))

    # Generic "Medications:" sections are high-risk because the heading does
    # not specify admission/home/prior-to-admission timing.  In this stricter
    # v11j variant, do NOT rescue a generic section merely because it looks like
    # a medication list: without an explicit admission-related cue, it may be
    # discharge medication, transfer medication, or inpatient-process medication.
    if source_section == "medications_generic" and not has_admission_hint:
        reason = "generic_without_strong_admission_hint"
        if trim_reason:
            reason += "_after_trim"
        return "", reason

    # Do not keep residual discharge-like bodies merely because they contain the
    # phrase "admission medications" inside a discharge instruction.
    if has_strong_discharge_cue or has_aftercare_heading:
        if source_section == "medications_generic":
            return "", "generic_discharge_like_body"
        return "", "discharge_like_body"

    # A last-resort guard: if the remaining text has multiple discharge tokens
    # and no strong admission/home-medication heading, it is not a clean
    # medications-on-admission field. Negated mentions were handled above.
    if discharge_hits >= 2 and not has_admission_hint and not NEGATED_DISCHARGE_MED_RE.search(body):
        return "", "discharge_mentions_without_admission_hint"

    if source_section == "medications_generic" and _is_order_or_instruction_style(body):
        if _is_absolute_non_admission_instruction(body) or not _has_high_priority_admission_context(body):
            return "", "generic_order_or_instruction_like_body"

    if source_section == "medications_on_admission" and _starts_order_or_instruction_style(body) and not has_admission_hint:
        return "", "order_or_instruction_like_body"

    body = _cleanup_trailing_med_fragment(body)
    if not body:
        return "", "invalid_or_fragment_after_cleaning"

    if not _looks_like_medication_text(body, source_section=source_section):
        return "", "invalid_or_fragment_after_cleaning"

    return body, trim_reason

def postprocess_background(raw_sections: Dict[str, str]):
    physical_exam_raw = raw_sections.get("physical_exam", "")
    physical_exam, physical_exam_filter_reason = clean_physical_exam(physical_exam_raw)
    physical_exam_role = classify_physical_exam(
        base.clean_simple_section("physical_exam", physical_exam_raw, base.PHYSICAL_EXAM_STOP_PATTERNS)
    )

    meds_explicit = raw_sections.get("medications_on_admission", "").strip()
    meds_generic = raw_sections.get("medications_generic", "").strip()
    medications_on_admission = ""
    meds_filter_reason = None
    meds_source_section = ""

    # Prefer the explicit admission-medications section. If it is rejected as
    # discharge-like or otherwise empty, fall back to a generic medications
    # section only if that generic section contains a strong admission/home cue.
    meds_candidates = []
    if meds_explicit:
        meds_candidates.append(("medications_on_admission", meds_explicit))
    if meds_generic:
        meds_candidates.append(("medications_generic", meds_generic))

    for candidate_source, candidate_raw in meds_candidates:
        cleaned, reason = clean_medications_on_admission(candidate_raw, candidate_source)
        if cleaned:
            medications_on_admission = cleaned
            meds_source_section = candidate_source
            meds_filter_reason = reason
            break
        if meds_filter_reason is None:
            meds_filter_reason = reason
        elif reason:
            meds_filter_reason = f"{meds_filter_reason}; fallback_{candidate_source}={reason}"

    bg_text = {
        "chief_complaint": base.clean_simple_section("chief_complaint", raw_sections.get("chief_complaint", ""), base.CHIEF_COMPLAINT_STOP_PATTERNS),
        "history_of_present_illness": base.clean_history_of_present_illness(raw_sections.get("history_of_present_illness", "")),
        "past_medical_history": base.clean_simple_section("past_medical_history", raw_sections.get("past_medical_history", ""), base.PMH_STOP_PATTERNS),
        "allergies": base.clean_simple_section("allergies", raw_sections.get("allergies", ""), base.ALLERGIES_STOP_PATTERNS),
        "social_history": base.clean_simple_section("social_history", raw_sections.get("social_history", ""), base.SOCIAL_HISTORY_STOP_PATTERNS),
        "family_history": base.clean_simple_section("family_history", raw_sections.get("family_history", ""), base.FAMILY_HISTORY_STOP_PATTERNS),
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
    bg_meta["bg_quality"] = base.compute_bg_quality(bg_text, physical_exam_role)

    aux_text = {
        "medications_on_admission": medications_on_admission
    }
    return bg_text, bg_meta, aux_text



def merge_note_bundle_fields(
    bundle: Dict[str, Any],
) -> Tuple[Dict[str, str], Dict[str, Any], Dict[str, str], List[dict]]:
    """Merge primary + supplements after strict per-note post-processing.

    A supplement is allowed to fill only a final field that is empty after the
    primary has been processed. This means a raw primary section rejected by the
    strict cleaner (e.g. discharge physical exam or discharge medications) does
    not block a valid admission-time field from another DS note.
    """
    primary = bundle["primary_row"]
    candidates = [("primary", primary)] + [
        (row.get("_supplement_role", "supplement"), row)
        for row in bundle.get("supplement_rows", [])
    ]

    merged_bg: Optional[Dict[str, str]] = None
    merged_meta: Optional[Dict[str, Any]] = None
    merged_aux: Optional[Dict[str, str]] = None
    field_sources: Dict[str, Dict[str, Any]] = {}
    supplemented_fields: List[str] = []
    supplements_used: List[dict] = []
    processed_note_audit: List[dict] = []

    for role, row in candidates:
        text = _note_text(row)
        raw_sections, headers = base.extract_sections(text)
        bg, meta, aux = postprocess_background(raw_sections)
        source_info = _note_source_info(row, role)
        source_info["text_length"] = len(text)
        source_info["header_count"] = len(headers)

        processed_note_audit.append({
            **source_info,
            "nonempty_bg_fields": [
                field for field in _BG_FIELDS_FOR_SUPPLEMENT
                if (bg.get(field) or "").strip()
            ],
            "has_medications_on_admission": bool(
                (aux.get("medications_on_admission") or "").strip()
            ),
        })

        if merged_bg is None:
            merged_bg = dict(bg)
            merged_meta = dict(meta)
            merged_aux = dict(aux)
            for field in _BG_FIELDS_FOR_SUPPLEMENT:
                if (merged_bg.get(field) or "").strip():
                    field_sources[field] = dict(source_info)
            for field in _AUX_FIELDS_FOR_SUPPLEMENT:
                if (merged_aux.get(field) or "").strip():
                    field_sources[field] = dict(source_info)
            continue

        used_this_note: List[str] = []

        for field in _BG_FIELDS_FOR_SUPPLEMENT:
            if not (merged_bg.get(field) or "").strip() and (bg.get(field) or "").strip():
                merged_bg[field] = bg[field]
                field_sources[field] = dict(source_info)
                supplemented_fields.append(field)
                used_this_note.append(field)

                # Physical-exam role/provenance must follow the note that supplied
                # the accepted physical exam, not the primary note that lacked it.
                if field == "physical_exam":
                    for key in (
                        "physical_exam_raw",
                        "physical_exam_role",
                        "physical_exam_filter_reason",
                    ):
                        if key in meta:
                            merged_meta[key] = meta.get(key)

        for field in _AUX_FIELDS_FOR_SUPPLEMENT:
            if not (merged_aux.get(field) or "").strip() and (aux.get(field) or "").strip():
                merged_aux[field] = aux[field]
                field_sources[field] = dict(source_info)
                supplemented_fields.append(field)
                used_this_note.append(field)

                # Admission-medication cleaning metadata must also come from the
                # note that actually supplied the final med0 field.
                for key in (
                    "medications_on_admission_filter_reason",
                    "medications_source_section",
                ):
                    if key in meta:
                        merged_meta[key] = meta.get(key)

        if used_this_note:
            supplements_used.append({
                **source_info,
                "fields": used_this_note,
            })

    merged_bg = merged_bg or {field: "" for field in _BG_FIELDS_FOR_SUPPLEMENT}
    merged_meta = merged_meta or {}
    merged_aux = merged_aux or {"medications_on_admission": ""}

    # Recompute aggregate flags and quality after supplementation.
    merged_meta["has_hpi"] = bool((merged_bg.get("history_of_present_illness") or "").strip())
    merged_meta["has_pmh"] = bool((merged_bg.get("past_medical_history") or "").strip())
    merged_meta["has_allergies"] = bool((merged_bg.get("allergies") or "").strip())
    merged_meta["has_chief_complaint"] = bool((merged_bg.get("chief_complaint") or "").strip())
    physical_role = merged_meta.get("physical_exam_role", "missing") or "missing"
    merged_meta["bg_quality"] = base.compute_bg_quality(merged_bg, physical_role)

    primary_info = _note_source_info(primary, "primary")
    merged_meta.update({
        "note_selection_mode": bundle.get("selection_mode", "unknown"),
        "note_candidate_count": int(bundle.get("candidate_count", 1)),
        "note_nonempty_candidate_count": int(bundle.get("nonempty_candidate_count", 0)),
        "note_main_candidate_count": int(bundle.get("main_candidate_count", 0)),
        "note_addendum_candidate_count": int(bundle.get("addendum_candidate_count", 0)),
        "note_supplement_candidate_count": int(bundle.get("supplement_candidate_count", 0)),
        "primary_note_source": primary_info,
        "field_sources": field_sources,
        "supplemented_fields": supplemented_fields,
        "supplement_note_count_used": len(supplements_used),
        "supplement_notes_used": supplements_used,
        "processed_note_audit": processed_note_audit,
    })

    return merged_bg, merged_meta, merged_aux, processed_note_audit



def _plain_stats(value: Any) -> Any:
    if isinstance(value, Counter):
        return {str(k): _plain_stats(v) for k, v in value.items()}
    if isinstance(value, dict):
        return {str(k): _plain_stats(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_stats(v) for v in value]
    return value


def build_visit_samples(
    notes_csv: str,
    out_jsonl: str,
    out_stats: Optional[str] = None,
    patients_csv: Optional[str] = None,
    admissions_csv: Optional[str] = None,
    diagnoses_csv: Optional[str] = None,
    procedures_csv: Optional[str] = None,
    diagnoses_dict_csv: Optional[str] = None,
    procedures_dict_csv: Optional[str] = None,
    keep_low_quality: bool = True,
    admission_age_csv: Optional[str] = None,
):
    # Validate every explicitly supplied input path before beginning a long run.
    required_paths = {"notes_csv": notes_csv}
    optional_paths = {
        "patients_csv": patients_csv,
        "admissions_csv": admissions_csv,
        "diagnoses_csv": diagnoses_csv,
        "procedures_csv": procedures_csv,
        "diagnoses_dict_csv": diagnoses_dict_csv,
        "procedures_dict_csv": procedures_dict_csv,
        "admission_age_csv": admission_age_csv,
    }
    for label, path in {**required_paths, **optional_paths}.items():
        if path and not Path(path).is_file():
            raise FileNotFoundError(f"{label} does not exist or is not a file: {path}")

    note_bundle_map, note_visit_keys, ingest_stats = build_note_bundle_map(
        notes_csv, return_stats=True
    )
    demo_map = build_patient_demo_map(
        patients_csv, admissions_csv, admission_age_csv=admission_age_csv
    )
    admissions_by_patient = base.build_admissions_by_patient(admissions_csv, note_visit_keys)
    diag_by_hadm = group_codes_by_hadm(diagnoses_csv, "diag")
    proc_by_hadm = group_codes_by_hadm(procedures_csv, "proc")
    diag_desc_map = _load_icd_desc_map(diagnoses_dict_csv or "")
    proc_desc_map = _load_icd_desc_map(procedures_dict_csv or "")

    selection_mode_counts = Counter(
        bundle.get("selection_mode", "unknown") for bundle in note_bundle_map.values()
    )
    primary_note_type_counts = Counter(
        first_present(bundle.get("primary_row", {}), NOTE_TYPE_CANDS, "").upper() or "MISSING"
        for bundle in note_bundle_map.values()
    )
    candidate_type_counts = Counter()
    for bundle in note_bundle_map.values():
        candidate_type_counts["DS"] += int(bundle.get("ds_candidate_count", 0))
        candidate_type_counts["AD"] += int(bundle.get("ad_candidate_count", 0))

    n_admissions = sum(len(v) for v in admissions_by_patient.values())
    stats = {
        "input_note_stats": ingest_stats,
        "n_note_visits": len(note_bundle_map),
        "n_admissions_including_note_only": n_admissions,
        "note_selection_mode": selection_mode_counts,
        "primary_note_type": primary_note_type_counts,
        "candidate_note_type": candidate_type_counts,
        "supplemented_field": Counter(),
        "visits_with_field_supplement": 0,
        "supplement_notes_used": Counter(),
        "field_coverage": Counter(),
        "physical_exam_role": Counter(),
        "medications_filter_reason": Counter(),
        "medications_source_section": Counter(),
        "age_source": Counter(),
        "missing_age": 0,
        "note_only_visits_missing_admission_row": 0,
        "admissions_without_discharge_note": 0,
        "diagnosis_codes_written": 0,
        "procedure_codes_written": 0,
        "diagnosis_descriptions_missing": 0,
        "procedure_descriptions_missing": 0,
        "low_quality_dropped": 0,
        "n_written": 0,
    }

    out_path = Path(out_jsonl)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_stats:
        Path(out_stats).parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as fout:
        for patient_id, visits in admissions_by_patient.items():
            hist_diag_visits: List[List[str]] = []
            hist_proc_visits: List[List[str]] = []

            for visit_index, visit in enumerate(visits):
                hadm_id = base.normalize_id(visit["HADM_ID"])
                key = (patient_id, hadm_id)
                note_bundle = note_bundle_map.get(key)
                curr_diag = diag_by_hadm.get(hadm_id, [])
                curr_proc = proc_by_hadm.get(hadm_id, [])

                if visit.get("admission_record_missing"):
                    stats["note_only_visits_missing_admission_row"] += 1

                if not note_bundle:
                    stats["admissions_without_discharge_note"] += 1
                    # Match the MIMIC-III logic: prior structured admissions still
                    # contribute to history even when no discharge note exists.
                    hist_diag_visits.append(curr_diag)
                    hist_proc_visits.append(curr_proc)
                    continue

                note_row = note_bundle["primary_row"]
                bg_text, bg_meta, aux_text, processed_note_audit = merge_note_bundle_fields(note_bundle)
                bg_meta["processed_note_audit"] = processed_note_audit

                for field in bg_meta.get("supplemented_fields", []):
                    stats["supplemented_field"][field] += 1
                if bg_meta.get("supplemented_fields"):
                    stats["visits_with_field_supplement"] += 1
                    stats["supplement_notes_used"][int(bg_meta.get("supplement_note_count_used", 0))] += 1

                field_values = {
                    **{k: bg_text.get(k, "") for k in _BG_FIELDS_FOR_SUPPLEMENT},
                    "medications_on_admission": aux_text.get("medications_on_admission", ""),
                }
                for field, value in field_values.items():
                    stats["field_coverage"][f"{field}:present" if str(value or "").strip() else f"{field}:missing"] += 1

                stats["physical_exam_role"][bg_meta.get("physical_exam_role", "missing")] += 1
                med_reason = bg_meta.get("medications_on_admission_filter_reason")
                if med_reason:
                    stats["medications_filter_reason"][str(med_reason)] += 1
                med_source = bg_meta.get("medications_source_section")
                if med_source:
                    stats["medications_source_section"][str(med_source)] += 1

                demo = demo_map.get((patient_id, hadm_id), {})
                age_source = demo.get("age_source", "unavailable")
                stats["age_source"][str(age_source)] += 1
                if demo.get("age") is None:
                    stats["missing_age"] += 1

                if (not keep_low_quality) and bg_meta.get("bg_quality") == "low":
                    stats["low_quality_dropped"] += 1
                    hist_diag_visits.append(curr_diag)
                    hist_proc_visits.append(curr_proc)
                    continue

                curr_diag_desc = _codes_to_descs(curr_diag, diag_desc_map)
                curr_proc_desc = _codes_to_descs(curr_proc, proc_desc_map)
                stats["diagnosis_codes_written"] += len(curr_diag)
                stats["procedure_codes_written"] += len(curr_proc)
                stats["diagnosis_descriptions_missing"] += sum(not x for x in curr_diag_desc)
                stats["procedure_descriptions_missing"] += sum(not x for x in curr_proc_desc)

                chartdate = chartdate_from_note_row(note_row)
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
                        "diag_desc_visits": [_codes_to_descs(list(x), diag_desc_map) for x in hist_diag_visits],
                        "proc_desc_visits": [_codes_to_descs(list(x), proc_desc_map) for x in hist_proc_visits],
                    },
                    "current": {
                        "diag_codes": list(curr_diag),
                        "proc_codes": list(curr_proc),
                        "diag_descs": curr_diag_desc,
                        "proc_descs": curr_proc_desc,
                    },
                    "bg_text": bg_text,
                    "bg_meta": bg_meta,
                    "aux_text": aux_text,
                    # Audit-only metadata; the Embedding scripts continue to read
                    # the same demo/history/current/bg_text/aux_text fields.
                    "source_meta": {
                        "dataset": "MIMIC-IV",
                        "note_id": first_present(note_row, NOTE_ID_CANDS, ""),
                        "note_type": first_present(note_row, NOTE_TYPE_CANDS, "").upper(),
                        "note_seq": first_present(note_row, NOTE_SEQ_CANDS, ""),
                        "note_charttime": first_present(note_row, CHARTTIME_CANDS, ""),
                        "note_storetime": first_present(note_row, STORETIME_CANDS, ""),
                        "admittime": demo.get("admittime", ""),
                        "dischtime": demo.get("dischtime", ""),
                        "age_source": age_source,
                        "diagnosis_scope": "discharge_billed_whole_admission",
                        "procedure_scope": "hospital_billed_whole_admission",
                    },
                }
                fout.write(json.dumps(sample, ensure_ascii=False) + "\n")
                stats["n_written"] += 1

                hist_diag_visits.append(curr_diag)
                hist_proc_visits.append(curr_proc)

                if stats["n_written"] % 10000 == 0:
                    print(
                        f"Progress: {stats['n_written']}/{len(note_bundle_map)}, "
                        f"latest subject_id={patient_id}, hadm_id={hadm_id}",
                        flush=True,
                    )

    if out_stats:
        with Path(out_stats).open("w", encoding="utf-8") as f:
            json.dump(_plain_stats(stats), f, ensure_ascii=False, indent=2)

    return stats



def main():
    parser = argparse.ArgumentParser(
        description="Build MIMIC-IV FLAME-style visit JSONL with DS-primary/AD-supplement extraction."
    )
    root = Path(__file__).resolve().parents[2] / "data" / "mimic4"
    parser.add_argument("--data-root", default=str(root / "raw"))
    parser.add_argument("--notes-csv", default=None)
    parser.add_argument("--patients-csv", default=None)
    parser.add_argument("--admissions-csv", default=None)
    parser.add_argument("--admission-age-csv", default=None,
                        help="Optional derived admission-age table keyed by subject_id + hadm_id")
    parser.add_argument("--diagnoses-csv", default=None)
    parser.add_argument("--procedures-csv", default=None)
    parser.add_argument("--diagnoses-dict-csv", default=None)
    parser.add_argument("--procedures-dict-csv", default=None)
    parser.add_argument("--out-jsonl", default=None)
    parser.add_argument("--out-stats", default=None)
    parser.add_argument("--drop-low-quality", action="store_true")
    args = parser.parse_args()

    data_root = Path(args.data_root)
    note_dir = data_root / "note"
    hosp_dir = data_root / "hosp"
    notes_csv = args.notes_csv or str(note_dir / "discharge.csv")
    patients_csv = args.patients_csv or str(hosp_dir / "patients.csv")
    admissions_csv = args.admissions_csv or str(hosp_dir / "admissions.csv")
    diagnoses_csv = args.diagnoses_csv or str(hosp_dir / "diagnoses_icd.csv")
    procedures_csv = args.procedures_csv or str(hosp_dir / "procedures_icd.csv")
    diagnoses_dict_csv = args.diagnoses_dict_csv or str(hosp_dir / "d_icd_diagnoses.csv")
    procedures_dict_csv = args.procedures_dict_csv or str(hosp_dir / "d_icd_procedures.csv")
    out_jsonl = args.out_jsonl or str(root / "processed" / "background.jsonl")
    out_stats = args.out_stats or str(root / "processed" / "background_stats.json")

    stats = build_visit_samples(
        notes_csv=notes_csv,
        out_jsonl=out_jsonl,
        out_stats=out_stats,
        patients_csv=patients_csv,
        admissions_csv=admissions_csv,
        diagnoses_csv=diagnoses_csv,
        procedures_csv=procedures_csv,
        diagnoses_dict_csv=diagnoses_dict_csv,
        procedures_dict_csv=procedures_dict_csv,
        keep_low_quality=not args.drop_low_quality,
        admission_age_csv=args.admission_age_csv,
    )

    print("Done.")
    print(json.dumps(_plain_stats(stats), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
