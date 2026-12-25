# CF-EviMed

Counterfactual-guided learning of a shared sparse clinical evidence graph for
medication recommendation. This repository contains the main implementation:
data preparation, frozen clinical and DrugBank embeddings, factual prediction,
and counterfactual graph learning.

## Project structure

```text
CF-EviMed/
├── preprocessing/
│   ├── mimic3/
│   │   ├── extract_notes.py       # extract admission-time evidence
│   │   ├── note_utils.py          # section parsing and cleaning utilities
│   │   └── process_data.py        # structured data, labels, masks, splits
│   └── mimic4/
│       ├── extract_notes.py
│       ├── note_utils.py
│       └── process_data.py
├── embedding/
│   ├── cache_evidence.py          # six text views + individual D/P codes
│   └── cache_drugbank.py          # DrugBank name prototypes
├── src/
│   ├── config.py                 # shared data paths and factual training setup
│   ├── dataset.py                # aligned evidence and medication labels
│   ├── model.py                  # factual predictor and shared edge gate
│   ├── train_factual.py          # Stage 1: full graph training
│   └── train_counterfactual.py   # Stage 2: sparse graph learning
├── scripts/
│   ├── run_mimic3.sh
│   └── run_mimic4.sh
└── requirements.txt
```

## Environment

Use Python 3.10 or newer and a PyTorch/Transformers installation compatible with
Qwen3-Embedding-8B and the available CUDA hardware. GPU execution is recommended
for embedding generation and training.

```bash
pip install -r requirements.txt
```

The exact package versions of the original training environment have not been
recorded in this release; the dependency list is intentionally unpinned.
RDKit is used only for the additional molecular substructure mask emitted by
preprocessing. If not needed, run `process_data.py --skip-ddi-mask`; this
does not skip the adverse-DDI adjacency or change the core model inputs.

## Data preparation

Obtain MIMIC-III and MIMIC-IV through the applicable PhysioNet access process,
and obtain the DrugBank mapping resources used in preprocessing from the
authorized source (the label construction follows the FLAME-compatible
DrugBank mapping pipeline). The actual tables, patient text, derived patient
records, embeddings, external licensed mapping files, and checkpoints are not
distributed with this source package.

Place the uncompressed CSV files under the following directories:

```text
data/
├── mimic3/
│   ├── raw/
│   │   ├── NOTEEVENTS.csv
│   │   ├── PATIENTS.csv
│   │   ├── ADMISSIONS.csv
│   │   ├── DIAGNOSES_ICD.csv
│   │   ├── PROCEDURES_ICD.csv
│   │   ├── PRESCRIPTIONS.csv
│   │   ├── D_ICD_DIAGNOSES.csv
│   │   └── D_ICD_PROCEDURES.csv
│   └── mapping/
│       ├── ndc2db_all.csv
│       ├── drugbank_drugs_info.csv
│       ├── drugbank2name.csv
│       └── ddi_data_all.csv
└── mimic4/
    ├── raw/
    │   ├── hosp/
    │   │   ├── patients.csv
    │   │   ├── admissions.csv
    │   │   ├── diagnoses_icd.csv
    │   │   ├── procedures_icd.csv
    │   │   ├── prescriptions.csv
    │   │   ├── d_icd_diagnoses.csv
    │   │   └── d_icd_procedures.csv
    │   └── note/
    │       └── discharge.csv
    └── mapping/
        ├── ndc2db_all.csv
        ├── drugbank_drugs_info.csv
        ├── drugbank2name.csv
        └── ddi_data_all.csv
```

Mapping table columns required by the scripts:

| File | Required columns |
| --- | --- |
| ndc2db_all.csv | NDC, drugbank_id |
| drugbank_drugs_info.csv | drugbank_id, name, moldb_smiles |
| drugbank2name.csv | drugbank_id, drug_name |
| ddi_data_all.csv | drug1, drug2, type |

Use the same source dataset releases, mapping tables and preprocessing options
as the reported experiments to reproduce the original cohort. The optional
`--med0-aliases-csv` accepts a reviewed alias/DrugBank-ID mapping if used in the
original data preparation. Do not substitute patient identifiers or label
mappings across the two datasets.

## Run the main method

From the project root, run either complete pipeline:

```bash
bash scripts/run_mimic3.sh
bash scripts/run_mimic4.sh
```

To use a locally installed Qwen model, set `MODEL_NAME` to its directory:
 
```bash
MODEL_NAME=/path/to/Qwen3-Embedding-8B bash scripts/run_mimic3.sh
```

The shell scripts select a single visible GPU by default. To use several
visible GPUs for clinical embedding generation, set e.g. `EMBED_DEVICES=0,1`.
The Python scripts provide independent command-line options for source paths.
Use `CUDA_VISIBLE_DEVICES` to select physical training GPUs.

### 1. Preprocess the data

```bash
python preprocessing/mimic3/extract_notes.py
python preprocessing/mimic3/process_data.py
```

For MIMIC-IV replace `mimic3` by `mimic4` in both commands.

The scripts generate the following main files within the selected dataset:

- `processed/background.jsonl`: cleaned admission information.
- `processed/visits.jsonl`: aligned structured and textual evidence, medication labels, source-availability masks.
- `processed/split_patient.pkl`: disjoint train/validation/test patient partitions.
- `processed/med_idx2db.json`: medication-index-to-DrugBank mapping.
- `processed/ddi_A_final.pkl`: adverse drug–drug interaction adjacency.

Additional mapping and temporal metadata are retained by the original
preprocessing implementation; they are not model input features.

### 2. Generate the embedding caches

```bash
python embedding/cache_evidence.py --dataset mimic3
python embedding/cache_drugbank.py --dataset mimic3 --text_mode name
```

Use `--dataset mimic4` for MIMIC-IV. Both encoders default to the frozen
Qwen/Qwen3-Embedding-8B model. Both accept `--model_name` to specify the
actual encoder checkpoint. For the clinical cache, the six text roles and
individual diagnosis and procedure descriptions are encoded independently,
with exact entity order retained. The DrugBank cache encodes medication names
and is aligned by ID, not arbitrary matrix row order.

Generated files:
- `data/<dataset>/cache/clinical.dill`
- `data/<dataset>/cache/drugbank.dill`

The original standalone role-pooled and ICD-table caches are not required by
this model.

### 3. Train the factual predictor

```bash
python src/train_factual.py --dataset mimic3 --mode train
```

Uses the complete valid evidence graph with two evidence-interaction layers
and medication-conditioned retrieval. Model selection uses validation-set
patient-level Jaccard at the fixed threshold 0.35.

The selected checkpoint is saved to
`outputs/mimic3/factual_s1203/best_stage1.pt`.

### 4. Train the counterfactual graph

```bash
python src/train_counterfactual.py --dataset mimic3 --mode train
```

The default main setting (Experiment B) freezes the factual predictor and
learns one shared directed evidence graph per admission. It combines
representation preservation on factual-correct predictions, FP correction,
and an expected-L0 sparsity penalty. No medication label or query is passed
to the shared edge gate.

The selected feasible sparse checkpoint is saved to
`outputs/mimic3/counterfactual_s1203/best_sparse.pt`, when a feasible epoch
exists. The other checkpoints and logs are generated by the training script.

To train on MIMIC-IV, use `--dataset mimic4` in both stages. The two training
scripts use the same data-path function in `src/config.py`. A nonstandard
dataset directory containing `processed/` and `cache/` can be supplied via
`--root` in both stages. Stage 2 also accepts `--factual_checkpoint`.

## Main configuration

| Setting | Value |
| --- | ---: |
| Seed | 1203 |
| Medication threshold | 0.35 |
| Hidden dimension | 512 |
| Attention heads | 4 |
| Evidence interaction layers | 2 |
| Factual batch size | 64 |
| Factual epochs / patience | 100 / 10 |
| Counterfactual epochs | 200 |
| Gate rank | 32 |
| Hard-Concrete temperature | 0.33 |
| TP / TN representation weights | 0.6 / 0.4 |
| FP / FN correction weights | 1.0 / 0.0 |
| Sparsity coefficient | 0.5 |

See the preserved factual settings in `src/config.py` and counterfactual
settings in `src/train_counterfactual.py`. The original validation-based
checkpoint selection is preserved. This source distribution does not include
separate baseline, ablation, plotting, or interpretation-validation scripts.

## Packaging checks

The reorganized source was checked for Python syntax and shell syntax. Both
preprocessing pipelines were exercised using synthetic admissions, and both
cache schemas were checked against the dataset loader using mock embeddings.
The dataset-specific training paths and factual-checkpoint handoff were
verified. These checks do not substitute for full training with real MIMIC
data, the original DrugBank mappings, and the actual Qwen3-Embedding-8B model.
