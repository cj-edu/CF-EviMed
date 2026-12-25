# Medication-specific evidence utilization

Reproduce Figure 3 of CF-EviMed on MIMIC-III using the trained factual
predictor and its learned admission-level shared sparse graph.

## Files

- `analyze.py`: load both best checkpoints, run the test-set evidence
  interventions, select the representative admission and extract
  medication-conditioned attention, and save the statistics.
- `plot.py`: validate the exported statistics and render the three panels.

## Run

Place this directory in `CF-EviMed/evaluation/`. From the project root,
install the project's requirements and Matplotlib:

```bash
pip install -r requirements.txt
pip install matplotlib
python evaluation/medication_specificity/analyze.py
python evaluation/medication_specificity/plot.py
```

Default inputs:

- `data/mimic3/`: processed visits, patient split, clinical embedding
  cache and DrugBank prototype cache (see the main project README).
- `outputs/mimic3/factual_s1203/best_stage1.pt`
- `outputs/mimic3/counterfactual_s1203/best_sparse.pt`

Use `--data-root`, `--factual-checkpoint`, `--sparse-checkpoint`,
`--output-dir` or `--device` for relocated files or a different visible
CUDA device index. Only trusted checkpoints and authorized data should be used.
The analysis resumes completed admissions from the output directory and
verifies the checkpoint hashes and experiment settings. Use a fresh
output directory to start over. No pre-existing progress file is required.

The default output directory is `outputs/mimic3/medication_specificity/`.
It contains the extracted attention, intervention records, summaries
and metadata. The plotter reads this directory by default and writes
`figures/medication_specificity.pdf` (also PNG, SVG and TIFF), the
plotted statistics and captions. If a custom analysis output directory
was used, pass it to `plot.py --result-dir`.

## Reported protocol

- Seed 1203, threshold 0.35; 2,223 MIMIC-III test admissions.
- Panel A: deterministic hash-based case selection among admissions
  with exactly 14 true-positive medications; all 14 medications and
  27 valid evidence nodes are extracted. The displayed rows are the
  union of each medication's Top-5 nodes plus aggregated other evidence.
- Panel B: one deterministic true-positive medication pair per eligible
  admission (2,217 admissions); K=5 for 2,216 admissions, and K=4 for
  one admission with five valid nodes so at least one remains.
- Panel C: strict Top-5 only (2,216 admissions, 4,432 target-medication
  observations). Compare own Top-5, the paired medication's Top-5, and
  random five-node deletion (20 replicates per target). Delete nodes and
  their incident edges from both graph layers without rerunning the gate.
  Average the two target results within each admission and use 2,000
  admission-level bootstrap replicates for the confidence intervals.

No model training is performed. These scripts intentionally enforce the
reported MIMIC-III cohort and case checks; they are not a generic evaluation
for other seeds or datasets. Do not publish clinical data, checkpoints,
or patient/admission-level analysis outputs with this source folder.
