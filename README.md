# View-aware rehabilitation error assessment

Reproducible secondary analysis of REHAB26-ViewAngles for unknown-viewpoint,
single-camera rehabilitation assessment.

## Status

The analysis plan is frozen in `docs/analysis_plan.md` before confirmatory model
results are generated. The study uses the Zenodo record dated 2026-10-01
(DOI: 10.5281/zenodo.23018128, CC BY-NC 4.0).

## Data layout

- `data/downloads/`: immutable source archives and annotations
- `data/extracted/`: extracted MediaPipe arrays
- `results/`: generated tables, figures, and cached features
- `paper/`: manuscript and supplementary material

Source RGB, skeleton, and annotation files are not redistributed by this project.
Reproducers should obtain them directly from the cited Zenodo record and comply with
its CC BY-NC 4.0 terms.

## Reproducibility

Python 3.9 is used. Run commands from the project root:

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
python -m viewcal.audit
python -m viewcal.extract
python -m viewcal.experiment
python -m viewcal.evaluate
python -m viewcal.selective
python -m viewcal.sensitivity_experiment
python -m viewcal.robustness_experiment
python -m viewcal.sector_experiment
python -m viewcal.coupling_analysis
python -m viewcal.central_window_extract
python -m viewcal.central_window_experiment
python -m viewcal.statistics
python -m viewcal.stratified_metrics
python -m viewcal.publication_tables
python -m viewcal.figures
python -m viewcal.manifest
python -m unittest discover -s tests -v
```

The source-data hashes and analysis configuration are versioned in the project, and
generated tables retain fold, method, task, and participant identifiers needed to
trace reported summaries. The current code release is version `0.3.1`. Outer
evaluation is leave-one-participant-out. No camera view or repetition from the held-out
participant is used for fitting, feature selection, calibration, or abstention rules.

### Code availability and citation

- GitHub repository: https://github.com/dingsongtao82/viewpoint-rehabilitation-assessment
- GitHub release (v0.3.1): https://github.com/dingsongtao82/viewpoint-rehabilitation-assessment/releases/tag/v0.3.1
- Zenodo record: https://zenodo.org/records/25632169
- Version DOI (cite this version): https://doi.org/10.5281/zenodo.25632169
- Concept DOI (all versions): https://doi.org/10.5281/zenodo.25632168
- Publication date: 2026-12-25

### Temporal baseline extension

The shallow TCN extension uses a reusable project-level `.venv` and CPU PyTorch.
Create the environment once, then invoke its Python executable in later sessions:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_tcn_environment.ps1
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test*.py" -v
.\.venv\Scripts\python.exe -m viewcal.temporal_experiment --smoke
.\.venv\Scripts\python.exe -m viewcal.temporal_experiment
.\.venv\Scripts\python.exe -m viewcal.temporal_evaluate
```

The smoke run uses one outer participant, one exercise, and two epochs. It writes
only `temporal_smoke_*` files and cannot overwrite the full temporal outputs. The
verified full run uses fixed 50-epoch training, participant-held-out inner predictions
for Platt calibration and threshold selection, and final outer-participant testing.
All 150 planned original TCN fits completed. After adding the frozen reliability-gated
extension, all 45 tests, including strict gate-dependency, observation-alignment,
training-audit, participant/task-coverage, evaluator-CLI, publication-table,
sector-summary preservation, grouped-view, and PyTorch determinism tests, passed in
the locked project environment.

### Reliability-gated method extension

The post-plan method-development protocol was frozen in
`docs/temporal_method_addendum.md` before generating new results. It combines
synchronized-view embedding consistency, a residual view expert, and an
outer-training-OOF reliability gate. Run its isolated smoke test, full LOPO analysis,
and frozen unseen-sector stress test with:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m viewcal.reliability_experiment --smoke
.\.venv\Scripts\python.exe -m viewcal.reliability_experiment
.\.venv\Scripts\python.exe -m viewcal.reliability_evaluate
.\.venv\Scripts\python.exe -m viewcal.sector_experiment
.\.venv\Scripts\python.exe -m viewcal.reliability_experiment --sector
.\.venv\Scripts\python.exe -m viewcal.reliability_evaluate --sector
.\.venv\Scripts\python.exe -m viewcal.publication_tables
.\.venv\Scripts\python.exe -m viewcal.manifest
```

The three ablations are `Paired-view-TCN`, `Residual-view-TCN`, and
`Reliability-gated-TCN`. `table6_reliability_metrics.csv` is regenerated from
`reliability_metrics_person.csv` by `viewcal.publication_tables`; run the final manifest
only after both main and unseen-sector evaluations complete. Gate OOF is strictly
nested: each gate-validation
participant uses ordinary participant-held-out expert predictions, while every
other participant's gate-training row uses an expert trained with both that row's
participant and the gate-validation participant excluded. This requires 11 expert
fits per outer-participant/exercise combination (4 single-held, 6 pair-held, and
1 outer-final), or 165 fits for each full five-participant, three-exercise main or
unseen-sector experiment. All new outputs use `reliability_*` filenames and do not
overwrite the original temporal baselines.

The audited main run completed all 165 fits and covered 4,995 observations and 15
tasks. Reliability-gated-TCN reached participant-mean macro AP 0.5368 versus 0.5460
for Temporal-Fixed-2D, a difference of -0.0092 (hierarchical-bootstrap 95% interval
-0.0325 to 0.0156; 2/5 participants improved). Its gain over Paired-view-TCN was
0.0006 (95% interval -0.0029 to 0.0046). The frozen extension therefore did not
provide a performance improvement and is reported as a negative method-development
result.

The audited unknown-sector repetition also completed all 165 fits, covering 1,213
observations and 15 tasks. Reliability-gated-TCN reached macro AP 0.3712 versus 0.3946
for Fixed-2D, a difference of -0.0234 (95% interval -0.0676 to 0.0338; 1/5 participants
improved). Its gain over Paired-view-TCN was 0.0026 (95% interval -0.0020 to 0.0076).
Support attenuation reduced mean gate weight from 0.5024 in the main analysis to 0.1598
in the unseen sector, but did not establish reliable angular extrapolation.
