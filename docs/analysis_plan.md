# Locked analysis plan

Version 0.1, frozen before confirmatory error-detection experiments.
Date: 2026-12-25.

## Research question

Can a single-camera rehabilitation assessment system estimate its viewing angle,
use that estimate to condition error-specific decision boundaries, and abstain on
view–error combinations that are unlikely to be reliable?

This is a methodological feasibility study using recordings from five volunteers. It does not
claim clinical effectiveness, diagnostic validity, or replacement of a therapist.

## Data and unit of analysis

The study uses REHAB26-ViewAngles, Zenodo record 23018128, modified 2026-10-01.
The current `Segmentation.csv` has 1,665 physical repetitions (832 correct, 833
incorrect), although the source paper reports 1,650. Each physical repetition was
captured by three synchronized cameras, producing 4,995 camera observations.

The physical repetition is the clustered observational unit. Camera observations
of the same repetition never cross a train/test boundary. The participant is the
independent generalization unit. All fitting and model selection use only training
participants in outer leave-one-participant-out (LOPO) evaluation.

Primary labels include the intended error and all annotated additional errors.
A sensitivity analysis excludes repetitions with any additional error.

## Outcomes

1. Viewing-angle estimation: absolute error in degrees (primary: median absolute
   error; secondary: MAE, 90th percentile, and fraction within 10 and 15 degrees).
2. Error detection: macro average precision across the 15 error codes, with
   balanced accuracy, macro F1, AUROC, sensitivity, and specificity secondary.
3. Selective prediction: risk (1 - balanced accuracy) at 100%, 90%, 80%, 70%,
   and 60% coverage; area under the risk–coverage curve (AURC).
4. Calibration: Brier score, log loss, expected calibration error, and calibration
   slope/intercept, always from held-out outer-fold predictions.

All aggregate metrics are first computed per held-out participant and then
summarized across the five participants. Pooled observation-level metrics are
reported only as descriptive supplements.

## Methods compared

- `Fixed`: error-specific scalar kinematic feature with a view-independent
  decision function.
- `Oracle-view`: the same feature with known nominal viewing angle. This is an
  upper-bound mechanism test, not a deployable method.
- `Estimated-view-3D`: conditional decision using an untrained shoulder–hip
  world-landmark orientation estimate from the current monocular sequence.
- `Estimated-view-2D`: conditional decision using an angle estimator fitted from
  normalized 2D geometry and visibility on training participants only.
- `View-aware selective`: estimated-view prediction plus a cross-fitted
  diagnosticity model; low-diagnosticity decisions are withheld.

## Validation and leakage control

Outer folds hold out one participant. Within each outer training set, grouped
inner validation selects regularization, feature sign, angle bandwidth, probability
calibration, and selective thresholds. Group keys contain participant, exercise,
nominal orientation, and repetition number. Synchronized views are therefore kept
together.

No test-participant values determine normalization constants, angle bins, feature
selection, thresholds, calibration, or rejection rules. Metrics are calculated
from one concatenated set of outer-fold predictions. Random seeds are fixed and
stored, although deterministic models are preferred.

## Statistical inference

Uncertainty is estimated with a hierarchical cluster bootstrap: participants are
resampled first and physical repetitions second; all synchronized views for a
sampled repetition remain together. We report 95% percentile intervals and paired
method differences. Because only five participants exist, participant-level
permutation results are interpreted cautiously and exact p-values cannot be small.
Effect sizes and interval estimates take priority over null-hypothesis tests.

The 15 error-specific comparisons use Benjamini–Hochberg false-discovery-rate
control at 0.05. The pre-specified primary comparison is Estimated-view-3D versus
Fixed for macro average precision. Oracle-view is excluded from superiority claims.

## Robustness analyses

- Intended labels only versus intended plus additional labels.
- Correct versus each error, and one-error-versus-rest.
- 2D-only versus world-landmark angle estimation.
- Excluding |view angle| >= 80 degrees, where front/back ambiguity is unstable.
- Per-exercise, per-error, per-angle, per-camera, and per-participant results.
- Frame median versus central-motion-window aggregation.
- Visibility filtering and no visibility filtering.
- Known nominal angle versus estimated angle to separate diagnostic potential from
  orientation-estimation error.

## Go/no-go criteria for the intended manuscript claim

The full self-diagnosis claim is retained only if all conditions hold:

1. Estimated-view-3D median absolute angle error is <= 10 degrees in outer LOPO
   predictions and at least 80% of observations are within 15 degrees.
2. Estimated-view-3D improves participant-averaged macro average precision over
   Fixed, with a positive paired bootstrap interval or a consistent improvement in
   at least four of five held-out participants and a practically meaningful mean
   gain of at least 0.03.
3. At 80% coverage, the selective method reduces risk by at least 20% relative to
   non-selective Estimated-view-3D without concentrating abstention in one person.
4. No result depends on treating synchronized views as independent observations.

If criterion 1 fails, the manuscript becomes an oracle-view diagnostic benchmark.
If criterion 2 fails but criterion 3 holds, the claim is limited to reliability
triage rather than threshold calibration. If both fail, the study is reported as
a negative benchmark or the manuscript is not submitted.

## Figures

1. Held-out viewing-angle error by true angle and participant: small multiples,
   median and 95% clustered intervals.
2. Error-type by viewing-angle heatmap: sequential blue scale, numeric labels for
   accessible static reading.
3. Risk–coverage curves: fixed method identities and direct endpoint labels.
4. Reliability diagrams as exercise-level small multiples.
5. Participant-level paired method differences as a dot/interval plot.

Static figures use a color-vision-deficiency-checked palette. No rainbow maps or
dual axes are used. Each figure has a companion numeric CSV.
