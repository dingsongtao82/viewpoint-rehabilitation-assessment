# Supplementary material

## S1. Source data and version

The analysis used REHAB26-ViewAngles, Zenodo record 23018128, modified 2026-10-01. Dataset license: CC BY-NC 4.0.

- `Segmentation.csv` SHA-256: `2b431fca60d0f722f47cb5de5844e5ff26203d6881a1cae4991cf79deb40e1e3`
- `Error_types.csv` SHA-256: `62d5ad6239e24e33c418838d3b652c163b273839065589aae736010472d3d404`
- `joint_names.txt` SHA-256: `3ba8a3ffa729cd42091914f81f678edf1fd4959c26822bbeb49dd4e4d84e3e5c`
- `jointSequences-mediapipe.zip` MD5: `303ba8e1c236ee52dac7c0b8ac23789f`

The public annotation has 1,665 physical repetitions, whereas the associated preprint states 1,650. Analyses use the versioned public CSV. The annotation contains 832 correct and 833 incorrect repetitions; 34 repetitions have additional errors.

## S2. Independence and splits

A physical repetition is indexed by recording, nominal person orientation and repetition number. Its three synchronized camera observations remain attached. Outer evaluation holds out one complete participant. Inner selection, angle fitting, probability calibration, decision-threshold selection and selective-gate fitting use only outer-training participants.

The 4,995 camera observations are not interpreted as independent human-subject units. Participant-level results and paired differences are reported for all five outer folds.

## S3. Methods compared

- **Fixed-2D:** error-specific 2D kinematic features without viewpoint input.
- **Fixed-3D:** analogous view-independent features from monocular MediaPipe world landmarks.
- **Estimated-view-3D:** 2D kinematics conditioned on signed shoulder–hip orientation estimated from world landmarks.
- **Oracle-view:** 2D kinematics conditioned on nominal camera-relative view; an upper-bound mechanism test, not deployable inference.
- **Temporal-Fixed-2D:** a shallow residual TCN applied to 64-step trajectories of 20 frame-level 2D kinematic and visibility signals.
- **Temporal-Estimated-view-3D:** the same TCN with sine/cosine estimated-view terms and embedding-by-angle interactions.
- **Paired-view-TCN:** a fixed temporal head trained jointly with synchronized-view embedding consistency.
- **Residual-view-TCN:** the paired-view encoder plus an always-active viewpoint-conditioned residual logit correction.
- **Reliability-gated-TCN:** an outer-training-OOF logistic gate that mixes the fixed and residual expert probabilities with training-angle support attenuation.

The two original temporal methods and three reliability-gated ablations were added after
the prespecified primary analysis and are reported as an exploratory extension. They
do not redefine the primary Estimated-view-3D versus Fixed-2D comparison.
A participant-held-out ridge estimator from normalized 2D geometry and visibility is reported only as an orientation-estimation comparator. Its conditional classification variant was removed after an implementation audit identified inner-fold coupling.

The term “world landmark” follows the MediaPipe API. It does not imply calibrated room coordinates or independent motion-capture ground truth. All released unilateral arm-abduction and shoulder-extension repetitions are right-sided. Each task is one-versus-rest within its exercise: negatives include correct repetitions and repetitions annotated with another error, giving prevalence and a random-ranking AP baseline of approximately 0.10.

### S3.1 Error-specific anatomical feature map

| Error code | Candidate anatomical signals |
|---|---|
| `ERR_ARM_FORWARD` | wrist–shoulder displacement; right shoulder angle |
| `ERR_ELEVATED_SHOULDER` | shoulder-height difference; right shoulder angle; torso tilt |
| `ERR_HEAD_TO_SIDE` | head tilt; shoulder-height difference |
| `ERR_LOW_ABDUCTION` | right shoulder angle; vertical wrist–shoulder displacement |
| `ERR_BENT_ARM` | right elbow angle; wrist–shoulder displacement |
| `ERR_KNEES_INSIDE` | knee–ankle and knee–toe displacement; bilateral knee angles |
| `ERR_TORSO_TO_SIDE` | torso tilt; shoulder-height difference |
| `ERR_SHALLOW_SQUAT` | bilateral knee angles; hip drop |
| `ERR_KNEES_FORWARD` | knee–toe displacement; bilateral knee angles |
| `ERR_LIFTED_HEELS` | heel–toe displacement; hip drop |
| `ERR_TORSO_FORWARD` | torso tilt; torso length; hip drop |
| `ERR_TORSO_ROTATION` | shoulder-height difference; torso length; wrist–shoulder displacement |
| `ERR_ARM_TO_SIDE` | wrist–shoulder displacement; right shoulder angle |

Each signal contributes its 5th, 25th, 50th, 75th, and 95th percentiles, mean, standard deviation, and 90% range. Shared codes use the same map within each exercise. Conditional designs add sine and cosine of angle and both feature interactions, producing `3k+2` columns for `k` kinematic features.

### S3.2 Calibration and selective thresholds

Platt calibration and balanced-accuracy thresholds are fitted from outer-training participant-level out-of-fold predictions. For each target coverage, a gate threshold is learned from outer-training out-of-fold gate scores and frozen before application to the held-out participant. Reported coverage is the resulting test coverage, not a test-set quantile. The normalized partial AURC integrates risk over the actual coverage span induced by target thresholds from 0.60 to 1.00.

### S3.3 Exploratory temporal architecture

Each annotated segment was linearly resampled to 64 steps. The 20 input channels were bilateral elbow, shoulder and knee angles; head and torso tilt; shoulder-height difference; horizontal and vertical wrist-to-shoulder displacement; bilateral knee-to-toe and knee-to-ankle displacement; bilateral heel-to-toe displacement; hip drop; torso length; and minimum selected-landmark visibility. Non-finite frame values were interpolated within a segment before resampling; the final cache contained no non-finite values.

The TCN projected 20 inputs to 24 channels and used three residual blocks, each containing two kernel-5 convolutions with dilation 1, 2 or 4, ReLU and dropout 0.2. Global average pooling produced a repetition embedding. The fixed head used that embedding directly. The conditioned head used `[h, sin(theta), cos(theta), h*sin(theta), h*cos(theta)]`. The models had 18,053 and 18,303 trainable parameters, respectively.

For every outer participant and exercise, four participant-held-out inner models generated outer-training out-of-fold probabilities and one final model used all four outer-training participants. Training was fixed at 50 epochs without test-participant early stopping. Fold-specific standardization, Platt calibration and balanced-accuracy threshold selection used training participants only. All 150 planned fits completed; no final loss exceeded its initial loss.

### S3.4 Reliability-gated residual viewpoint architecture

The reliability extension retained the 24-channel encoder and added a fixed head and a
residual viewpoint head. The residual design was
`[h, sin(theta), cos(theta), h*sin(theta), h*cos(theta)]`; its logits were added to the
fixed logits. Training combined fixed-head and residual-head class-weighted binary
cross-entropy with synchronized-view embedding consistency weighted by 0.10 and mean
absolute residual-logit regularization weighted by 0.01. Consistency was the mean
squared deviation of L2-normalized embeddings from each physical repetition's
within-batch view centroid. Grouped batches kept all available synchronized views of a
physical repetition together. AdamW, learning rate 0.001, weight decay 0.0001,
batch size 64, fixed 50-epoch training and deterministic seed construction matched
the original temporal extension.

For each task, a class-balanced logistic gate used estimated-angle sine/cosine, angle
spread, temporal median minimum visibility, fixed and residual confidence, expert
disagreement and nearest-training-angle distance. The target indicated whether the
residual expert had lower observation-level log loss. For gate-validation participant
A, validation features came from the ordinary expert trained on the other three outer-
training participants. Each gate-training row for participant B came from a pair-held-
out expert trained on the two participants other than A and B. Consequently, each
outer-participant/exercise combination required four single-held fits, six pair-held
fits and one outer-final fit. The learned residual weight was multiplied by
`exp[-(d/15 degrees)^2]`. Calibration and balanced-accuracy thresholds were fitted from
strictly nested gate-OOF mixtures. Architecture, loss weights, gate features and support
attenuation were frozen before model results were generated.

### S3.5 Reliability-extension audit and main result

All 165 planned expert fits completed: 60 single-held, 90 pair-held and 15 outer-final
models. Each model had 18,428 trainable parameters. Mean total loss decreased from
2.505 to 0.358, with no final loss above its initial value. The prediction table
contained 74,925 participant-held-out task-method rows covering 4,995 observations,
15 tasks and three ablations without duplicate keys or non-finite values. The training
audit verified all participant-exclusion dependencies and unique seeds.

Participant-mean macro average precision was 0.536 for Paired-view-TCN, 0.533 for
Residual-view-TCN and 0.537 for Reliability-gated-TCN. Reliability-gated-TCN remained
0.009 below Temporal-Fixed-2D (95% hierarchical-bootstrap interval -0.033 to 0.016;
two of five participants improved; exact sign-test p=1.000). Its gain over Paired-view-
TCN was 0.0006 (95% interval -0.0029 to 0.0046; three of five improved; p=1.000).
No task comparison survived BH-FDR correction. The mean residual gate weight was 0.502;
non-degenerate routing therefore did not translate into a meaningful aggregate gain.

The frozen unknown-sector repetition completed a second audited set of 165 expert fits
and covered 1,213 observations and 15 tasks. Reliability-gated-TCN reached macro average
precision 0.371 versus 0.395 for Fixed-2D, a difference of -0.023 (95% hierarchical-
bootstrap interval -0.068 to 0.034; one of five participants improved; exact sign-test
p=0.375). It exceeded Estimated-view-3D by 0.006 (95% interval -0.051 to 0.074) and
Paired-view-TCN by 0.0026 (95% interval -0.0020 to 0.0076). No Reliability-gated-TCN
versus Fixed-2D task comparison survived BH-FDR correction. Mean support distance was 20.35° and support attenuation reduced the
mean residual gate weight to 0.160, without producing reliable extrapolation.

## S4. Machine-readable tables

- `metrics_person.csv`: participant-level aggregate metrics.
- `metrics_person_task.csv`: participant × error-task metrics.
- `orientation_metrics_person.csv`: participant-level angle error.
- `outer_predictions.csv`: all outer-fold probabilities, thresholds and gate scores.
- `risk_coverage.csv`: task- and participant-specific selective risk.
- `selective_gate_summary.csv`: gate comparison at 80% coverage.
- `task_gain_summary.csv`: error-specific paired gains.
- `sensitivity_intended_only_predictions.csv`: complete intended-label-only retraining predictions.
- `sensitivity_intended_only.csv`: intended-label-only participant metrics.
- `robustness_predictions.csv`: complete predictions for extreme-view, visibility, and correct-versus-error retraining.
- `robustness_gain_summary.csv`: hierarchical intervals for all robustness conditions.
- `central_window_predictions.csv`: complete central-50%-window retraining predictions.
- `sector_metrics.csv`: post hoc unseen-view-sector stress test.
- `torso_rotation_coupling_*.csv`: physical- and participant-level action–orientation coupling diagnostics.
- `metrics_exercise*.csv`, `metrics_camera*.csv`, and `metrics_view_angle*.csv`: descriptive exercise-, camera-, and nominal-view-stratified metrics.
- `selective_aurc_person.csv`: participant-level normalized partial AURC over frozen thresholds.
- `tuning.csv`: selected hyperparameters and feature dimensions by outer fold and task.
- `temporal_predictions.csv`: all outer-fold TCN probabilities and frozen task thresholds.
- `temporal_training_audit.csv`: seed, loss, parameter count, duration and sample counts for all 150 TCN fits.
- `temporal_metrics_person.csv` and `temporal_metrics_person_task.csv`: participant-level temporal metrics and matched static comparators.
- `temporal_comparison_summary.csv`: three participant-paired temporal and static comparisons with hierarchical intervals.
- `temporal_task_gain_summary.csv`: conditioned-versus-fixed temporal task differences and BH-FDR results.
- `reliability_predictions.csv`: outer-fold fixed, residual and reliability-gated probabilities, gate weights and support distances.
- `reliability_training_audit.csv`: loss, participant-exclusion dependency and sample-count records for all reliability expert fits.
- `reliability_metrics_person.csv` and `reliability_metrics_person_task.csv`: participant-level reliability-extension metrics.
- `reliability_comparison_summary.csv` and `reliability_task_gain_summary.csv`: frozen main comparisons, hierarchical intervals and task-level FDR results.
- `table6_reliability_metrics.csv`: machine-readable participant-mean and standard-deviation values reported in Table 6.
- `sector_predictions.csv`: 24,260 observation-level static unknown-sector task-method probabilities covering 1,213 observations; recomputed participant-task AP matched all 300 existing summary rows.
- `reliability_sector_*.csv`: frozen unknown-sector reliability predictions, training audit and matched comparison summaries.

Each main figure has a companion `figure*.csv` table. Public supplementary tables replace the source dataset's participant labels with fixed aliases P1–P5; this relabeling does not alter observations, grouping, or results.

## S5. Statistical analysis

The primary effect is the paired participant-level difference in macro average precision between Estimated-view-3D and Fixed-2D. The final 95% interval uses 2,000 hierarchical bootstrap replicates: five participants are sampled with replacement, then physical repetitions are sampled with replacement within each selected participant, retaining all synchronized camera observations. Seed: 20261225.

The exact two-sided sign-test p-value is 0.0625 for five positive non-zero differences. This is the minimum attainable with five pairs and is not interpreted as evidence of no effect; effect magnitude, uncertainty and replication across participants are emphasized.

The post-plan temporal extension used the same participant-first macro-AP outcome,
2,000-replicate hierarchical bootstrap and exact sign test. Three paired comparisons
were reported: Temporal-Estimated-view-3D versus Temporal-Fixed-2D,
Temporal-Fixed-2D versus Fixed-2D, and Temporal-Estimated-view-3D versus
Estimated-view-3D. BH-FDR correction across 15 tasks was applied only to the first,
within-temporal comparison. These analyses are exploratory.

The frozen reliability extension used the same participant-first outcome, hierarchical
bootstrap and exact sign test. Main comparisons were Reliability-gated-TCN versus
Temporal-Fixed-2D, Paired-view-TCN versus Temporal-Fixed-2D, Residual-view-TCN versus
Paired-view-TCN, and Reliability-gated-TCN versus Paired-view-TCN. BH-FDR across 15
tasks was applied to Reliability-gated-TCN versus Temporal-Fixed-2D. The unknown-sector
analysis compared Reliability-gated-TCN with Fixed-2D and Estimated-view-3D and
compared Residual-view-TCN and Reliability-gated-TCN with Paired-view-TCN. Its BH-FDR
correction across 15 tasks was limited to Reliability-gated-TCN versus Fixed-2D. These
analyses are post-plan and exploratory.

## S6. Analysis changes

All post-plan implementation corrections and the post hoc sector test are documented in `docs/analysis_deviations.md`. Superseded exploratory outputs are not used in the manuscript.
