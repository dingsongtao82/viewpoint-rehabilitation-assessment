# Estimated viewpoint conditioning for monocular rehabilitation error assessment: a participant-disjoint feasibility study

**Songtao Ding¹, Xichen Yan²**

¹ School of Computer Engineering, Nanjing Institute of Technology, Nanjing 211167, Jiangsu, China

² General Party Branch of the Surgical System, Jiangsu Province Hospital, Nanjing 210029, Jiangsu, China

*Corresponding author: Songtao Ding, dingst@njit.edu.cn.*

## Abstract

**Objective:** To test whether estimated camera-relative torso view improves
error-specific monocular rehabilitation assessment and supports abstention from
unreliable feedback.

**Methods:** We analyzed REHAB26-ViewAngles using 1,665 physical repetitions from
five volunteers, three exercises, and three synchronized cameras (4,995 observations).
Fifteen error tasks underwent outer leave-one-participant-out validation. Model
selection, calibration, and decision and rejection thresholds used training
participants only; synchronized views remained together. We compared fixed,
estimated-view-conditioned, and nominal-view-oracle detectors. Post-plan experiments
evaluated shallow TCNs and strictly nested residual-view reliability gating.

**Results:** Median absolute view error was 5.34°, with 93.00% of
estimates within 15°. Macro average precision was 0.491 for Fixed-2D, 0.432 for
Fixed-3D, 0.557 for Estimated-view-3D, and 0.586 for Oracle-view.
Estimated-view-3D improved over Fixed-2D by 0.066 (hierarchical cluster-bootstrap 95%
interval 0.042–0.085), with positive differences in all five participants (exact
sign-test p=0.0625). Temporal-Fixed-2D reached 0.546, whereas temporal view
conditioning reached 0.513 and reliability gating reached 0.537. No task-specific
comparison survived Benjamini–Hochberg correction. At a nominal 80% coverage target,
confidence-based rejection reduced risk by 13.51%, below the prespecified 20% criterion. Estimated-view
conditioning also underperformed in a post hoc unseen-sector test (0.365 versus
0.395); reliability gating reached 0.371 versus 0.395 for Fixed-2D.

**Conclusion:** Estimated-view conditioning improved the prespecified static,
in-distribution comparison, but neither direct temporal conditioning nor gated residuals
improved the exploratory fixed TCN. Selective prediction missed its target and unseen-
sector performance worsened. These results establish methodological feasibility, not
clinical validity or arbitrary-view reliability.

**Keywords:** rehabilitation exercise; human pose estimation; camera viewpoint;
selective prediction; calibration; reliability; monocular vision

## 1. Introduction

Camera-based home rehabilitation systems commonly infer exercise quality from a
single RGB stream. Their feedback depends on estimated joint positions and angles,
but those measurements change with camera–person orientation through projection,
self-occlusion, and monocular depth ambiguity. A fixed decision threshold can
therefore treat viewpoint error as movement error, or conceal a clinically relevant
movement deviation.

REHAB26-ViewAngles provides synchronized observations of correct and intentionally
incorrect exercise repetitions over a dense set of nominal viewing angles [2,9]. Its
original analysis showed that the best monocular 2D viewpoint improved aggregate
feature separability by 16.9% relative to a frontal view, and that performance often
deteriorated beyond a 10–15 degree displacement from the preferred angle. That study
optimized camera placement. It did not establish whether a deployed single-camera
system can identify its current view, determine which error judgments remain
reliable, and abstain when evidence is insufficient.

We frame this gap as selective measurement rather than generic action recognition.
A useful system should answer three questions: what is the current camera–person
viewing angle; how should that angle alter an error-specific decision; and when
should feedback be withheld? We test these questions with interpretable skeletal
features and strict participant-disjoint validation. The study is a methodological
feasibility analysis in five volunteers, not a clinical validation.

Our contributions are: (1) a leakage-controlled benchmark at the level of physical
repetitions and participants; (2) separate evaluation of 2D and monocular world-
landmark orientation estimators; (3) error-specific conditional detectors compared
with view-independent 2D and world-landmark baselines and a nominal-view oracle; and
(4) selective risk–coverage analysis with rejection thresholds learned from training
participants only. The prespecified criteria determine whether these components
support the broader self-diagnosis claim.

### 1.1 Related work and contribution boundary

Viewpoint dependence in rehabilitation assessment is established rather than new.
VI-Net learned a view-invariant representation for movement-quality assessment [1],
and the REHAB26 study quantified how camera placement changes error-feature
separability [2]. The later ClinCards preprint evaluated specific rehabilitation-
error classification under participant-held-out and cross-view protocols on
REHAB26 [3]. Monocular body orientation estimation has also been studied directly
from RGB in MEBOW [4], while the 3DPCNet preprint predicts a global rotation to
canonicalize monocular 3D poses [5].
Accordingly, this study does not claim the first unknown-view assessment, orientation
estimator or cross-view rehabilitation classifier. The post-plan reliability extension
also does not claim synchronized-view consistency, residual viewpoint correction or
expert routing as individually new; its contribution is their strictly participant-
nested evaluation, fixed-expert fallback and documented negative result in
rehabilitation error assessment.

Reject-option classification predates modern deep learning [6], and selective
networks [7] and post hoc confidence calibration [8] provide general tools for
withholding uncertain decisions. Our narrower question is whether an estimated
camera-relative torso view adds error-specific value under synchronized-repetition
and participant-disjoint validation, and whether a view-aware acceptance score improves risk at matched
coverage. The contribution is this combination and its failure analysis, not a new
general calibration or selective-classification algorithm.

## 2. Materials and methods

### 2.1 Study design and reporting scope

This secondary analysis used a locked analysis plan written before confirmatory
error-detection results were generated. No new participants were recruited. The
analysis concerns technical discrimination of annotated movement errors in
volunteers and does not establish clinical efficacy, safety, or equivalence to
assessment by a physiotherapist.

### 2.2 Dataset and version

We used REHAB26-ViewAngles (Zenodo record 23018128; CC BY-NC 4.0) [9], modified on
2026-10-01. Five volunteers performed arm abduction, squat, and shoulder extension
at 11 nominal person orientations. Three synchronized cameras yielded relative
viewing angles from -90 to +90 degrees. MediaPipe Pose 0.10.20 Full-model outputs
(BlazePose architecture [10]) were provided as unfiltered 2D coordinates, monocular
world landmarks, and landmark visibility.

The downloaded `Segmentation.csv` contained 1,665 physical repetitions (832 correct,
833 incorrect), 15 more than the 1,650 stated in the associated manuscript. We used
the public annotations as the versioned source of truth and report their SHA-256
hash in the supplement. Thirty-four repetitions had one or more additional observed
errors. The primary multi-label analysis included intended and additional labels; a
sensitivity analysis retained intended errors only.

### 2.3 Unit of analysis and leakage control

A physical repetition, not a frame or camera observation, was the clustered
observational unit. The synchronized camera observations inherited the same
repetition identifier. The outer evaluation held out one participant at a time;
consequently, every repetition and every camera observation from the held-out
participant remained outside model fitting, hyperparameter selection, probability
calibration, decision-threshold selection, and selective-gate fitting. Inner
validation also held out complete participants. This design prevents the same
movement trajectory from entering both training and evaluation through different
synchronized cameras.

### 2.4 Skeletal features

The error detector used only monocular 2D MediaPipe outputs. Coordinates were
normalized by torso length where scale was relevant. For each repetition we
summarized interpretable trajectories including elbow, shoulder and knee angles;
head and torso tilt; shoulder-height difference; wrist-to-shoulder displacement;
knee-to-toe and knee-to-ankle displacement; heel-to-toe displacement; squat depth;
and landmark visibility. Each trajectory was represented by its 5th, 25th, 50th,
75th and 95th percentiles, mean, standard deviation and 90% range. Error-specific
feature sets were defined from the anatomical measurements associated with each
annotation rather than selected on the held-out participant.

Shoulder height was represented as the vertical shoulder difference divided by
torso length. We did not summarize raw line angles because their wraparound at
-180/+180 degrees can create artificial ranges.

### 2.5 Camera-relative viewpoint estimation

The primary estimator used each frame's left-to-right shoulder and hip vectors in
MediaPipe world-landmark space. Their mean lateral vector defined a signed axial
torso orientation through `atan2`, mapped to [-180°, 180°); the repetition estimate
was the frame median. Angular errors and temporal spread used the shortest circular
difference. This quantity is an estimated camera-relative torso orientation generated
by a monocular body model. It is not a calibrated room coordinate or motion-capture
measurement.

A 2D-only orientation comparator used normalized shoulder and hip widths, axis
components, left-right visibility differences and minimum paired visibility. Ridge
regression mapped repetition summaries to nominal camera-relative viewpoint, with
regularization selected in participant-held-out inner folds. This estimator was
reported only for orientation estimation after an implementation audit identified
coupling between angle fitting and classifier validation in its conditional detector.
The nominal camera/person geometry supplied the discrete evaluation label and the
oracle condition. It did not provide continuous frame-level yaw ground truth.

### 2.6 Error-specific conditional detection

Each of the 15 error codes defined a one-versus-rest task within its exercise. The
positive class contained repetitions annotated with that error. The negative class
contained both correct repetitions and repetitions annotated with other errors from
the same exercise; task prevalence was therefore approximately 0.10, which is also
the random-ranking average-precision baseline. All unilateral exercise variants in
the released annotations were right-sided.

Class-weighted logistic regression used error-specific kinematic summaries. We
compared: (1) `Fixed-2D`, using view-independent 2D kinematics; (2) `Fixed-3D`, using
view-independent monocular world-landmark kinematics; (3) `Estimated-view-3D`, using
2D kinematics conditioned on the signed world-landmark torso estimate; and (4)
`Oracle-view`, using 2D kinematics conditioned on nominal camera-relative view. The
conditional design comprised the kinematic features, sine and cosine of angle, and
each feature's interaction with sine and cosine. Thus, k selected features produced
3k+2 design columns. This bounded design replaced a post-plan correlated polynomial
parameterization before final results were generated. Regularization was selected by
participant-held-out inner validation using average precision.

Probabilities were calibrated by Platt scaling fitted to participant-level
out-of-fold predictions from the outer training set. A task-specific threshold that
maximized balanced accuracy was likewise selected only from calibrated outer-
training out-of-fold predictions. The outer test participant did not influence
calibration or threshold selection.

### 2.7 Selective prediction

We compared four acceptance scores: calibrated distance from the task-specific
decision threshold (`confidence`); world-landmark angle spread and minimum 2D
visibility (`quality`); sine/cosine angle basis and angle spread (`view`); and their
combination (`combined`). Quality, view and combined gates were logistic regressions
trained to predict whether an outer-training out-of-fold decision was correct. For
each target coverage (100%, 90%, 80%, 70%, and 60%), a score threshold was estimated
from outer-training out-of-fold gate scores and frozen before application to the
held-out participant. We report resulting actual coverage rather than selecting a
fixed fraction of test observations. Risk was one minus balanced accuracy. A
normalized partial AURC was calculated by trapezoidal integration over the actual
coverage span induced by these five thresholds; it is not a continuous 0-to-1 AURC.
The prespecified criterion required at least a 20% relative risk reduction at the 80%
target, improvement in at least four of five held-out participants, and no
concentration of abstention in one participant.

### 2.8 Post hoc unseen-view-sector stress test

To test extrapolation rather than interpolation, we added a post hoc stress test
after the primary analysis. Error detectors were trained only on
outer-training participants' observations with absolute nominal views no greater
than 45 degrees. Evaluation used only the held-out participant's observations at
absolute nominal views of at least 60 degrees. The fixed, nominal-view oracle and
world-landmark estimated-view conditions used the same nested model selection,
calibration and threshold procedures as the primary experiment. This analysis asks
whether providing viewpoint information permits extrapolation beyond the angular
support observed during training.

### 2.9 Exploratory temporal baseline extension

After completing the prespecified primary analysis, we added two post-plan shallow
residual temporal convolutional networks (TCNs). Each annotated segment was resampled
to 64 steps and represented by 20 frame-level 2D kinematic and visibility signals
matching the Fixed-2D feature family. A separate multi-output network was fitted for
each exercise, with five error heads retaining the same one-versus-rest task
definitions. The network used a 24-channel input projection followed by three residual
blocks with kernel size 5, dilations 1, 2 and 4, ReLU activation, 0.2 dropout and global
average pooling. Temporal-Fixed-2D classified the pooled embedding directly.
Temporal-Estimated-view-3D concatenated the embedding, sine and cosine of estimated
view, and both embedding-by-angle interactions.

Training used AdamW, a learning rate of 0.001, weight decay of 0.0001, class-weighted
binary cross-entropy, batches of 64 and a fixed 50 epochs. Each outer fold used four
participant-held-out inner networks to generate training out-of-fold probabilities,
followed by one final network fitted to all outer-training participants. Signal
standardization was estimated separately within each training fold. Platt calibration
and balanced-accuracy thresholds were learned from the inner out-of-fold predictions
and frozen before outer testing. Thus, neither epoch selection, standardization,
calibration nor thresholding used the held-out participant.

### 2.10 Exploratory reliability-gated residual viewpoint extension

Because direct temporal view conditioning underperformed Temporal-Fixed-2D, we froze
a post-plan method-development protocol before training a new model. A shared TCN
encoder and fixed prediction head were augmented with synchronized-view embedding
consistency and a residual viewpoint head. The residual head used
`[h, sin(theta), cos(theta), h*sin(theta), h*cos(theta)]` and added its output to the
fixed logits. Training minimized class-weighted binary cross-entropy for both heads,
plus 0.10 times within-repetition normalized-embedding consistency and 0.01 times the
mean absolute residual logit. Batches kept synchronized views of each physical
repetition together. AdamW, learning rate, weight decay, batch size, 50 fixed epochs
and deterministic seed construction matched the original temporal extension.

A task-specific class-balanced logistic gate estimated whether the residual expert
would have lower observation-level log loss than the fixed expert. This binary target
used the experts' uncalibrated output probabilities after class-weighted training, but
computed ordinary per-observation log loss without class weights; it did not optimize
task-level average precision. Features comprised estimated-angle sine and cosine, angle spread, temporal median minimum visibility,
both expert confidences, expert disagreement and distance to the nearest estimated
training angle. Gate OOF predictions were strictly participant-nested: for a gate-
validation participant A, validation features came from the expert excluding A, while
each gate-training participant's features came from an expert excluding both A and
that participant. Residual weights were attenuated by `exp[-(d/15 degrees)^2]` and
mixed with fixed probabilities. Platt calibration and decision thresholds were learned
from these gate-OOF mixtures. The final gate used only outer-training OOF rows before
application to the held-out participant. We compared Paired-view-TCN, Residual-view-
TCN and Reliability-gated-TCN and repeated the frozen unknown-sector stress test.

### 2.11 Validation outcomes and statistical analysis

The primary detection outcome was participant-level macro average precision across
15 error tasks. Secondary outcomes were balanced accuracy, macro F1, AUROC, Brier
score, log loss and expected calibration error. Viewpoint outcomes were median and
mean absolute error, 90th and 95th percentiles, proportions within 10 and 15 degrees,
and the proportion with at least a 90-degree error.

We report each outer fold and participant-level paired differences. A hierarchical
cluster bootstrap with 2,000 replicates and seed 20261225 first resampled five
participants with replacement and then resampled physical repetitions within each
selected participant; all three synchronized camera observations remained attached
to the sampled repetition. This procedure estimated a 95% interval for the mean
paired macro-average-precision difference. Because only five participants
were available, the two-sided exact sign test has a minimum attainable p-value of
0.0625 when all five differences share a direction; effect sizes and intervals were
therefore primary. A sensitivity analysis removed repetitions with additional error
annotations. For the reliability extension, the frozen participant-level comparisons
were Reliability-gated-TCN versus Temporal-Fixed-2D, Paired-view-TCN versus Temporal-
Fixed-2D, Residual-view-TCN versus Paired-view-TCN, and Reliability-gated-TCN versus
Paired-view-TCN. The same participant-first bootstrap and exact sign test were used;
BH-FDR across 15 tasks was applied to Reliability-gated-TCN versus Temporal-Fixed-2D.
The unknown-sector extension compared Reliability-gated-TCN with Fixed-2D and
Estimated-view-3D and compared both residual variants with Paired-view-TCN. Its BH-FDR
correction across 15 tasks was limited to Reliability-gated-TCN versus Fixed-2D. These
post-plan comparisons remained exploratory. All code-generated figures have companion
CSV files.

## 3. Results

### 3.1 Data integrity

All 90 provided skeleton arrays were readable, and no annotated segment exceeded
its corresponding sequence length. The final annotation file contained 1,665
physical repetitions and 4,995 synchronized camera observations. Thirty-four
repetitions contained additional error annotations. Feature extraction produced
4,995 rows and 422 columns without missing values.

**Table 1. Dataset composition.**

| Exercise | Participants | Physical repetitions | Correct | Incorrect | Camera observations |
|---|---:|---:|---:|---:|---:|
| Arm abduction | 5 | 556 | 278 | 278 | 1,668 |
| Squat | 5 | 554 | 276 | 278 | 1,662 |
| Shoulder extension | 5 | 555 | 278 | 277 | 1,665 |
| **Total** | **5** | **1,665** | **832** | **833** | **4,995** |

### 3.2 Camera-relative viewpoint estimation

The signed world-landmark estimator achieved a participant-mean median absolute
error of 5.34° and a participant-mean within-15° fraction of 93.00%. Pooled across
4,995 camera observations, the corresponding descriptive values were 5.28° and
92.95%; pooled mean absolute error was 6.44°, and the 90th and 95th percentiles were
13.47° and 16.47°. Overall, 79.92% of pooled observations were within 10°, and none
had an error of at least 90° (Figure 1).

The participant-held-out 2D estimator was less accurate: mean and median absolute
errors were 18.81° and 14.51°, 51.45% were within 15°, and the 95th percentile was
51.45°. The 3D result indicates that the monocular world-landmark prior carried a
strong nominal-view signal, without making it an independently measured orientation.

### 3.3 Primary error-detection comparison

Participant-mean macro average precision was 0.491 for Fixed-2D, 0.432 for
Fixed-3D, 0.557 for Estimated-view-3D, and 0.586 for Oracle-view (Table 2). Mean
balanced accuracy was 0.710, 0.696, 0.735, and 0.748, respectively. Corresponding
mean Brier scores were 0.084, 0.085, 0.081, and 0.079. Fixed-3D underperformed
Fixed-2D, indicating that the conditional model's gain was not reproduced by simply
substituting monocular world-landmark kinematics.

**Table 2. Participant-level performance, mean (SD) across five outer folds.**

| Method | Macro AP | Balanced accuracy | Sensitivity | Specificity | AUROC | Brier | Calibrated ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fixed-2D | 0.491 (0.074) | 0.710 (0.054) | 0.697 (0.078) | 0.723 (0.074) | 0.824 (0.042) | 0.084 (0.015) | 0.076 (0.017) |
| Fixed-3D | 0.432 (0.034) | 0.696 (0.045) | 0.684 (0.080) | 0.707 (0.053) | 0.805 (0.035) | 0.085 (0.009) | 0.071 (0.012) |
| Estimated-view-3D | 0.557 (0.066) | 0.735 (0.042) | 0.735 (0.061) | 0.734 (0.045) | 0.853 (0.040) | 0.081 (0.015) | 0.079 (0.017) |
| Oracle-view | 0.586 (0.084) | 0.748 (0.048) | 0.742 (0.074) | 0.754 (0.042) | 0.862 (0.043) | 0.079 (0.015) | 0.077 (0.014) |

Complete F1, log-loss, raw-ECE, calibration-intercept, and calibration-slope columns are provided in `table2_main_metrics.csv`.

Estimated-view-3D improved macro average precision over Fixed-2D by 0.066 across
participants (hierarchical cluster-bootstrap 95% interval 0.042–0.085). Every held-out
participant improved; paired gains ranged from 0.029 to 0.090 (Figure 5). The exact
two-sided sign-test p-value was 0.0625, the minimum attainable with five non-zero
paired differences. Excluding all 34 repetitions with additional errors before
retraining yielded a similar gain of 0.071 (95% interval 0.048–0.095).

### 3.4 Error-specific heterogeneity

The aggregate benefit concealed substantial heterogeneity (Figure 2; Table 3). The
largest mean gains were for arm positioned too far forward (+0.396), insufficient arm
abduction (+0.226), and arm moving to the side during shoulder extension (+0.172).
Mean differences were negative for shoulder elevation during arm abduction
(-0.0004), bent arm during shoulder extension (-0.033), and shoulder elevation during
shoulder extension (-0.073). Only the first two largest gains were positive in all
five participants. No task-specific comparison survived Benjamini–Hochberg
false-discovery-rate correction; the error-level results are therefore descriptive
heterogeneity estimates rather than confirmatory effects.

**Table 3. Estimated-view-3D minus Fixed-2D macro-AP differences by error task.**

| Exercise | Error code | Mean gain | Positive participants | BH-adjusted p |
|---|---|---:|---:|---:|
| Arm abduction | ERR_ARM_FORWARD | 0.396 | 5/5 | 0.469 |
| Arm abduction | ERR_ELEVATED_SHOULDER | -0.000 | 2/5 | 1.000 |
| Arm abduction | ERR_HEAD_TO_SIDE | 0.034 | 4/5 | 1.000 |
| Arm abduction | ERR_LOW_ABDUCTION | 0.226 | 5/5 | 0.469 |
| Arm abduction | ERR_BENT_ARM | 0.051 | 3/5 | 1.000 |
| Squat | ERR_KNEES_INSIDE | 0.030 | 3/5 | 1.000 |
| Squat | ERR_TORSO_TO_SIDE | 0.010 | 2/5 | 1.000 |
| Squat | ERR_SHALLOW_SQUAT | 0.059 | 3/5 | 1.000 |
| Squat | ERR_KNEES_FORWARD | 0.064 | 4/5 | 1.000 |
| Squat | ERR_LIFTED_HEELS | 0.007 | 3/5 | 1.000 |
| Shoulder extension | ERR_TORSO_FORWARD | 0.016 | 3/5 | 1.000 |
| Shoulder extension | ERR_ELEVATED_SHOULDER | -0.073 | 2/5 | 1.000 |
| Shoulder extension | ERR_TORSO_ROTATION | 0.035 | 3/5 | 1.000 |
| Shoulder extension | ERR_BENT_ARM | -0.033 | 2/5 | 1.000 |
| Shoulder extension | ERR_ARM_TO_SIDE | 0.172 | 4/5 | 1.000 |

No adjusted p-value was below 0.05. Participant-level SD, range, and unadjusted p-values are provided in `table3_task_heterogeneity.csv`.

### 3.5 Calibration and selective prediction

Before Platt scaling, participant-mean ECE was 0.269 for Fixed-2D and 0.235 for
Estimated-view-3D; after calibration it was 0.076 and 0.079, respectively. However,
mean calibration intercepts (3.51 and 3.39) and slopes (2.54 and 2.38) remained far
from the ideal values of 0 and 1. The pooled reliability diagrams are therefore
descriptive and do not support a claim of good participant-level calibration
(Figure 4).

At the nominal 80% target, the frozen confidence threshold produced 79.75% mean
actual coverage across held-out participants (range 78.44%–81.39%) and reduced risk
by 13.51% relative to full coverage. All five participants improved, and the largest
participant accounted for 21.44% of rejected predictions, passing the prespecified
concentration check. The confidence gate's normalized partial AURC over the actual
coverage span induced by targets from 60% to 100% was 0.236 (participant range
0.178–0.288). View, quality, and combined gates reduced risk at the 80% target by
6.20%, 4.22%, and 2.15%, respectively (Figure 3). No gate reached the prespecified
20% reduction; the selective-feedback criterion was not met.

### 3.6 Unseen-view-sector stress test

When models were trained only on absolute views up to 45° and tested on held-out
participants at views of at least 60°, macro average precision was 0.395 for Fixed-2D,
0.359 for Fixed-3D, 0.384 for Oracle-view, and 0.365 for Estimated-view-3D.
Estimated-view-3D underperformed Fixed-2D for every participant. The separately frozen
reliability extension also failed to improve extrapolation: Reliability-gated-TCN reached
0.371 versus 0.395 for Fixed-2D, a difference of -0.023 (hierarchical cluster-bootstrap
95% interval -0.068 to 0.034); one of five participants improved (exact sign-test
p=0.375). It exceeded Paired-view-TCN by only 0.0026 (95% interval -0.0020 to 0.0076).
No Reliability-gated-TCN versus Fixed-2D task comparison survived BH-FDR correction. Even nominal viewpoint
metadata and support-attenuated routing did not enable reliable extrapolation. The
primary benefit therefore applies to participant generalization within angular support
represented during training, not to arbitrary unseen camera orientations.

### 3.7 Orientation–action coupling and robustness

The world-landmark orientation representation was not independent of the movement
being assessed. Within shoulder extension, the 55 physical repetitions labeled
`ERR_TORSO_ROTATION` had a participant-mean increase of 9.63° in median absolute
view error and 8.61° in median temporal angle spread relative to the other 500
repetitions. Absolute view error and angle spread alone ranked torso-rotation labels
with average precision 0.901 and 0.993, respectively. Thus, `angle3d` should be
interpreted as a view-related representation that can also encode an intentional
movement error, not as a pure nuisance-variable measurement. Excluding the torso-
rotation task from the aggregate calculation retained a positive mean gain of 0.068
for Estimated-view-3D over Fixed-2D, with positive differences in all participants.

Full retraining after excluding |view| ≥80°, filtering median minimum visibility at
0.3, restricting each task's negatives to correct repetitions, and using only the
central 50% of each annotated repetition retained mean macro-average-precision gains
of 0.049 (95% interval 0.027–0.067), 0.052 (0.027–0.074), 0.052
(0.022–0.077), and 0.091 (0.062–0.111), respectively (Table 4). These checks
support the direction of the aggregate result but do not remove the orientation–
action construct ambiguity.

**Table 4. Sensitivity, robustness, and post hoc analyses.**

| Analysis | Fixed-2D AP | Estimated-view-3D AP | Gain (95% interval) | Positive participants |
|---|---:|---:|---:|---:|
| Correct vs target error | 0.681 | 0.733 | 0.052 (0.022–0.077) | 5/5 |
| Exclude \|view\| ≥80° | 0.551 | 0.599 | 0.049 (0.027–0.067) | 5/5 |
| Visibility ≥0.3 | 0.596 | 0.648 | 0.052 (0.027–0.074) | 5/5 |
| Central 50% frame window | 0.469 | 0.560 | 0.091 (0.062–0.111) | 5/5 |
| Intended labels only | 0.487 | 0.558 | 0.071 (0.048–0.095) | 5/5 |
| Exclude torso-rotation task | 0.509 | 0.577 | 0.068 (0.041–0.089) | 5/5 |
| Post hoc unseen sector | 0.395 | 0.365 | -0.030 (descriptive) | 0/5 |

All rows except the post hoc unseen-sector row used the same 2,000-replicate hierarchical bootstrap as the primary analysis.

### 3.8 Exploratory temporal baseline extension

All 150 planned TCN fits completed: 120 inner out-of-fold models and 30 outer-final
models. Temporal-Fixed-2D had 18,053 trainable parameters and
Temporal-Estimated-view-3D had 18,303. Mean training loss decreased from 1.236 to
0.173 and from 1.233 to 0.178, respectively, with no fit ending above its initial
loss.

Temporal-Fixed-2D achieved participant-mean macro average precision of 0.546, compared
with 0.491 for Fixed-2D, a mean paired difference of 0.055 (hierarchical
cluster-bootstrap 95% interval -0.024 to 0.126; four of five participants improved;
exact two-sided sign-test p=0.375). Temporal-Estimated-view-3D achieved 0.513, which
was 0.033 below Temporal-Fixed-2D (95% interval -0.063 to 0.002; one of five
participants improved; p=0.375) and 0.044 below the static Estimated-view-3D model
(95% interval -0.129 to 0.027; two of five participants improved; p=1.000).
Participant-level temporal macro average precision ranged from 0.312 to 0.694 for the
fixed TCN and from 0.244 to 0.661 for the conditioned TCN, indicating greater
between-participant variability than the static models. None of the 15 conditioned-
versus-fixed temporal task comparisons survived BH-FDR correction (Table 5).

**Table 5. Exploratory participant-level temporal performance, mean (SD) across five outer folds.**

| Method | Macro AP | Balanced accuracy | Sensitivity | Specificity | AUROC | Brier | Calibrated ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Temporal-Fixed-2D | 0.546 (0.145) | 0.726 (0.068) | 0.672 (0.173) | 0.780 (0.040) | 0.824 (0.088) | 0.086 (0.015) | 0.090 (0.009) |
| Temporal-Estimated-view-3D | 0.513 (0.164) | 0.708 (0.082) | 0.656 (0.160) | 0.761 (0.016) | 0.808 (0.097) | 0.087 (0.017) | 0.091 (0.010) |

### 3.9 Frozen reliability-gated method development

All 165 planned expert fits completed: 60 single-participant-held-out models, 90
pair-held-out models and 15 outer-final models. Each model had 18,428 trainable
parameters. Mean total training loss decreased from 2.505 to 0.358, and no fit ended
above its initial loss. The prediction audit contained all 4,995 observations, 15
tasks and three reliability ablations without duplicate or non-finite values.

Reliability-gated-TCN achieved participant-mean macro average precision of 0.537,
compared with 0.546 for Temporal-Fixed-2D. The mean paired difference was -0.009
(hierarchical cluster-bootstrap 95% interval -0.033 to 0.016); two of five participants
improved and the exact two-sided sign-test p-value was 1.000. Paired-view-TCN reached
0.536, a difference of -0.010 versus Temporal-Fixed-2D (95% interval -0.033 to 0.015;
two of five improved; p=1.000). Residual-view-TCN reached 0.533, 0.003 below Paired-
view-TCN (95% interval -0.013 to 0.006; one of five improved; p=0.375).
Reliability gating increased macro average precision by only 0.0006 over Paired-view-
TCN (95% interval -0.0029 to 0.0046; three of five improved; p=1.000). Mean residual
weight was 0.502, but this non-degenerate routing did not produce a meaningful aggregate
benefit. None of the 15 Reliability-gated-TCN versus Temporal-Fixed-2D task comparisons
survived BH-FDR correction (Table 6).

**Table 6. Frozen exploratory reliability-extension performance, mean (SD) across five outer folds.**

| Method | Macro AP | Balanced accuracy | Sensitivity | Specificity | AUROC | Brier | Calibrated ECE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Paired-view-TCN | 0.536 (0.130) | 0.704 (0.065) | 0.669 (0.164) | 0.738 (0.045) | 0.817 (0.080) | 0.086 (0.015) | 0.091 (0.013) |
| Residual-view-TCN | 0.533 (0.140) | 0.708 (0.068) | 0.681 (0.149) | 0.736 (0.050) | 0.817 (0.081) | 0.087 (0.017) | 0.092 (0.015) |
| Reliability-gated-TCN | 0.537 (0.132) | 0.704 (0.070) | 0.663 (0.162) | 0.745 (0.040) | 0.817 (0.080) | 0.086 (0.015) | 0.091 (0.014) |

## 4. Discussion

This study tested whether estimated camera-relative torso orientation can improve
error-specific monocular rehabilitation assessment without allowing participant or
synchronized-repetition leakage. Three findings define the result. First, MediaPipe
world landmarks carried a strong nominal-view signal: participant-mean median
absolute error was 5.34° and the estimated-view detector approached the nominal-view
oracle. Second,
conditioning on that estimate improved macro average precision for every held-out
participant and under all five robustness conditions. Third, the full self-diagnosis
claim was not supported: selective feedback missed its prespecified target, no
error-specific comparison survived multiplicity correction, the orientation estimate
was coupled to intentional torso rotation, and the method failed under angular
extrapolation.

The gap between world-landmark and 2D-only viewpoint estimates is consistent with
the depth and body-shape prior embedded in monocular world-landmark prediction. This
does not make the output an independently measured world coordinate. Both the
orientation estimate and the error features originate from the same RGB observation.
The nominal camera/person geometry provides an external discrete label, but the
dataset contains no motion-capture yaw or inertial reference. The result should
therefore be interpreted as agreement with nominal camera-relative view, not recovery
of true frame-level body orientation.

The conditional model's average gain was driven by a subset of geometrically
view-sensitive errors, especially forward arm displacement, low abduction, and arm
movement to the side. Shoulder elevation and bent-arm detection during shoulder
extension did not benefit on average. No task comparison survived FDR correction. A
deployment rule should therefore be indexed by exercise and error type; adding
viewpoint to every decision can reduce performance. The heatmap offers a descriptive
map of this dependence, but five volunteers are insufficient to define a
clinical camera-placement standard.

The exploratory temporal extension qualified this interpretation. Modeling trajectories
with a shallow TCN increased mean macro average precision over the summary-based
Fixed-2D model, but the interval was wide, crossed zero, and one participant declined
substantially. Adding the same estimated-view interaction to the temporal embedding did
not improve the TCN and reduced mean performance. The static conditional gain therefore
does not establish that explicit view input is universally useful across model classes.
One plausible mechanism is that the TCN already learns projection-dependent temporal
patterns from the 2D trajectories, while the additional angle interactions increase
flexibility relative to only five independent participants. The experiment cannot
distinguish redundancy from overfitting, so this explanation requires replication.

The frozen reliability extension did not reverse this result. Synchronized-view
consistency produced 0.536 macro average precision, and an always-active residual
viewpoint correction reduced it to 0.533. The reliability gate assigned a mean residual
weight of 0.502 but increased performance over the paired-view fixed head by only
0.0006, with an interval spanning -0.0029 to 0.0046. It also remained 0.009 below the
original Temporal-Fixed-2D baseline. Under unseen-sector extrapolation, support
attenuation reduced the mean residual weight to 0.160, but Reliability-gated-TCN still
reached only 0.371, below Fixed-2D at 0.395. Thus, non-degenerate routing alone does not
show that the gate identified useful viewpoint corrections. The gate target itself was
also a limitation: it compared ordinary observation-level log loss on uncalibrated
outputs from class-weighted training rather than task-level average precision. Residual
loss was lower for 48.1% of held-out observations, and with only four outer-training
participants this noisy, nearly balanced target may help explain the mean weight of
0.502 and the absence of an average-precision gain. The synchronized-view constraint
may improve representation agreement without improving error discrimination, while
limited outer-training data provide little information for learning when a residual
expert will generalize. These mechanisms remain hypotheses rather than validated
explanations.

The failure of the learned selective-prediction view gate is also informative. Ordinary confidence was a
better acceptance score than view, landmark quality, or their combination, and even
confidence reduced risk by only 13.51% at the 80% target. Viewpoint inadequacy is only
one source of uncertainty. Movement ambiguity, feature mismatch and participant
variation remain after angle estimation. A system should not claim safe feedback
withholding from these results.

### 4.1 Limitations

The dataset has five volunteers and three exercises, and the source does not report
participant health or clinical status. The participant, rather than the 4,995 camera observations, is the main
independent generalization unit. Participant-level intervals from five units remain
unstable, and the exact sign test cannot attain a two-sided p-value below 0.0625.
Clinical validity, safety, fairness across impairments and replacement of therapist
assessment were not evaluated.

The nominal orientation labels describe the recording setup, not exact frame-level
torso yaw. Natural deviations were intentionally retained, and no calibrated
motion-capture or inertial orientation reference was available. Moreover, intentional
torso rotation perturbed both the orientation estimate and its temporal spread, so
the estimated angle is not a pure external-view nuisance variable. The error labels
were annotated by one supervising physiotherapist according to the dataset
description; inter-rater reliability was unavailable. Thirty-four repetitions
contained multiple errors, although excluding them before retraining did not change
the main effect.

The primary detector was a low-parameter interpretable logistic baseline. The post-plan
TCNs tested whether a shallow sequence model changed the result, but their 18,000 to
18,428 parameters were still estimated from only four training participants per outer
fold. The temporal fixed model showed a possible average gain with substantial
uncertainty; direct temporal view conditioning, synchronized-view consistency,
residual correction and reliability gating did not improve it. The gate also learned
from only four outer-training participants, despite strictly nested upstream
predictions. These findings do not establish how the effect transfers to GCN,
transformer or RGB video models. More flexible models may overfit the limited
participants and angles. External validation and an independent orientation reference
are needed before increasing model complexity.

Finally, the post hoc sector tests showed that neither estimated nor nominal view, nor
the support-attenuated reliability gate, enabled extrapolation to extreme angles absent
from training. Future work should separate interpolation within known deployment ranges
from adaptation to unseen viewpoint domains, and should evaluate prospective calibration
on independent patients.

## 5. Conclusion

Estimated camera-relative torso orientation from monocular world landmarks improved
the prespecified participant-held-out static comparison when test angles were
represented in training. The estimated-view model approached a nominal-view oracle
and improved macro average precision for every participant. However, the post-plan
TCN extension did not reproduce a benefit from explicit view conditioning; temporal
modeling alone showed only an uncertain average gain. Synchronized-view consistency,
a residual viewpoint expert and strictly nested reliability gating also failed to
outperform Temporal-Fixed-2D. Task-level benefits were heterogeneous and none survived
FDR correction. The method did not outperform a fixed model at unseen extreme-view
sectors, its orientation representation was coupled to intentional torso rotation, and
selective feedback did not reach the prespecified risk reduction. The defensible
contribution is therefore an in-distribution methodological feasibility result, a
reproducible diagnostic map and a frozen negative method-development result, not a
self-diagnosing, clinically validated, model-independent or viewpoint-general
rehabilitation system.

## Figure captions

**Figure 1.** Median estimated camera-relative torso orientation by nominal view for
each held-out participant. Shading denotes the 95% physical-repetition bootstrap
interval for the median; the dashed line is identity.

**Figure 2.** Average precision of the estimated-view-3D detector by exercise-specific
error and nominal camera-relative view. Values pool outer-fold predictions only.
The exercise prefix disambiguates error codes shared across exercises.

**Figure 3.** Mean selective risk versus actual retained coverage across five held-out
participants and 15 tasks for four acceptance scores. Thresholds were estimated from
outer-training participant-level out-of-fold scores and frozen before test use.
Confidence achieved the lowest risk but missed the prespecified 20% relative
reduction at the nominal 80% target.

**Figure 4.** Descriptive quantile-binned reliability diagrams pooling held-out
participants and error types within each exercise. The dashed line denotes perfect
calibration; participant-task calibration metrics are reported separately.

**Figure 5.** Participant-level macro average precision for the fixed and estimated-
view-3D detectors. Connected points are paired outer-fold results; participant labels
are anonymized.

## Declarations

### Data and code availability

REHAB26-ViewAngles is available from Zenodo under CC BY-NC 4.0 at
https://doi.org/10.5281/zenodo.23018128. The analysis uses the record modified on
2026-10-01. The annotation SHA-256 is
`2b431fca60d0f722f47cb5de5844e5ff26203d6881a1cae4991cf79deb40e1e3`.
Analysis code, configurations, machine-readable result tables, figure source data,
and the analysis plan for release v0.3.1 are publicly available at
https://github.com/dingsongtao82/viewpoint-rehabilitation-assessment (release:
https://github.com/dingsongtao82/viewpoint-rehabilitation-assessment/releases/tag/v0.3.1).
The release is archived on Zenodo at https://zenodo.org/records/25632169 under
version DOI https://doi.org/10.5281/zenodo.25632169 (concept DOI:
https://doi.org/10.5281/zenodo.25632168; released 2026-12-25). Source RGB and
skeleton data are not redistributed by this project.

### Ethics approval and consent to participate

This study conducted a secondary analysis of the publicly available
REHAB26-ViewAngles dataset. No participants were recruited and no new human-subject
data were collected for the present study. The Nanjing Institute of Technology
Institutional Review Board determined that the present secondary analysis was exempt
from formal ethical review and that additional written informed consent was not
required. This determination applies to the present secondary analysis and does not
establish the ethics or consent procedures of the original data collection. The public
record contains RGB recordings and participant identifiers and is therefore not
described here as de-identified. The accessible dataset record and associated
manuscript do not report the original ethics-review determination, informed-consent
procedure, authorization for public release of the RGB recordings, or anonymization
procedure.

### Funding

This work was supported by the Key Project of Hospital Management Innovation
Research of Jiangsu Hospital Association (JSYGY-2-2025-705) and the Hospital
Management Innovation Research Project of Jiangsu Hospital Association
(JSYGY-3-2023-544).

### Competing interests

The authors declare that they have no known competing financial interests or personal
relationships that could have appeared to influence the work reported in this paper.

### Author contributions

Songtao Ding: Conceptualization, Data curation, Formal analysis, Investigation,
Methodology, Software, Supervision, Validation, Visualization, Writing – original
draft, and Writing – review & editing. Xichen Yan: Funding acquisition, Project
administration, and Resources.

### Use of generative AI

During preparation of this work, the authors used Claude Code (Anthropic) to assist
with analysis-code development and review, reproducibility checks, and language
editing. After using this tool, the authors reviewed and edited the content as needed
and take full responsibility for the content of the published article.

## References

1. Sardari F, Paiement A, Hannuna S, Mirmehdi M. VI-Net—View-Invariant Quality of Human Movement Assessment. Sensors. 2020;20(18):5258. https://doi.org/10.3390/s20185258
2. Jánošová M, Lang A, Budikova P, Sedmidubsky J. Impact of Patient Orientation in Single- and Multi-View Camera Environments for AI-based Rehabilitation Monitoring. arXiv:2609.35726. 2026. https://doi.org/10.48550/arXiv.2609.35726
3. He W, He L, Zhan Z, Li K, Zhang H. ClinCards: Turning Clinical Error Descriptions into Training Data for Rehabilitation Exercise Assessment. arXiv:2612.23072. 2026. https://arxiv.org/abs/2612.23072
4. Wu C, Chen Y, Luo J, et al. MEBOW: Monocular Estimation of Body Orientation in the Wild. 2020 IEEE/CVF Conference on Computer Vision and Pattern Recognition. 2020:3448–3458. https://doi.org/10.1109/CVPR42600.2020.00351
5. Ekanayake T, Álvarez Casado C, Bordallo López M. 3DPCNet: Pose Canonicalization for Robust Viewpoint-Invariant 3D Kinematic Analysis from Monocular RGB Cameras. arXiv:2509.23455. 2025. https://arxiv.org/abs/2509.23455
6. Chow CK. On optimum recognition error and reject tradeoff. IEEE Transactions on Information Theory. 1970;16(1):41–46. https://doi.org/10.1109/TIT.1970.1054406
7. Geifman Y, El-Yaniv R. SelectiveNet: A Deep Neural Network with an Integrated Reject Option. Proceedings of Machine Learning Research. 2019;97:2151–2159. https://proceedings.mlr.press/v97/geifman19a.html
8. Guo C, Pleiss G, Sun Y, Weinberger KQ. On Calibration of Modern Neural Networks. Proceedings of Machine Learning Research. 2017;70:1321–1330. https://proceedings.mlr.press/v70/guo17a.html
9. Jánošová M, Budikova P, Sedmidubsky J. REHAB26-ViewAngles: A multi-view dataset for studying camera viewpoint in rehabilitation exercises. Zenodo. 2026. https://doi.org/10.5281/zenodo.23018128
10. Bazarevsky V, Grishchenko I, Raveendran K, Zhu T, Zhang F, Grundmann M. BlazePose: On-device Real-time Body Pose Tracking. CVPR Workshop on Computer Vision for Augmented and Virtual Reality. 2020. arXiv:2006.10204. https://doi.org/10.48550/arXiv.2006.10204
