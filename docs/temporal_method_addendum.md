# Frozen addendum: reliability-gated residual viewpoint model

Date frozen: 2026-12-25. This post-plan method-development addendum was written before generating results from the new model. It does not redefine the prespecified primary analysis.

## Motivation and endpoint

Direct estimated-view conditioning reduced temporal macro AP from 0.546 to 0.513. The new model tests whether explicit view information can be used only when reliable, while retaining a fixed temporal fallback. The exploratory primary endpoint is participant-level macro AP for Reliability-gated-TCN versus Temporal-Fixed-2D. Secondary comparisons use Paired-view-TCN and Residual-view-TCN. All comparisons retain five outer LOPO folds, participant-first reporting, 2,000 hierarchical bootstrap replicates, exact sign tests, and 15-task BH-FDR where applicable.

## Frozen architecture

Inputs are the existing 64-step, 20-signal sequences. One 24-channel residual TCN encoder per exercise uses kernel size 5, dilations 1/2/4, dropout 0.2, and global average pooling. A fixed head predicts five task logits. A residual view head predicts a logit correction from `[h, sin(theta), cos(theta), h*sin(theta), h*cos(theta)]`; conditioned logits equal fixed logits plus this correction.

Training loss is fixed-head class-weighted BCE plus residual-head class-weighted BCE, plus 0.10 times synchronized-view embedding consistency and 0.01 times mean absolute residual logit. Embedding consistency is mean squared deviation of L2-normalized embeddings from each physical repetition's within-batch view centroid. Batches are formed from physical repetitions so available synchronized views remain together. Optimizer, learning rate, weight decay, batch size, 50 epochs, and deterministic seeds match the existing TCN experiment. No outer-test early stopping is allowed.

## Reliability gate

For each outer fold, participant-held-out inner expert models generate fixed and residual OOF probabilities. For every task, a class-balanced logistic gate predicts whether the residual expert has lower observation-level log loss than the fixed expert. Gate features are estimated-angle sine/cosine, angle spread, temporal median minimum visibility, fixed confidence, residual confidence, expert disagreement, and estimated-angle distance to the nearest angle represented in that expert's training fold.

Gate predictions used for calibration and threshold selection are themselves participant-cross-fitted across the four outer-training participants. To prevent indirect leakage through expert predictions, each gate-validation participant uses its ordinary single-participant-held-out expert predictions, whereas every gate-training row uses a pair-held-out expert trained with both the gate-validation participant and that row's participant excluded. Thus, each outer-participant/exercise combination uses four single-held expert fits, six pair-held expert fits, and one outer-final fit. The final gate is fitted to all outer-training OOF rows. Its residual weight is multiplied by `exp[-(d/15 degrees)^2]`, where `d` is distance to the nearest represented training angle. The mixed probability is `(1-g)*p_fixed + g*p_residual`. Platt calibration and balanced-accuracy thresholds are learned from gate-OOF mixed probabilities and frozen before outer testing.

## Prespecified ablations and stress test

Methods are Paired-view-TCN (fixed head), Residual-view-TCN (always use residual head), and Reliability-gated-TCN. Existing Temporal-Fixed-2D and Temporal-Estimated-view-3D remain unchanged comparators. The full experiment reports parameter counts, losses, gate use, participant/task metrics, and paired intervals. The same frozen model is also trained on outer-training observations with absolute nominal view <=45 degrees and evaluated on held-out-participant observations with absolute nominal view >=60 degrees. No architecture or hyperparameter changes will be made after examining results.
