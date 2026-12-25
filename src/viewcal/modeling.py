from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ERROR_SIGNALS = {
    "ERR_ARM_FORWARD": ["wrist_shoulder", "right_shoulder"],
    "ERR_ELEVATED_SHOULDER": ["shoulder_slope", "right_shoulder", "torso_tilt"],
    "ERR_HEAD_TO_SIDE": ["head_tilt", "shoulder_slope"],
    "ERR_LOW_ABDUCTION": ["right_shoulder", "wrist_shoulder_y"],
    "ERR_BENT_ARM": ["right_elbow", "wrist_shoulder"],
    "ERR_KNEES_INSIDE": ["knee_ankle", "knee_toe", "right_knee", "left_knee"],
    "ERR_TORSO_TO_SIDE": ["torso_tilt", "shoulder_slope"],
    "ERR_SHALLOW_SQUAT": ["right_knee", "left_knee", "hip_drop"],
    "ERR_KNEES_FORWARD": ["knee_toe", "right_knee", "left_knee"],
    "ERR_LIFTED_HEELS": ["heel_toe", "hip_drop"],
    "ERR_TORSO_FORWARD": ["torso_tilt", "torso_length", "hip_drop"],
    "ERR_TORSO_ROTATION": ["shoulder_slope", "torso_length", "wrist_shoulder"],
    "ERR_ARM_TO_SIDE": ["wrist_shoulder", "right_shoulder"],
}


def feature_columns(frame, error, prefix="kin_"):
    signals = ERROR_SIGNALS[error]
    columns = [c for c in frame.columns if c.startswith(prefix) and
               any(signal in c for signal in signals)]
    return sorted(set(columns))


def feature_columns_3d(frame, error):
    return feature_columns(frame, error, prefix="kin3d_")


def angle_design(angle):
    """Bounded, low-collinearity orientation basis."""
    radians = np.radians(np.asarray(angle, dtype=float))
    return np.column_stack([np.sin(radians), np.cos(radians)])


def classifier_design(x, angle=None):
    x = np.asarray(x, dtype=float)
    if angle is None:
        return x
    basis = angle_design(angle)
    interactions = [x * basis[:, [i]] for i in range(basis.shape[1])]
    return np.column_stack([x, basis] + interactions)


def fit_classifier(x, y, c):
    model = make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c, class_weight="balanced", max_iter=4000,
                           solver="liblinear", random_state=20261225),
    )
    return model.fit(x, y)


def cross_fitted_probabilities(x, y, groups, c):
    """Participant-held-out probabilities within an outer training fold."""
    oof = np.full(len(y), np.nan, dtype=float)
    for held in np.unique(groups):
        train, valid = groups != held, groups == held
        model = fit_classifier(x[train], y[train], c)
        oof[valid] = model.predict_proba(x[valid])[:, 1]
    if not np.isfinite(oof).all():
        raise ValueError("Incomplete cross-fitted probabilities")
    return oof


def fit_platt_calibrator(probability, y):
    logits = np.log(np.clip(probability, 1e-6, 1 - 1e-6) /
                    np.clip(1 - probability, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    calibrator = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
    return calibrator.fit(logits, y)


def apply_calibration(calibrator, probability):
    logits = np.log(np.clip(probability, 1e-6, 1 - 1e-6) /
                    np.clip(1 - probability, 1e-6, 1 - 1e-6)).reshape(-1, 1)
    return calibrator.predict_proba(logits)[:, 1]


def select_balanced_threshold(y, probability):
    """Select a balanced-accuracy threshold using training OOF predictions only."""
    candidates = np.unique(np.r_[0.0, probability, 1.0])
    best_score, best_threshold = -np.inf, 0.5
    for threshold in candidates:
        prediction = (probability >= threshold).astype(int)
        sensitivity = prediction[y == 1].mean()
        specificity = (1 - prediction[y == 0]).mean()
        score = (sensitivity + specificity) / 2.0
        if score > best_score or (score == best_score and abs(threshold - 0.5) < abs(best_threshold - 0.5)):
            best_score, best_threshold = score, float(threshold)
    return best_threshold


def select_c(x, y, groups, candidates, angle=None):
    scores = []
    unique = np.unique(groups)
    for c in candidates:
        fold_scores = []
        for held in unique:
            train, valid = groups != held, groups == held
            if len(np.unique(y[train])) < 2 or y[valid].sum() == 0:
                continue
            design_train = classifier_design(x[train], None if angle is None else angle[train])
            design_valid = classifier_design(x[valid], None if angle is None else angle[valid])
            model = fit_classifier(design_train, y[train], c)
            fold_scores.append(average_precision_score(y[valid], model.predict_proba(design_valid)[:, 1]))
        scores.append((np.mean(fold_scores) if fold_scores else -np.inf, c))
    return max(scores, key=lambda item: (item[0], -item[1]))[1]


def fit_angle_model(x, y, groups, alphas):
    scored = []
    for alpha in alphas:
        errors = []
        for held in np.unique(groups):
            train, valid = groups != held, groups == held
            model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
            model.fit(x[train], y[train])
            errors.append(mean_absolute_error(y[valid], np.clip(model.predict(x[valid]), -90, 90)))
        scored.append((np.mean(errors), alpha))
    alpha = min(scored, key=lambda item: (item[0], item[1]))[1]
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(x, y), alpha
