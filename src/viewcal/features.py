from __future__ import annotations

import numpy as np

# MediaPipe indices
NOSE, LS, RS, LE, RE, LW, RW = 0, 11, 12, 13, 14, 15, 16
LH, RH, LK, RK, LA, RA = 23, 24, 25, 26, 27, 28
LHEEL, RHEEL, LTOE, RTOE = 29, 30, 31, 32
EPS = 1e-8


def summarize(values, prefix):
    values = np.asarray(values, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return {f"{prefix}_{name}": np.nan for name in
                ("q05", "q25", "median", "q75", "q95", "range", "mean", "std")}
    q05, q25, q50, q75, q95 = np.quantile(finite, [0.05, 0.25, 0.5, 0.75, 0.95])
    return {
        f"{prefix}_q05": q05, f"{prefix}_q25": q25,
        f"{prefix}_median": q50, f"{prefix}_q75": q75,
        f"{prefix}_q95": q95, f"{prefix}_range": q95 - q05,
        f"{prefix}_mean": np.mean(finite), f"{prefix}_std": np.std(finite),
    }


def summarize_matrix(values, prefix):
    output = {}
    for column in range(values.shape[1]):
        output.update(summarize(values[:, column], f"{prefix}_{column}"))
    return output


def midpoint(a, b):
    return (a + b) / 2.0


def angle(a, b, c):
    """Angle ABC in degrees for arrays shaped (frames, dimensions)."""
    u, v = a - b, c - b
    cosine = np.sum(u * v, axis=1) / (
        np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1) + EPS
    )
    return np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))


def vertical_deviation(top, bottom):
    vector = top - bottom
    return np.degrees(np.arctan2(vector[:, 0], -vector[:, 1]))


def axial_line_angle(vector):
    """Undirected 2D line angle folded to [-90, 90) degrees."""
    raw = np.degrees(np.arctan2(vector[:, 1], vector[:, 0]))
    return ((raw + 90.0) % 180.0) - 90.0


def safe_ratio(numerator, denominator):
    return numerator / (np.abs(denominator) + EPS)


def circular_difference_deg(angle, reference):
    """Signed shortest difference on a 360-degree circle."""
    return ((np.asarray(angle) - reference + 180.0) % 360.0) - 180.0


def orientation_3d(sequence):
    """Signed camera-relative torso yaw in [-180, 180) degrees."""
    shoulder = sequence[:, RS, :3] - sequence[:, LS, :3]
    hip = sequence[:, RH, :3] - sequence[:, LH, :3]
    lateral = (shoulder + hip) / 2.0
    frame_angles = np.degrees(np.arctan2(-lateral[:, 2], -lateral[:, 0]))
    frame_angles = ((frame_angles + 180.0) % 360.0) - 180.0
    estimate = float(np.median(frame_angles))
    spread = float(np.median(np.abs(circular_difference_deg(frame_angles, estimate))))
    return estimate, spread


def orientation_2d_cues(sequence):
    xy = sequence[:, :, :2]
    vis = sequence[:, :, 3]
    shoulder_mid = midpoint(xy[:, LS], xy[:, RS])
    hip_mid = midpoint(xy[:, LH], xy[:, RH])
    torso = np.linalg.norm(shoulder_mid - hip_mid, axis=1) + EPS
    shoulder_vec = xy[:, RS] - xy[:, LS]
    hip_vec = xy[:, RH] - xy[:, LH]
    cues = np.column_stack([
        np.linalg.norm(shoulder_vec, axis=1) / torso,
        np.linalg.norm(hip_vec, axis=1) / torso,
        shoulder_vec[:, 0] / torso,
        hip_vec[:, 0] / torso,
        shoulder_vec[:, 1] / torso,
        hip_vec[:, 1] / torso,
        vis[:, RS] - vis[:, LS],
        vis[:, RH] - vis[:, LH],
        np.minimum(vis[:, LS], vis[:, RS]),
        np.minimum(vis[:, LH], vis[:, RH]),
    ])
    return summarize_matrix(cues, prefix="orient2d")


def kinematic_features_3d(sequence):
    """World-landmark kinematics for a viewpoint-unconditioned 3D baseline."""
    p, visibility = sequence[:, :, :3], sequence[:, :, 3]
    shoulder_mid = midpoint(p[:, LS], p[:, RS])
    hip_mid = midpoint(p[:, LH], p[:, RH])
    torso = np.linalg.norm(shoulder_mid - hip_mid, axis=1) + EPS
    series = {
        "right_elbow": angle(p[:, RS], p[:, RE], p[:, RW]),
        "left_elbow": angle(p[:, LS], p[:, LE], p[:, LW]),
        "right_shoulder": angle(p[:, RH], p[:, RS], p[:, RE]),
        "left_shoulder": angle(p[:, LH], p[:, LS], p[:, LE]),
        "right_knee": angle(p[:, RH], p[:, RK], p[:, RA]),
        "left_knee": angle(p[:, LH], p[:, LK], p[:, LA]),
        "head_tilt": angle(p[:, NOSE], shoulder_mid, hip_mid),
        "torso_tilt": angle(shoulder_mid, hip_mid, midpoint(p[:, LA], p[:, RA])),
        "shoulder_slope": (p[:, RS, 1] - p[:, LS, 1]) / torso,
        "wrist_shoulder_x": (p[:, RW, 0] - p[:, RS, 0]) / torso,
        "wrist_shoulder_y": (p[:, RW, 1] - p[:, RS, 1]) / torso,
        "wrist_shoulder_z": (p[:, RW, 2] - p[:, RS, 2]) / torso,
        "knee_toe_right_x": (p[:, RK, 0] - p[:, RTOE, 0]) / torso,
        "knee_toe_left_x": (p[:, LK, 0] - p[:, LTOE, 0]) / torso,
        "knee_ankle_right_x": (p[:, RK, 0] - p[:, RA, 0]) / torso,
        "knee_ankle_left_x": (p[:, LK, 0] - p[:, LA, 0]) / torso,
        "heel_toe_right_y": (p[:, RHEEL, 1] - p[:, RTOE, 1]) / torso,
        "heel_toe_left_y": (p[:, LHEEL, 1] - p[:, LTOE, 1]) / torso,
        "hip_drop": (hip_mid[:, 1] - np.minimum(p[:, LA, 1], p[:, RA, 1])) / torso,
        "torso_length": torso,
    }
    output = {}
    for name, values in series.items():
        output.update(summarize(values, f"kin3d_{name}"))
    selected = [NOSE, LS, RS, LE, RE, LW, RW, LH, RH, LK, RK, LA, RA,
                LHEEL, RHEEL, LTOE, RTOE]
    output.update(summarize(np.min(visibility[:, selected], axis=1),
                            "kin3d_min_visibility"))
    return output


def kinematic_series_2d(sequence):
    """Frame-level signals matching the summary-based Fixed-2D feature family."""
    p, visibility = sequence[:, :, :2], sequence[:, :, 3]
    shoulder_mid = midpoint(p[:, LS], p[:, RS])
    hip_mid = midpoint(p[:, LH], p[:, RH])
    torso = np.linalg.norm(shoulder_mid - hip_mid, axis=1) + EPS
    series = {
        "right_elbow": angle(p[:, RS], p[:, RE], p[:, RW]),
        "left_elbow": angle(p[:, LS], p[:, LE], p[:, LW]),
        "right_shoulder": angle(p[:, RH], p[:, RS], p[:, RE]),
        "left_shoulder": angle(p[:, LH], p[:, LS], p[:, LE]),
        "right_knee": angle(p[:, RH], p[:, RK], p[:, RA]),
        "left_knee": angle(p[:, LH], p[:, LK], p[:, LA]),
        "head_tilt": vertical_deviation(p[:, NOSE], shoulder_mid),
        "torso_tilt": vertical_deviation(shoulder_mid, hip_mid),
        "shoulder_slope": (p[:, RS, 1] - p[:, LS, 1]) / torso,
        "wrist_shoulder_x": (p[:, RW, 0] - p[:, RS, 0]) / torso,
        "wrist_shoulder_y": (p[:, RW, 1] - p[:, RS, 1]) / torso,
        "knee_toe_right_x": (p[:, RK, 0] - p[:, RTOE, 0]) / torso,
        "knee_toe_left_x": (p[:, LK, 0] - p[:, LTOE, 0]) / torso,
        "knee_ankle_right_x": (p[:, RK, 0] - p[:, RA, 0]) / torso,
        "knee_ankle_left_x": (p[:, LK, 0] - p[:, LA, 0]) / torso,
        "heel_toe_right_y": (p[:, RHEEL, 1] - p[:, RTOE, 1]) / torso,
        "heel_toe_left_y": (p[:, LHEEL, 1] - p[:, LTOE, 1]) / torso,
        "hip_drop": (hip_mid[:, 1] - np.minimum(p[:, LA, 1], p[:, RA, 1])) / torso,
        "torso_length": torso,
    }
    selected = [NOSE, LS, RS, LE, RE, LW, RW, LH, RH, LK, RK, LA, RA,
                LHEEL, RHEEL, LTOE, RTOE]
    series["min_visibility"] = np.min(visibility[:, selected], axis=1)
    names = tuple(series)
    values = np.column_stack([series[name] for name in names]).astype(float)
    return values, names


def resample_time_series(values, length=64):
    """Linearly resample a frame-by-signal matrix to normalized movement time."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 2 or len(values) == 0:
        raise ValueError("Expected a non-empty frame-by-signal matrix")
    if length < 2:
        raise ValueError("Resampled sequence length must be at least two")
    repaired = values.copy()
    frame_index = np.arange(len(repaired), dtype=float)
    for column in range(repaired.shape[1]):
        finite = np.isfinite(repaired[:, column])
        if not finite.any():
            repaired[:, column] = 0.0
        elif not finite.all():
            repaired[:, column] = np.interp(
                frame_index, frame_index[finite], repaired[finite, column])
    if len(repaired) == 1:
        return np.repeat(repaired, length, axis=0)
    source = np.linspace(0.0, 1.0, len(repaired))
    target = np.linspace(0.0, 1.0, length)
    return np.column_stack([
        np.interp(target, source, repaired[:, column])
        for column in range(repaired.shape[1])
    ])


def kinematic_features(sequence):
    """Interpretable, scale-normalized monocular 2D movement summaries."""
    p, visibility = sequence[:, :, :2], sequence[:, :, 3]
    shoulder_mid, hip_mid = midpoint(p[:, LS], p[:, RS]), midpoint(p[:, LH], p[:, RH])
    torso = np.linalg.norm(shoulder_mid - hip_mid, axis=1) + EPS
    series = {
        "right_elbow": angle(p[:, RS], p[:, RE], p[:, RW]),
        "left_elbow": angle(p[:, LS], p[:, LE], p[:, LW]),
        "right_shoulder": angle(p[:, RH], p[:, RS], p[:, RE]),
        "left_shoulder": angle(p[:, LH], p[:, LS], p[:, LE]),
        "right_knee": angle(p[:, RH], p[:, RK], p[:, RA]),
        "left_knee": angle(p[:, LH], p[:, LK], p[:, LA]),
        "head_tilt": vertical_deviation(p[:, NOSE], shoulder_mid),
        "torso_tilt": vertical_deviation(shoulder_mid, hip_mid),
        "shoulder_slope": (p[:, RS, 1] - p[:, LS, 1]) / torso,
        "wrist_shoulder_x": (p[:, RW, 0] - p[:, RS, 0]) / torso,
        "wrist_shoulder_y": (p[:, RW, 1] - p[:, RS, 1]) / torso,
        "knee_toe_right_x": (p[:, RK, 0] - p[:, RTOE, 0]) / torso,
        "knee_toe_left_x": (p[:, LK, 0] - p[:, LTOE, 0]) / torso,
        "knee_ankle_right_x": (p[:, RK, 0] - p[:, RA, 0]) / torso,
        "knee_ankle_left_x": (p[:, LK, 0] - p[:, LA, 0]) / torso,
        "heel_toe_right_y": (p[:, RHEEL, 1] - p[:, RTOE, 1]) / torso,
        "heel_toe_left_y": (p[:, LHEEL, 1] - p[:, LTOE, 1]) / torso,
        "hip_drop": (hip_mid[:, 1] - np.minimum(p[:, LA, 1], p[:, RA, 1])) / torso,
        "torso_length": torso,
    }
    output = {}
    for name, values in series.items():
        output.update(summarize(values, f"kin_{name}"))
    selected = [NOSE, LS, RS, LE, RE, LW, RW, LH, RH, LK, RK, LA, RA, LHEEL, RHEEL, LTOE, RTOE]
    output.update(summarize(np.min(visibility[:, selected], axis=1), "kin_min_visibility"))
    return output
