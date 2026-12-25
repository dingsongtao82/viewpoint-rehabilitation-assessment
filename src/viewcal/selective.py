from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from .paths import CONFIG, RESULTS, TABLES, ensure_output_dirs

GATES = ["confidence", "quality", "view", "combined"]


def normalized_partial_aurc(coverage, risk):
    """Trapezoidal risk integral normalized over the observed coverage span."""
    coverage = np.asarray(coverage, dtype=float)
    risk = np.asarray(risk, dtype=float)
    valid = np.isfinite(coverage) & np.isfinite(risk)
    coverage, risk = coverage[valid], risk[valid]
    if len(coverage) < 2:
        return np.nan, np.nan, np.nan
    order = np.argsort(coverage)
    coverage, risk = coverage[order], risk[order]
    unique_coverage, inverse = np.unique(coverage, return_inverse=True)
    mean_risk = np.array([risk[inverse == i].mean()
                          for i in range(len(unique_coverage))])
    span = float(unique_coverage[-1] - unique_coverage[0])
    if span <= 0:
        return np.nan, float(unique_coverage[0]), float(unique_coverage[-1])
    area = float(np.trapezoid(mean_risk, unique_coverage) / span)
    return area, float(unique_coverage[0]), float(unique_coverage[-1])


def frozen_selective_result(frame, gate, target_coverage):
    score_column = f"gate_{gate}"
    tau_column = f"gate_tau_{gate}_{int(target_coverage * 100)}"
    thresholds = frame[tau_column].dropna().unique()
    if len(thresholds) != 1:
        raise ValueError(f"Expected one frozen threshold, got {len(thresholds)}")
    tau = float(thresholds[0])
    accepted = frame[score_column].to_numpy() >= tau
    selected = frame.loc[accepted]
    y = selected.y_true.to_numpy(dtype=int)
    prediction = (selected.probability.to_numpy() >=
                  selected.threshold.to_numpy()).astype(int)
    risk = np.nan
    if len(y) and len(np.unique(y)) == 2:
        risk = 1.0 - balanced_accuracy_score(y, prediction)
    return {"gate_threshold": tau, "target_coverage": target_coverage,
            "actual_coverage": float(accepted.mean()), "risk": risk,
            "selected_n": int(accepted.sum()),
            "rejected_n": int((~accepted).sum()), "n": len(frame)}


def main():
    ensure_output_dirs()
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    coverages = config["coverages"]
    predictions = pd.read_csv(TABLES / "outer_predictions.csv")
    subset = predictions[predictions.method == "Estimated-view-3D"].copy()
    rows = []
    for (person, task), frame in subset.groupby(["person", "task"]):
        for gate in GATES:
            for coverage in coverages:
                result = frozen_selective_result(frame, gate, coverage)
                rows.append({"person": person, "task": task, "gate": gate,
                             **result})
    output = pd.DataFrame(rows)
    output.to_csv(TABLES / "risk_coverage.csv", index=False)

    participant = output.groupby(
        ["gate", "person", "target_coverage"], as_index=False).agg(
            risk=("risk", "mean"), actual_coverage=("actual_coverage", "mean"),
            selected_n=("selected_n", "sum"), rejected_n=("rejected_n", "sum"),
            n=("n", "sum"))
    participant.to_csv(TABLES / "selective_participant.csv", index=False)

    aurc_rows = []
    for (gate, person), frame in participant.groupby(["gate", "person"]):
        area, minimum, maximum = normalized_partial_aurc(
            frame.actual_coverage.to_numpy(), frame.risk.to_numpy())
        aurc_rows.append({"gate": gate, "person": person,
                          "normalized_partial_aurc": area,
                          "actual_coverage_min": minimum,
                          "actual_coverage_max": maximum})
    aurc = pd.DataFrame(aurc_rows)
    aurc.to_csv(TABLES / "selective_aurc_person.csv", index=False)

    summaries = []
    for gate, frame in participant.groupby("gate"):
        full = frame[frame.target_coverage == 1.0].set_index("person").risk
        at80 = frame[frame.target_coverage == 0.8].set_index("person")
        relative = (full - at80.risk) / full.replace(0, np.nan)
        rejected = at80.rejected_n
        rejection_share = rejected / rejected.sum() if rejected.sum() else rejected * 0
        overall_rejection_rate = rejected.sum() / at80.n.sum()
        person_rejection_rate = rejected / at80.n
        concentration_ok = bool(
            person_rejection_rate.max() <= 2.0 * overall_rejection_rate
            if overall_rejection_rate > 0 else True)
        person_aurc = aurc[aurc.gate == gate]
        summaries.append({
            "gate": gate,
            "relative_risk_reduction_80_mean": relative.mean(),
            "improved_participants": int((relative > 0).sum()),
            "actual_coverage_80_mean": at80.actual_coverage.mean(),
            "actual_coverage_80_min": at80.actual_coverage.min(),
            "actual_coverage_80_max": at80.actual_coverage.max(),
            "normalized_partial_aurc_mean": person_aurc.normalized_partial_aurc.mean(),
            "normalized_partial_aurc_min": person_aurc.normalized_partial_aurc.min(),
            "normalized_partial_aurc_max": person_aurc.normalized_partial_aurc.max(),
            "max_rejection_share": rejection_share.max(),
            "concentration_ok": concentration_ok,
        })
    summary = pd.DataFrame(summaries).sort_values(
        ["relative_risk_reduction_80_mean", "improved_participants"], ascending=False)
    summary.to_csv(TABLES / "selective_gate_summary.csv", index=False)
    best = summary.iloc[0]
    result = {"best_gate": str(best.gate),
              "relative_risk_reduction_80_mean": float(best.relative_risk_reduction_80_mean),
              "improved_participants": int(best.improved_participants),
              "actual_coverage_80_mean": float(best.actual_coverage_80_mean),
              "actual_coverage_80_range": [float(best.actual_coverage_80_min),
                                           float(best.actual_coverage_80_max)],
              "normalized_partial_aurc_mean": float(best.normalized_partial_aurc_mean),
              "normalized_partial_aurc_range": [float(best.normalized_partial_aurc_min),
                                                  float(best.normalized_partial_aurc_max)],
              "aurc_definition": "Trapezoidal mean risk over the observed coverage span induced by frozen training-OOF thresholds at target coverages 0.60-1.00",
              "max_rejection_share": float(best.max_rejection_share),
              "concentration_ok": bool(best.concentration_ok),
              "criterion_3_selective": bool(
                  best.relative_risk_reduction_80_mean >= 0.2 and
                  best.improved_participants >= 4 and best.concentration_ok)}
    (RESULTS / "selective_summary.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8")
    go_no_go_path = RESULTS / "go_no_go.json"
    if go_no_go_path.exists():
        go_no_go = json.loads(go_no_go_path.read_text(encoding="utf-8"))
        go_no_go["criterion_3_selective"] = result["criterion_3_selective"]
        go_no_go["selective_best_gate"] = result["best_gate"]
        go_no_go["selective_risk_reduction_80"] = result["relative_risk_reduction_80_mean"]
        go_no_go_path.write_text(json.dumps(go_no_go, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
