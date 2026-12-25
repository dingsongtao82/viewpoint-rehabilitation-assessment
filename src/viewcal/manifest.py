from __future__ import annotations

import json
import unittest

import pandas as pd

from .paths import FIGURES, RESULTS, ROOT, TABLES, ensure_output_dirs


def main():
    ensure_output_dirs()
    statistical = json.loads(
        (RESULTS / "statistical_summary.json").read_text(encoding="utf-8"))
    selective = json.loads(
        (RESULTS / "selective_summary.json").read_text(encoding="utf-8"))
    go_no_go = json.loads(
        (RESULTS / "go_no_go.json").read_text(encoding="utf-8"))
    robustness = pd.read_csv(TABLES / "robustness_gain_summary.csv")
    temporal_path = RESULTS / "temporal_statistical_summary.json"
    temporal_experiment_path = RESULTS / "temporal_experiment_summary.json"
    temporal = None
    temporal_experiment = None
    if temporal_path.exists() and temporal_experiment_path.exists():
        temporal = json.loads(temporal_path.read_text(encoding="utf-8"))
        temporal_experiment = json.loads(
            temporal_experiment_path.read_text(encoding="utf-8"))
    reliability_paths = {
        "statistical_summary": RESULTS / "reliability_statistical_summary.json",
        "experiment_summary": RESULTS / "reliability_experiment_summary.json",
        "sector_statistical_summary": (
            RESULTS / "reliability_sector_statistical_summary.json"),
        "sector_experiment_summary": (
            RESULTS / "reliability_sector_experiment_summary.json"),
    }
    reliability = {
        name: json.loads(path.read_text(encoding="utf-8"))
        for name, path in reliability_paths.items() if path.exists()
    }
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    table_files = sorted(
        path for path in TABLES.glob("*.csv")
        if not path.name.startswith(
            ("temporal_smoke_", "reliability_smoke_")))
    figure_files = sorted(FIGURES.glob("*.pdf"))
    paper_files = [
        ROOT / "paper" / "manuscript.md",
        ROOT / "paper" / "supplementary_material.md",
        ROOT / "paper" / "references.md",
        ROOT / "paper" / "cover_letter_bspc.md",
    ]
    missing_paper_files = [path for path in paper_files if not path.exists()]
    if missing_paper_files:
        raise FileNotFoundError(
            "Missing required paper files: " +
            ", ".join(str(path) for path in missing_paper_files))
    relative_paths = lambda paths: [path.relative_to(ROOT).as_posix() for path in paths]
    output = {
        "paper_markdown_files": len(paper_files),
        "paper_files": relative_paths(paper_files),
        "pdf_figures": len(figure_files),
        "figure_files": relative_paths(figure_files),
        "valid_csv_tables": len(table_files),
        "valid_csv_table_files": relative_paths(table_files),
        "discovered_tests": suite.countTestCases(),
        "primary_gain": statistical["macro_ap_gain_mean"],
        "primary_ci95": statistical["macro_ap_gain_ci95_hierarchical_bootstrap"],
        "positive_participants": statistical["positive_participants"],
        "exact_sign_p": statistical["exact_two_sided_sign_p"],
        "intended_only_gain": statistical["intended_only_retrained_gain_mean"],
        "intended_only_ci95": statistical["intended_only_retrained_gain_ci95"],
        "task_bh_significant": statistical["task_comparisons_bh_significant"],
        "orientation_summary": {
            "participant_mean_median_ae": go_no_go["angle_participant_mean_median_ae"],
            "participant_mean_within_15": go_no_go["angle_participant_mean_within_15"],
            "pooled_median_ae_descriptive": go_no_go["angle_pooled_median_ae_descriptive"],
            "pooled_within_15_descriptive": go_no_go["angle_pooled_within_15_descriptive"],
        },
        "selective": selective,
        "robustness_conditions": robustness.to_dict(orient="records"),
        "temporal_extension": {
            "statistical_summary": temporal,
            "experiment_summary": temporal_experiment,
        } if temporal is not None else None,
        "reliability_extension": reliability,
        "criteria": {
            "angle": go_no_go["criterion_1_angle"],
            "detection": go_no_go["criterion_2_detection"],
            "selective": go_no_go["criterion_3_selective"],
            "full_self_diagnosis_claim": bool(
                go_no_go["criterion_1_angle"] and
                go_no_go["criterion_2_detection"] and
                go_no_go["criterion_3_selective"]),
        },
        "submission_blockers": [
            "Verify and retain the institutional determination's official committee name, exact wording, date, and reference number if issued; obtain written clarification from the dataset custodians regarding original ethics review, consent, and RGB public release",
            "Obtain both authors' approval of the final author order, affiliations, corresponding-author details, and CRediT statement; confirm that the generative-AI statement lists every AI tool actually used and matches journal policy",
            "Recheck current Chinese Academy of Sciences warning-list status on submission date",
            "Update Scopus/Web of Science literature search before submission",
            "Recheck preprint publication status immediately before submission",
            "Verify arXiv:2606.17615 metadata and decide whether to cite SkillMoV as the mixture-of-view routing boundary",
            "Archive code and generated results with a persistent DOI",
        ],
    }
    (RESULTS / "final_manifest.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
