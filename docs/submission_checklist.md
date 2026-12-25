# Submission blockers and checklist

## Blocking items

- Retain the written determination from the Nanjing Institute of Technology reviewing body that the present secondary analysis is exempt from formal ethical review and does not require additional written informed consent; verify its official English committee name, exact wording, date, and reference number if issued.
- Obtain written clarification from the REHAB26-ViewAngles custodians regarding the original ethics-review determination, participant consent, and authorization for public release of RGB recordings. The accessible paper and dataset record do not state these details.
- Confirm that the final author order, affiliations, corresponding-author details, and CRediT statement are approved by both authors.
- Confirm that the generative-AI statement lists every AI tool actually used and matches the target journal's policy.
- Recheck the target journal in the author's institutionally recognized current Chinese Academy of Sciences warning system on the submission date.
- Run an updated Scopus/Web of Science search immediately before submission for work combining viewpoint estimation, error-specific rehabilitation assessment, calibration, and abstention.
- Recheck publication status for references 2, 3, 5, and 10 immediately before submission; their author metadata was verified through the arXiv API on 2026-12-25.
- [x] Code and generated tables are archived in a public repository with a version DOI: https://github.com/dingsongtao82/viewpoint-rehabilitation-assessment (release v0.3.1: https://github.com/dingsongtao82/viewpoint-rehabilitation-assessment/releases/tag/v0.3.1), Zenodo record https://zenodo.org/records/25632169, version DOI https://doi.org/10.5281/zenodo.25632169, concept DOI https://doi.org/10.5281/zenodo.25632168, released 2026-12-25. The CC BY-NC dataset is not redistributed.

## Scientific checks

- Describe the source sample as five volunteers; the source does not establish that they were patients or healthy volunteers.
- Treat five participants as the independent generalization units; never describe 4,995 camera observations as independent participants or executions.
- Keep synchronized views of one physical repetition in the same split.
- State that world landmarks are monocular model estimates, not calibrated room coordinates or motion-capture ground truth.
- Report the failed selective-prediction criterion and failed unseen-sector stress test.
- Do not claim arbitrary unknown-viewpoint generalization, clinical validity, safety, or therapist replacement.
- Keep the post hoc sector experiment labeled post hoc.

## Files to submit

- `paper/manuscript.md`, converted to the selected journal template
- Five PDF figures from `results/figures/`
- Supplementary tables from `results/tables/`
- Locked analysis plan from `docs/analysis_plan.md`
- Data-audit report and source hashes from `results/data_audit.json`
- Reporting checklist required by the selected journal
- Cover letter tailored to the selected journal
