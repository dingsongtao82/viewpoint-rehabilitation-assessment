import pandas as pd


def parse_labels(row) -> set[str]:
    labels = set()
    if pd.notna(row.error_description) and row.error_description:
        labels.add(str(row.error_description))
    if pd.notna(row.additional_errors) and row.additional_errors:
        labels.update(x.strip() for x in str(row.additional_errors).split(",") if x.strip())
    return labels


def physical_id(row) -> str:
    return f"{row.video_id}|{int(row.person_orientation)}|{int(row.repetition_number)}"


def add_ids(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    result["physical_id"] = [physical_id(row) for row in result.itertuples(index=False)]
    result["is_correct"] = (result["correctness_score"] == 1).astype(int)
    return result
