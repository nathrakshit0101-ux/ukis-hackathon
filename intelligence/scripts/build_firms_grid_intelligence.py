
import pandas as pd
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "firms_uttarakhand_source_aware_recurrence.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "processed"
    / "firms_uttarakhand_grid_intelligence.csv"
)

SP_SOURCE = "VIIRS_NOAA21_SP"
NRT_SOURCE = "VIIRS_NOAA21_NRT"

REQUIRED_COLUMNS = {
    "grid_id",
    "data_source",
    "total_observations",
    "detected_month_count",
    "interpretation",
}


def prepare_source(data, source, prefix, source_columns):
    subset = data.loc[
        data["data_source"] == source
    ].copy()

    subset = subset.drop(
        columns=["data_source", "interpretation"],
        errors="ignore"
    )

    if subset.empty:
        return pd.DataFrame(
            columns=[
                "grid_id",
                *[
                    f"{prefix}_{column}"
                    for column in source_columns
                    if column != "grid_id"
                ],
            ]
        )

    if subset["grid_id"].duplicated().any():
        raise ValueError(
            f"Duplicate grid IDs found for {source}."
        )

    return subset.rename(
        columns={
            column: f"{prefix}_{column}"
            for column in subset.columns
            if column != "grid_id"
        }
    )


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    data = pd.read_csv(INPUT_FILE, low_memory=False)

    missing = REQUIRED_COLUMNS - set(data.columns)
    if missing:
        raise ValueError(
            f"Missing required recurrence columns: {sorted(missing)}"
        )

    if data["grid_id"].isna().any():
        raise ValueError("Missing grid IDs in recurrence data.")

    unexpected_sources = (
        set(data["data_source"].dropna().unique())
        - {SP_SOURCE, NRT_SOURCE}
    )

    if unexpected_sources:
        raise ValueError(
            f"Unexpected data sources: {sorted(unexpected_sources)}"
        )

    if data["data_source"].isna().any():
        raise ValueError("Missing data_source values.")

    for column in [
        "total_observations",
        "detected_month_count",
    ]:
        data[column] = pd.to_numeric(
            data[column], errors="raise"
        )

        if (data[column] < 0).any():
            raise ValueError(
                f"Negative values found in {column}."
            )

    source_columns = [
        column for column in data.columns
        if column not in {"data_source", "interpretation"}
    ]

    sp = prepare_source(
        data, SP_SOURCE, "sp", source_columns
    )

    nrt = prepare_source(
        data, NRT_SOURCE, "nrt", source_columns
    )

    result = sp.merge(
        nrt,
        on="grid_id",
        how="outer",
        validate="one_to_one",
    )

    if result["grid_id"].duplicated().any():
        raise ValueError("Combined grid IDs are not unique.")

    numeric_columns = [
        column
        for column in result.columns
        if column.startswith(("sp_", "nrt_"))
        and pd.api.types.is_numeric_dtype(result[column])
    ]

    result[numeric_columns] = (
        result[numeric_columns].fillna(0)
    )

    for column in [
        "sp_total_observations",
        "nrt_total_observations",
        "sp_detected_month_count",
        "nrt_detected_month_count",
    ]:
        if column not in result.columns:
            result[column] = 0

    result["historical_sp_detection"] = (
        result["sp_total_observations"] > 0
    )

    result["recent_nrt_detection"] = (
        result["nrt_total_observations"] > 0
    )

    result["sp_nrt_spatial_overlap"] = (
        result["historical_sp_detection"]
        & result["recent_nrt_detection"]
    )

    result["evidence_category"] = "No source record"

    result.loc[
        result["historical_sp_detection"],
        "evidence_category"
    ] = "Historical SP detections"

    result.loc[
        result["recent_nrt_detection"],
        "evidence_category"
    ] = "NRT detections"

    result.loc[
        result["sp_nrt_spatial_overlap"],
        "evidence_category"
    ] = "Historical SP and NRT detections"

    result["interpretation"] = (
        "Satellite thermal detection evidence only; "
        "not a verified fire incident or calibrated "
        "fire-risk prediction."
    )

    result = result.sort_values(
        [
            "sp_nrt_spatial_overlap",
            "nrt_total_observations",
            "sp_detected_month_count",
        ],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    # Compare output totals with the actual input data.
    expected_sp = int(
        data.loc[
            data["data_source"] == SP_SOURCE,
            "total_observations",
        ].sum()
    )

    expected_nrt = int(
        data.loc[
            data["data_source"] == NRT_SOURCE,
            "total_observations",
        ].sum()
    )

    actual_sp = int(result["sp_total_observations"].sum())
    actual_nrt = int(result["nrt_total_observations"].sum())

    if actual_sp != expected_sp:
        raise ValueError(
            f"SP total mismatch: expected {expected_sp}, got {actual_sp}"
        )

    if actual_nrt != expected_nrt:
        raise ValueError(
            f"NRT total mismatch: expected {expected_nrt}, got {actual_nrt}"
        )

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    result.to_csv(OUTPUT_FILE, index=False)

    print("=" * 70)
    print("VANDRISHTI AI - COMBINED GRID INTELLIGENCE")
    print("=" * 70)

    print("\nGrid cells:", len(result))

    print("\nSOURCE TOTALS")
    print("SP observations:", actual_sp)
    print("NRT observations:", actual_nrt)

    print("\nEVIDENCE CATEGORIES")
    print(
        result["evidence_category"]
        .value_counts()
        .to_string()
    )

    print("\nTOP 10 GRID CELLS WITH NRT DETECTIONS")

    print(
        result.loc[
            result["recent_nrt_detection"]
        ].head(10)[
            [
                "grid_id",
                "sp_detected_month_count",
                "nrt_detected_month_count",
                "sp_total_observations",
                "nrt_total_observations",
                "evidence_category",
            ]
        ].to_string(index=False)
    )

    print("\nVALIDATION")
    print("Unique grid IDs:", result["grid_id"].is_unique)
    print("SP total preserved:", actual_sp == expected_sp)
    print("NRT total preserved:", actual_nrt == expected_nrt)

    print("\nOutput:", OUTPUT_FILE)


if __name__ == "__main__":
    main()
