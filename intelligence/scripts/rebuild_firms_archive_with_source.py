from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[1]

CHECKPOINT_DIR = (
    BASE_DIR / "data" / "interim" /
    "firms_archive_batches"
)

OUTPUT_FILE = (
    BASE_DIR / "data" / "raw" /
    "firms_uttarakhand_noaa21_archive_with_source.csv"
)


def main():

    print("=" * 60)
    print("VANDRISHTI AI - ARCHIVE PROVENANCE REBUILD")
    print("=" * 60)

    files = sorted(CHECKPOINT_DIR.glob("*.csv"))

    if len(files) != 275:
        raise RuntimeError(
            f"Expected 275 checkpoint files, found {len(files)}."
        )

    frames = []

    for index, file in enumerate(files, start=1):

        if file.name.startswith("VIIRS_NOAA21_SP_"):
            source = "VIIRS_NOAA21_SP"

        elif file.name.startswith("VIIRS_NOAA21_NRT_"):
            source = "VIIRS_NOAA21_NRT"

        else:
            raise ValueError(
                f"Unknown data source in filename: {file.name}"
            )

        df = pd.read_csv(file, low_memory=False)
        df["data_source"] = source

        frames.append(df)

        if index % 25 == 0:
            print(f"Processed {index}/{len(files)} checkpoints")

    archive = pd.concat(frames, ignore_index=True)

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    archive.to_csv(OUTPUT_FILE, index=False)

    print("\nREBUILD COMPLETE")
    print("Total observations:", len(archive))
    print("\nData source distribution:")
    print(archive["data_source"].value_counts().to_string())
    print("\nOutput:", OUTPUT_FILE)


if __name__ == "__main__":
    main()