"""Sort the xeno-canto bird song dataset into one folder per species.

The Kaggle release ships every clip in a single ``wavfiles/`` directory with a
metadata CSV mapping filename to species. Edge Impulse infers labels from the
folder name, so the clips have to be split by species before upload.

Filenames become ``<species>-<original_id>.wav``. The original ID is kept
because it encodes the source xeno-canto recording, which later stages need in
order to split train and test by recording rather than by clip.

Usage:
    python organize_dataset.py --source <kaggle_dir> --output organized_data
"""

import argparse
import shutil
from pathlib import Path

import pandas as pd

METADATA_FILE = "bird_songs_metadata.csv"
AUDIO_SUBDIR = "wavfiles"
SPECIES_COLUMN = "name"
FILENAME_COLUMN = "filename"


def to_snake_case(species: str) -> str:
    """Convert a species name to a folder-safe label.

    "Bewick's Wren" becomes "bewicks_wren". Apostrophes are dropped rather than
    replaced so the label matches the naming Edge Impulse expects.
    """
    return species.replace("'", "").replace(" ", "_").lower()


def organize(source_dir: Path, output_dir: Path) -> dict[str, int]:
    """Copy each clip into a per-species folder.

    Returns a mapping of species name to the number of clips copied. Clips
    listed in the metadata but missing from disk are reported and skipped.
    """
    metadata = pd.read_csv(source_dir / METADATA_FILE)
    audio_dir = source_dir / AUDIO_SUBDIR
    counts: dict[str, int] = {}
    missing = 0

    for _, row in metadata.iterrows():
        species = row[SPECIES_COLUMN]
        source_path = audio_dir / row[FILENAME_COLUMN]

        if not source_path.exists():
            missing += 1
            continue

        label = to_snake_case(species)
        species_dir = output_dir / label
        species_dir.mkdir(parents=True, exist_ok=True)

        shutil.copy2(source_path, species_dir / f"{label}-{source_path.stem}.wav")
        counts[species] = counts.get(species, 0) + 1

    if missing:
        print(f"Skipped {missing} clips listed in metadata but not found on disk.")

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        required=True,
        help="Kaggle dataset directory containing the metadata CSV and wavfiles/",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("organized_data"),
        help="Destination for the per-species folders",
    )
    args = parser.parse_args()

    counts = organize(args.source, args.output)

    for species in sorted(counts):
        print(f"{to_snake_case(species):<24} {counts[species]:>5} clips")
    print(f"{'total':<24} {sum(counts.values()):>5} clips -> {args.output}")


if __name__ == "__main__":
    main()
