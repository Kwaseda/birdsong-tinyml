"""Summarise the FSC22 environmental sound dataset before selecting a noise class.

FSC22 ships 27 sound categories. Only a subset belongs in the negative class for
a bird classifier: categories that plausibly occur in bird habitat, minus any
containing bird vocalisations. This script prints the categories and their
counts so that selection can be made from the data rather than from memory.

Usage:
    python analyze_fsc22.py --metadata "<path>/Metadata V1.0 FSC22.csv"
"""

import argparse
from pathlib import Path

import pandas as pd

CLASS_COLUMN = "Class Name"
FILENAME_COLUMN = "Dataset File Name"


def summarise(metadata_path: Path, examples: int = 3) -> None:
    """Print per-category clip counts and a few example filenames."""
    metadata = pd.read_csv(metadata_path)
    counts = metadata[CLASS_COLUMN].value_counts()

    print(f"{len(counts)} categories, {len(metadata)} clips total\n")

    for category, count in counts.items():
        sample = metadata.loc[
            metadata[CLASS_COLUMN] == category, FILENAME_COLUMN
        ].head(examples)
        print(f"{category:<20} {count:>4} clips   e.g. {', '.join(sample)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metadata",
        type=Path,
        required=True,
        help="Path to the FSC22 metadata CSV",
    )
    parser.add_argument(
        "--examples",
        type=int,
        default=3,
        help="Example filenames to show per category",
    )
    args = parser.parse_args()

    summarise(args.metadata, args.examples)


if __name__ == "__main__":
    main()
