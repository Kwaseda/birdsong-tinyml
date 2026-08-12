"""Build the negative ("noise") class from the FSC22 environmental sound dataset.

A classifier trained only on bird species has no way to say "no bird here" — it
must assign every input to some species. A negative class gives it that option.

Sixteen of the 27 FSC22 categories are selected: weather, forest ambience, other
animals, and human or mechanical activity, all of which occur in bird habitat.
The two bird-related categories (BirdChirping, WingFlaping) are excluded because
they are what the model is meant to detect. Whistling is kept deliberately — it
is acoustically close to bird song and is the most useful hard negative here.

All clips are resampled to match the bird song dataset and written as 16-bit
mono WAV, since Edge Impulse expects one consistent format across classes.

Usage:
    python extract_noise_data.py --metadata <csv> --audio <dir> --output organized_data/noise
"""

import argparse
from pathlib import Path

import librosa
import soundfile as sf

TARGET_SAMPLE_RATE = 22050  # Matches the xeno-canto bird song clips.
CLASS_COLUMN = "Class Name"
FILENAME_COLUMN = "Dataset File Name"

SELECTED_CATEGORIES = [
    # Weather
    "Rain",
    "Wind",
    "Thunderstorm",
    "WaterDrops",
    # Forest and other wildlife
    "Silence",
    "TreeFalling",
    "Insect",
    "Frog",
    "Squirrel",
    # Human activity
    "Footsteps",
    "Speaking",
    "Whistling",
    # Mechanical
    "VehicleEngine",
    "Helicopter",
    "Fire",
    "Generator",
]


def extract(
    metadata_path: Path,
    audio_dir: Path,
    output_dir: Path,
    categories: list[str],
) -> dict[str, int]:
    """Resample the selected FSC22 clips into the noise class folder.

    Output filenames follow ``noise-<category>-<original_id>.wav`` so the source
    category stays recoverable — later stages use it to hold categories out and
    test how the model handles noise it has never heard.

    Returns a mapping of category to clips written.
    """
    import pandas as pd

    metadata = pd.read_csv(metadata_path)
    selected = metadata[metadata[CLASS_COLUMN].isin(categories)]
    output_dir.mkdir(parents=True, exist_ok=True)

    written: dict[str, int] = {}
    failed = 0

    for _, row in selected.iterrows():
        source_path = audio_dir / row[FILENAME_COLUMN]
        category = row[CLASS_COLUMN].lower().replace(" ", "_")

        try:
            audio, _ = librosa.load(source_path, sr=TARGET_SAMPLE_RATE, mono=True)
        except Exception as error:  # Unreadable or missing clip; skip and report.
            print(f"Skipped {source_path.name}: {error}")
            failed += 1
            continue

        destination = output_dir / f"noise-{category}-{source_path.stem}.wav"
        sf.write(destination, audio, TARGET_SAMPLE_RATE, subtype="PCM_16")
        written[row[CLASS_COLUMN]] = written.get(row[CLASS_COLUMN], 0) + 1

    if failed:
        print(f"Skipped {failed} clips that could not be read.\n")

    return written


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True, help="FSC22 metadata CSV")
    parser.add_argument("--audio", type=Path, required=True, help="FSC22 audio directory")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("organized_data/noise"),
        help="Destination folder for the noise class",
    )
    args = parser.parse_args()

    written = extract(args.metadata, args.audio, args.output, SELECTED_CATEGORIES)

    for category in SELECTED_CATEGORIES:
        print(f"{category:<16}{written.get(category, 0):>5} clips")
    print(f"{'total':<16}{sum(written.values()):>5} clips -> {args.output}")


if __name__ == "__main__":
    main()
