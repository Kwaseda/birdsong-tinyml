"""Check that the organised dataset is complete before training.

Confirms every expected class folder exists, counts the clips in each, and
reports how many distinct source recordings those clips came from.

The recording count matters more than the clip count. Clips are three-second
segments cut from longer xeno-canto recordings, so several clips can share one
recording. A random clip-level train/test split then places segments of the
same recording on both sides, and the model can score well by recognising
recording conditions instead of species. The number of distinct recordings is
the real sample size.

Usage:
    python verify_complete_dataset.py --data organized_data
"""

import argparse
from pathlib import Path

EXPECTED_CLASSES = [
    "american_robin",
    "bewicks_wren",
    "northern_cardinal",
    "northern_mockingbird",
    "song_sparrow",
    "noise",
]


def recording_id(clip_name: str) -> str:
    """Extract the source recording ID from a clip filename.

    Clips are named ``<class>-<recording_id>-<segment_index>.wav``, so
    ``american_robin-103059-14.wav`` came from xeno-canto recording 103059.
    """
    parts = clip_name.split("-")
    return parts[1] if len(parts) > 2 else clip_name


def verify(data_dir: Path, classes: list[str]) -> bool:
    """Report per-class counts. Returns False if any class folder is missing."""
    missing = [name for name in classes if not (data_dir / name).is_dir()]
    total_clips = 0

    print(f"{'class':<24}{'clips':>8}{'recordings':>13}{'clips/rec':>11}")
    for name in classes:
        class_dir = data_dir / name
        if not class_dir.is_dir():
            print(f"{name:<24}{'MISSING':>8}")
            continue

        clips = list(class_dir.glob("*.wav"))
        recordings = {recording_id(clip.name) for clip in clips}
        total_clips += len(clips)
        ratio = len(clips) / len(recordings) if recordings else 0
        print(f"{name:<24}{len(clips):>8}{len(recordings):>13}{ratio:>11.1f}")

    print(f"{'total':<24}{total_clips:>8}")

    if missing:
        print(f"\nMissing class folders: {', '.join(missing)}")

    return not missing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("organized_data"),
        help="Directory containing one folder per class",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=EXPECTED_CLASSES,
        help="Class folder names to check",
    )
    args = parser.parse_args()

    raise SystemExit(0 if verify(args.data, args.classes) else 1)


if __name__ == "__main__":
    main()
