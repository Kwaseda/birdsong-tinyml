"""Cut the full dataset down to the three classes that were actually deployed.

The first model trained on six classes overflowed the flash on the Arduino Nano
33 BLE Sense. Reducing the number of classes was one of the changes made to fit
the memory budget: fewer classes allow a smaller output layer and a smaller
network overall.

Two decisions here are worth stating plainly, because both cost something:

1. Three bird species were kept out of five. American Robin, Northern Cardinal
   and Song Sparrow have the most clips and the most distinct source recordings.
2. The noise class was narrowed from sixteen FSC22 categories to four. This is
   the more consequential choice — the deployed model has never heard speech,
   footsteps, engines or insects, so it has no basis for rejecting them. The
   twelve dropped categories remain in the source folder and are the obvious
   held-out set for testing how the model responds to unfamiliar noise.

Sampling is random, so ``--seed`` is exposed to keep runs reproducible.

Usage:
    python curate_data_v2.py --input organized_data --output curated_data_v2
"""

import argparse
import random
import shutil
from pathlib import Path

CLIPS_PER_SPECIES = 300
CLIPS_PER_NOISE_CATEGORY = 75

SPECIES = ["american_robin", "northern_cardinal", "song_sparrow"]
NOISE_CATEGORIES = ["rain", "wind", "silence", "waterdrops"]


def sample_clips(source_dir: Path, dest_dir: Path, count: int, prefix: str = "") -> int:
    """Copy up to ``count`` randomly chosen clips, optionally filtered by prefix.

    Copies everything available when the folder holds fewer clips than requested,
    rather than failing, so a partial dataset still produces a usable result.
    """
    candidates = [
        path
        for path in source_dir.glob("*.wav")
        if not prefix or path.name.startswith(prefix)
    ]
    selected = random.sample(candidates, min(count, len(candidates)))

    dest_dir.mkdir(parents=True, exist_ok=True)
    for path in selected:
        shutil.copy2(path, dest_dir / path.name)

    return len(selected)


def curate(input_dir: Path, output_dir: Path) -> dict[str, int]:
    """Build the reduced dataset. Returns clips written per class folder."""
    counts: dict[str, int] = {}

    for species in SPECIES:
        source = input_dir / species
        if not source.is_dir():
            print(f"Missing species folder: {source}")
            continue
        counts[species] = sample_clips(source, output_dir / species, CLIPS_PER_SPECIES)

    noise_source = input_dir / "noise"
    if noise_source.is_dir():
        total = 0
        for category in NOISE_CATEGORIES:
            total += sample_clips(
                noise_source,
                output_dir / "noise",
                CLIPS_PER_NOISE_CATEGORY,
                prefix=f"noise-{category}-",
            )
        counts["noise"] = total
    else:
        print(f"Missing noise folder: {noise_source}")

    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("organized_data"),
        help="Full dataset produced by organize_dataset.py and extract_noise_data.py",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("curated_data_v2"),
        help="Destination for the reduced dataset",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed, so the same clips are selected on every run",
    )
    args = parser.parse_args()

    random.seed(args.seed)
    counts = curate(args.input, args.output)

    for name in sorted(counts):
        print(f"{name:<24}{counts[name]:>5} clips")
    print(f"{'total':<24}{sum(counts.values()):>5} clips -> {args.output}")


if __name__ == "__main__":
    main()
