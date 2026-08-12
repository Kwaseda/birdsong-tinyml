# Data preprocessing

How the training dataset was assembled, and what the choices cost.

## Sources

| Dataset | Contents | Licence |
|---|---|---|
| [Bird Song Data Set](https://www.kaggle.com/datasets/vinayshanbhag/bird-song-data-set) | 5,422 clips, 5 North American species, sourced from xeno-canto | CC BY-NC-SA 4.0 |
| [FSC22](https://www.kaggle.com/datasets/irmiot22/fsc22-dataset) | 27 environmental sound categories | see dataset page |

Neither is redistributed in this repository.

## Pipeline

Run in this order. Each script takes its paths as arguments.

```bash
python data_prep/organize_dataset.py --source <kaggle_birdsong_dir> --output organized_data
python data_prep/analyze_fsc22.py    --metadata "<fsc22>/Metadata V1.0 FSC22.csv"
python data_prep/extract_noise_data.py --metadata <csv> --audio <dir> --output organized_data/noise
python data_prep/verify_complete_dataset.py --data organized_data
python data_prep/curate_data_v2.py --input organized_data --output curated_data_v2
```

### 1. Sort bird clips by species

The Kaggle release keeps every clip in one directory with a metadata CSV. Edge Impulse infers
labels from folder names, so clips are copied into per-species folders and renamed
`<species>-<recording_id>-<segment>.wav`.

The recording ID is preserved on purpose. Clips are segments cut from longer xeno-canto
recordings, so the ID is what makes it possible later to split train and test by recording
instead of by clip. That matters more than it first appears — see *Known issues*.

### 2. Choose the noise categories

A classifier trained only on species has no way to output "no bird here"; it must assign every
input to some species. A negative class gives it that option.

Sixteen of FSC22's 27 categories were selected: weather (rain, wind, thunderstorm, water drops),
forest and wildlife (silence, tree falling, insect, frog, squirrel), human activity (footsteps,
speaking, whistling) and mechanical (vehicle engine, helicopter, fire, generator).

`BirdChirping` and `WingFlaping` were excluded — they are what the model is supposed to detect.
`Whistling` was kept deliberately: it is acoustically close to bird song and is the most useful
hard negative available.

### 3. Standardise the audio

Noise clips are resampled to 22,050 Hz mono, 16-bit PCM WAV, matching the bird song clips.
One consistent format across classes is what Edge Impulse expects on upload.

Note that Edge Impulse resamples again to 16 kHz during feature extraction, so 22,050 Hz is an
intermediate format, not the rate the model sees.

### 4. Reduce to the deployed dataset

The six-class model overflowed the flash on the target board. Cutting the number of classes was
one of the changes made to fit; `curate_data_v2.py` produces the intermediate four-class set.

**The deployed model has three classes, not four.** `curate_data_v2.py` keeps American Robin,
Northern Cardinal and Song Sparrow, but `model_metadata.h` reports
`EI_CLASSIFIER_LABEL_COUNT = 3`, and the final report names only American Robin, Song Sparrow and
noise. Northern Cardinal was dropped after this script ran, inside Edge Impulse, and that step was
never written back into the code. The script therefore documents an intermediate state rather than
the deployed dataset — worth knowing before rerunning it and expecting the deployed result.

| Class | Clips | Distinct recordings | Clips per recording |
|---|---|---|---|
| american_robin | 300 | 77 | 3.9 |
| northern_cardinal | 300 | 87 | 3.4 |
| song_sparrow | 300 | 122 | 2.5 |
| noise | 300 | 4 categories | 75 |

Noise was narrowed to rain, wind, silence and water drops.

## Known issues

These affect how the reported accuracy should be read.

**Recording-level leakage.** With 2.5–3.9 clips per source recording and a random clip-level
train/test split, segments of the same recording end up on both sides of the split — same bird,
same microphone, same background, same day. The model can score well by recognising recording
conditions rather than species, so the reported accuracy is likely optimistic. The correct
protocol groups by recording ID. It was not used here.

**The negative class is four categories wide.** Narrowing from sixteen to four removed every
human and mechanical sound. The deployed model has never heard speech, footsteps or an engine, and
has no basis for rejecting them — it will most likely force them into one of the three classes.
The twelve dropped categories are still in `organized_data/noise/` and are the natural held-out
set for measuring this.

**Species do not match the deployment context.** All three are North American, which sits oddly
with a motivation framed around Nordic monitoring.

**Clip durations are not uniform.** Bird clips are three seconds; FSC22 clips vary. Edge Impulse
pads or crops to the window length, so some noise windows contain padding rather than sound.
