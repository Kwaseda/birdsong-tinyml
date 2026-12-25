# birdsong-tinyml

A 3-class bird song classifier running entirely on an **Arduino Nano 33 BLE Sense** — 
no phone, no Raspberry Pi, no network. An int8 model of about 63.5 KB, a 25,088-byte tensor
arena and roughly 30 ms per inference (Edge Impulse's figures; see below).

---

## Why run this on a microcontroller at all

Acoustic biodiversity monitoring means leaving recorders in forests for months. The hard
constraint is not accuracy — it is energy. A node that streams audio has to power a radio
continuously and move megabytes per hour. A node that classifies on-device transmits a
label: a few bytes per detection, radio mostly asleep.

Existing bird classifiers (BirdNET and similar) are excellent and well beyond what this does,
but they assume a phone or a single-board computer. This project asks a narrower question:

> **How far down the hardware ladder can a usable bird classifier go, and what exactly do you
> lose on the way?**

The answer here is a Cortex-M4F with 256 KB of RAM and a MEMS microphone — roughly a €25 board.

---

## What it does

Classifies live audio from the board's onboard microphone into three classes, with per-class
RGB-LED feedback:

| Class | LED |
|---|---|
| American Robin | one colour |
| Song Sparrow | one colour |
| Noise / no bird | one colour |

Inference runs continuously on 3-second windows, sliced 8× so the classification updates every
375 ms rather than once every three seconds.

## Deployed model

Read from the generated firmware and Edge Impulse's build estimates. None of these figures was
measured on the board itself; that is part of v2.

| Property | Value |
|---|---|
| Target | Arduino Nano 33 BLE Sense (nRF52840, Cortex-M4F) |
| Input | 16 kHz mono, 3 s window (48,000 samples) |
| Features | Mel-filterbank energies → 298 × 40 spectrogram (11,920 values) |
| Model | 1D CNN over time (40 mel bands as channels): conv 8 → conv 16 → dense 20 → 3 |
| Parameters | **25,451**, counted from the int8 weight arrays in the shipped model |
| Precision | **INT8** (input, weights and output) |
| Runtime | Edge Impulse **EON compiler**: the model is compiled to C++, so no TFLite Micro interpreter runs on the board (`EI_CLASSIFIER_COMPILED = 1`) |
| Flash | **63.5 KB** (Edge Impulse estimate for the model, not the whole sketch) |
| RAM (tensor arena) | **25,088 bytes** set in the compiled model (`kTensorArenaSize`), not measured |
| Latency | ~30 ms per inference (Edge Impulse estimate) |
| Confidence threshold | 0.6 — below this, the prediction is reported as uncertain |
| Test accuracy | **85%** (train 93.5%, AUC 0.98, weighted F1 0.94) — *see Known limitations* |

Per-class test accuracy: noise 87.0%, American Robin 83.3%, Song Sparrow 76.7%. Cross-species
confusion stays below 7% — errors mostly land in the uncertain bucket rather than on the wrong
species, which is the right way round for a monitoring application.

The RAM figure depends on where you read it. The final report states 30.4 KB, Edge Impulse's
estimate. The compiled model sets a 25,088-byte tensor arena. `model_metadata.h` also lists 33,606
bytes, which I quoted here before, but this build doesn't use that value. None of them was measured
on the board, and the flash and latency figures are Edge Impulse estimates too.

**The optimisation story:** the first architecture that trained well did not fit. Edge Impulse's
default network (three convolutional layers and two dense layers) overflowed the board's 1 MB of
flash by about 721 KB. Getting to a deployable model took two things: cutting the network down to
two small convolutional layers and one 20-unit dense layer, and INT8 post-training quantization.
The 721 KB is how far the first build overshot, and the 63.5 KB is Edge Impulse's estimate for the
final model alone, so the two are not a before-and-after pair and I don't quote a reduction factor.
The accuracy cost of the reduction is not separately measured in this version; see below.

## Honest scope of my contribution

This version was built with **Edge Impulse**. I chose the classes, built and curated the dataset,
selected the DSP block and its parameters, designed and cut down the network architecture,
diagnosed the flash overflow, and deployed and tested the result on hardware.

**Edge Impulse performed the quantization and compiled the model to C++ with its EON compiler.** I did not
write the quantization code, and this repository does not contain a size-versus-accuracy
sweep, a PTQ-versus-QAT comparison, or a pruning study. Those are the subject of v2 (below).

I would rather state that plainly than imply an optimisation pipeline I did not write.

## Known limitations

Two are significant enough that the headline accuracy should be read with them in mind.

**1. The 85% is very likely optimistic — recording-level leakage.**
The clips are 3-second segments cut from longer xeno-canto recordings. In the curated set there
are ~2.5–3.9 clips per source recording (300 clips from 77–122 recordings per class). The
train/test split was random *over clips*, so segments of the same recording — same bird, same
microphone, same background, same day — appear on both sides of the split. A model can score
well by recognising recording conditions rather than species. The correct protocol is to split
by **recording ID**, so no recording straddles the boundary. That is not done here.

**2. The negative class is four categories wide.**
The final "noise" class was curated down to rain, wind, silence and water drops. The model has
never heard speech, footsteps, engines, insects or frogs — all of which were available in the
source data and were dropped.

The firmware does apply a 0.6 confidence threshold, and predictions below it are reported as
uncertain rather than forced into a class — the test-set confusion matrix shows 10–15% of samples
landing there, which is the intended failure mode. But a threshold only helps if unfamiliar sounds
produce low confidence, and that was never tested against the twelve noise categories the model
has never heard. There is no open-set rejection beyond the threshold.

**3. Domain shift between training and deployment.**
Training audio is xeno-canto field recordings, mostly from directional microphones. Deployment
audio comes from a PDM MEMS microphone on a bare development board. The size of that gap is not
measured here.

**4. Three classes, North American species.**
The dataset supports five species; three were kept to fit the memory budget. The species are
North American, which is a poor match for the Nordic deployment context the motivation implies.

## Repository layout

```
birdsong-tinyml/
├── data_prep/        # dataset assembly and curation scripts (Python)
│   ├── organize_dataset.py       # xeno-canto bird songs → per-species folders
│   ├── extract_noise_data.py     # FSC22 environmental sounds → noise class
│   ├── analyze_fsc22.py          # category selection for the noise class
│   ├── curate_data_v2.py         # cut to 3 species + 4 noise categories
│   └── verify_complete_dataset.py
├── firmware/
│   ├── ei-...-1.0.4.zip          # Edge Impulse Arduino library export
│   └── bird_classifier_led/      # the sketch that runs on the board
├── docs/             # preprocessing documentation, training notes, final report
└── README.md
```

## Data

Not committed — roughly 1.5 GB.

| Source | Use | Licence |
|---|---|---|
| [Bird Song Data Set](https://www.kaggle.com/datasets/vinayshanbhag/bird-song-data-set) (xeno-canto) | 5 species, 5,422 clips | CC BY-NC-SA 4.0 |
| [FSC22](https://www.kaggle.com/datasets/irmiot22/fsc22-dataset) | 16 environmental categories, 1,200 clips | see dataset page |

All audio standardised to mono, 16-bit PCM WAV. Run the scripts in `data_prep/` in the order
listed above to reproduce the dataset — [`docs/data-preprocessing.md`](docs/data-preprocessing.md)
has the commands and the reasoning behind each step.

## Running it

**On hardware.** Import `firmware/ei-bird-song-classifer-arduino-1.0.4.zip` into the Arduino IDE
(*Sketch → Include Library → Add .ZIP Library*), then open
`firmware/bird_classifier_led/bird_classifier_led.ino`, select the Nano 33 BLE Sense, and flash.

The sketch is not the stock Edge Impulse example. It adds the LED mapping and the 0.6 confidence
threshold, and it overrides `EI_CLASSIFIER_SLICES_PER_MODEL_WINDOW` to 8 before including the
inferencing header — the library default of 4 does not apply.

**Retraining.** [`docs/training-configuration.md`](docs/training-configuration.md) documents the
impulse — window size, MFE parameters and network settings — with every value read back from the
generated `model_metadata.h` rather than from notes.

## v2 — what this becomes next

The limitations above are the roadmap. v2 replaces the Edge Impulse pipeline with a Python one
I own end to end, to answer the questions this version cannot:

- Recording-level grouped splitting, and the honest accuracy that results
- A measured compression frontier: FP32 → dynamic-range → INT8 PTQ → INT8 QAT, plus structured
  pruning, each row reporting size, accuracy and on-device latency
- Flash, RAM and latency read off the device rather than from a report
- Evaluation against the 12 noise categories the model has never heard
- The microphone domain-shift gap, measured

## Licence

My own code in `data_prep/` and the documentation are MIT licensed, see [LICENSE](LICENSE).
You can use, change and share them if you keep the copyright notice.

MIT does not cover these:

- `firmware/bird_classifier_led/bird_classifier_led.ino` is adapted from an Edge Impulse
  example and stays under Apache 2.0, as its header says.
- `firmware/ei-bird-song-classifer-arduino-1.0.4.zip` was generated by Edge Impulse. It is
  under Edge Impulse's terms and the licences named in its files. Check them before you reuse it.
- The audio is not in this repository and belongs to its original sources. The Bird Song Data
  Set is CC BY-NC-SA 4.0, so treat the trained model as non-commercial.

---

*Built for the Industrial AI track, MSc Applied AI, Luleå University of Technology.*
