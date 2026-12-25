# Training configuration

The Edge Impulse impulse that produced the deployed model.

Every value below is read from the generated
`firmware/.../src/model-parameters/model_metadata.h` rather than from notes, so it reflects what
is actually running on the board.

## Signal processing

| Parameter | Value | Source |
|---|---|---|
| Sample rate | 16,000 Hz | `EI_CLASSIFIER_FREQUENCY` |
| Window length | 3.0 s (48,000 samples) | `EI_CLASSIFIER_RAW_SAMPLE_COUNT` |
| Slices per window | 8 | overridden in `bird_classifier_led.ino` (library default is 4) |
| Feature block | Mel-filterbank energies (MFE) | impulse design |
| Feature vector | 11,920 values (298 frames × 40 filters) | `EI_CLASSIFIER_NN_INPUT_FRAME_SIZE` |

Slicing the window into eight means the classifier re-evaluates every 375 ms instead of once every
three seconds, which is what makes the LED feedback feel responsive rather than laggy.

MFE was chosen over MFCC. MFCC applies a discrete cosine transform to decorrelate the filterbank
outputs, which suits speech; for distinguishing bird species the raw spectral shape carries the
information, and the DCT mainly discards it.

## Classifier

| Parameter | Value | Source |
|---|---|---|
| Architecture | 1D convolutional network: conv 8 → conv 16 → dense 20 → 3 | weight shapes in `tflite_learn_812489_37_compiled.cpp` |
| Parameters | 25,451 | counted from the int8 weight and int32 bias arrays in the same file |
| Classes | 3 | `EI_CLASSIFIER_LABEL_COUNT` |
| Input type | INT8 | `EI_CLASSIFIER_TFLITE_INPUT_DATATYPE` |
| Output type | INT8 | `EI_CLASSIFIER_TFLITE_OUTPUT_DATATYPE` |
| Quantization | enabled | `EI_CLASSIFIER_QUANTIZATION_ENABLED` |
| Runtime | Edge Impulse EON compiler (model compiled to C++, no interpreter) | `EI_CLASSIFIER_COMPILED = 1` |
| Tensor arena | 25,088 bytes, not measured on the board | `kTensorArenaSize` in `tflite_learn_812489_37_compiled.cpp` |

## Fitting it on the board

The first architecture that trained acceptably did not fit. It overflowed the board's 1 MB of
flash by roughly 721 KB. The board has 256 KB of RAM, most of which is needed by the audio buffers
and the runtime rather than the model.

The starting point was Edge Impulse's default architecture — three convolutional layers
(32 → 64 → 128 filters) and two dense layers (128 → 64) — which reached 93.5% training accuracy
and overflowed flash by 721 KB. Three changes got it onto the board, where Edge Impulse estimates
the final model at 63.5 KB of flash:

1. **Architecture simplification** — down to two convolutional layers (8 → 16 filters) and a
   single 20-neuron dense layer, 25,451 parameters in the shipped model. This is the change that
   did most of the work.
2. **INT8 post-training quantization** — weights and activations from 32-bit float to 8-bit
   integer, roughly a 4× reduction on the weights, and faster on a Cortex-M4F because integer
   arithmetic avoids the floating-point path.
3. **Inference windowing** — slices per window raised from 4 to 8 in the sketch. Each slice
   buffer is half the size, so the two PDM double-buffers and the sample buffer all shrink,
   at the cost of running the classifier twice as often.

A fourth decision went the other way: `EIDSP_QUANTIZE_FILTERBANK 0` disables filterbank
quantization in the DSP block, which costs about 10 KB of RAM but keeps the mel filterbank in
float. Memory was spent there rather than saved, because the budget allowed it after the other
three changes.

Edge Impulse performed the quantization. Steps 1 and 3 were decisions made in response to the
overflow.

Reducing the class count from six to three also shrank the output layer and permitted a narrower
network throughout, though the report does not count it among the optimisations.

## Where the report and the artifact disagree

The final report was written from notes and does not match the exported model in five places.
The table above follows the artifact, because that is what is running.

| Item | Final report | As built |
|---|---|---|
| Window length | 1 s | 3 s (48,000 samples at 16 kHz) |
| MFE frame length / stride | 0.5 s / 0.25 s | not stored; must be ~0.02 s / 0.01 s |
| Update interval | 250 ms | 375 ms (48,000 / 8 slices at 16 kHz) |
| Conv filters | 16 → 32 | 8 → 16 (weight shapes) |
| Parameters | ~15,000 | 25,451 (counted from the weights) |

The slice count is **not** a discrepancy. `model_metadata.h` ships 4, but it is `#ifndef`-guarded
and `bird_classifier_led.ino` defines `EI_CLASSIFIER_SLICES_PER_MODEL_WINDOW 8` before including
the inferencing header, which is the only placement where the override takes effect. Eight slices
is what runs. Reading the library alone would get this wrong.

The frame settings are the clearest case. Both sources agree the feature vector is 11,920 values
and that there are 40 mel filters, which fixes the frame count at 298. A 0.25 s stride would need
roughly 75 seconds of audio to produce 298 frames; a 0.01 s stride over a 3 s window produces
almost exactly that. So the 3 s window is right and the reported frame settings are not.

This is a documentation failure rather than a modelling one — the deployed model is fine, but the
write-up cannot be trusted on these numbers, which is exactly the argument for reading parameters
back out of the build instead of transcribing them.

## What is not measured here

The 721 KB overshoot and the 63.5 KB estimate measure different things (the whole first build
against the final model alone), so no reduction factor is claimed, and flash, RAM and latency were
never read off the board. The accuracy cost of quantization alone was not isolated, and no comparison was run against alternatives —
quantization-aware training, or pruning instead of narrowing the network by hand. Separating
those effects requires a pipeline outside Edge Impulse.

## Reproducing the impulse

1. Create an audio project in Edge Impulse.
2. Upload `curated_data_v2/`, one folder per class, labels inferred from filenames.
3. Perform an 80/20 train/test split. **This is the step that introduces recording-level
   leakage** — see `data-preprocessing.md`.
4. Add an MFE processing block and a classification learning block, using the parameters above.
5. Generate features, train, then build for Arduino Nano 33 BLE Sense.
