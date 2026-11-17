# Experiment Plan: emg2qwerty Final Project

## Compute assumptions

Measured on Colab L4: `tds-e80-s0` (TDS, 80 epochs, including validation every epoch and the final test) took 40.6 min, i.e. about 0.51 min per epoch, 0.68 h per 80-epoch run. This is about half the time first assumed (40 min for 40 epochs).

Measured 2026-11-17: `bilstm-e80-s0` trained 80 epochs in 34.9 min (24.5 s/epoch of training; validation and test not included, so not directly comparable with the 40.6 min TDS total). That is about the same cost as TDS, not 1.5x, so the RNN estimates below were too pessimistic and Stage 1 will cost less than budgeted. Still assumed: an L4 costs about 1.7 units/h (check against the unit balance in Colab), and the hybrid/Transformer speeds. Replace these with real minutes after the first seed of each model.

| Model (80 epochs)   | Time on L4          | Units per run |
|---------------------|---------------------|---------------|
| TDS                 | 40.6 min (measured) | 1.15          |
| BiLSTM              | 34.9 min (measured, 24.5 s/epoch; training only, the test pass crashed) | ~1.0 |
| BiGRU/LSTM          | ~35-45 min (estimate from BiLSTM) | ~1.0-1.3 |
| CNN+BiLSTM          | ~51 min (estimate)  | ~1.45         |
| Transformer         | ~46 min (estimate)  | ~1.3          |

All Stage 1 runs: 80 epochs, Adam lr=1e-3, LinearWarmupCosineAnnealing (warmup=10, max=80),
greedy CTC decoding. Checkpoint selected by best val/CER. Run names are
`<encoder>-e80-s<seed>`.

## Stage 0 result: 40 vs 80 epochs (TDS, seed 0) -- for the report

| Run         | Epochs | Best val CER (epoch) | Test CER windowed | Test CER full session |
|-------------|--------|----------------------|-------------------|-----------------------|
| tds-s0      | 40     | 23.11                | 23.77             | (fill in from results.json) |
| tds-e80-s0  | 80     | 18.92 (epoch 78)     | 20.55             | 20.55                 |

- 80 epochs is better by 4.2 points of val CER and 3.2 points of test CER. The epoch budget was chosen on validation CER; test was not used for the choice. Decision (Alexander, 2026-11-17): all Stage 1 runs use 80 epochs.
- What this does and does not show: one seed per budget, so the size of the gain has no error bar yet; the Stage 1 seed spread of TDS at 80 epochs will say how large 4 points is against seed noise. The two runs also differ in schedule, not only in length: the cosine decay is stretched over 80 epochs (warmup stays 10), so the model spends about twice as many epochs at each learning rate.
- The best epoch is 78 of 80, so validation CER was still improving at the end of the schedule; 80 epochs is a budget choice, not a converged model. Say so in the limitations.
- Generalisation gap at 80 epochs: train loss 0.21 vs val loss 0.85 (CTC loss; training loss is measured with augmentation on, validation without, on a session held out from training). The best val CER comes at epoch 78, so the gap has not yet turned into worse validation error; check the val loss curve in `curves('tds-e80-s0')` for where val loss bottoms out before describing this as overfitting or not.
- The 40-epoch baseline reached 23.1% val CER; the handout quotes about 30% for the course baseline at 40 epochs. Before quoting the 30% figure as a comparison, check how the course notebook's run differs from ours (seed, batch size, schedule).
- Windowed and full-session test decoding give the same CER for TDS (20.55 = 20.55), as predicted from its fixed 125-frame receptive field.

## Run table

### Stage 0 + Stage 1: Architecture comparison

All models share: LogSpec(n_fft=64, hop=16) -> SpectrogramNorm -> MultiBandRotationInvariantMLP(528->[384]) -> Flatten -> 768-dim input at 125 Hz to the temporal encoder -> Linear(out, 99) -> LogSoftmax -> CTC.

Parameter counts are exact (`python tests/check_encoders.py`) and include the shared front end (406,336) and the CTC head. Configs are in `scripts/train.py`.

| Run name           | Temporal encoder                               | Params    | Past context          | Future context        | Seeds | Est. units |
|--------------------|------------------------------------------------|-----------|-----------------------|-----------------------|-------|------------|
| tds-e80-s{0,1,2}  | TDS 4 blocks, 24 ch, k=32 (baseline)           | 5,293,315 | 124 frames (992 ms)   | none                  | 3     | 3.45 (1 done) |
| bilstm-e80-s{0,1,2} | BiLSTM 2-layer h=256                           | 4,135,331 | whole input           | whole input           | 3     | ~5.1       |
| bigru-e80-s{0,1,2} | BiGRU 2-layer h=256                            | 3,215,779 | whole input           | whole input           | 3     | ~5.1       |
| unilstm-e80-s{0,1,2} | LSTM (unidirectional) 2-layer h=512            | 5,183,907 | whole input           | none                  | 3     | ~5.1       |
| cnn-rnn-e80-s{0,1,2} | 2 TDS blocks k=16 + BiLSTM 1-layer h=192       | 4,309,075 | whole input           | whole input           | 3     | ~4.35      |
| xfmr-e80-s{0,1,2} | Linear 768->256 + Transformer 4-layer d=256, 4 heads, FFN 1024, sinusoidal positions | 3,788,195 | whole input | whole input | 3 | ~3.9 |

Stage 1 subtotal: 18 runs at 80 epochs, ~27.0 units (1.15 already spent on tds-e80-s0)

Changes from the first version of this table: the parameter counts were rough estimates (TDS was listed as ~1.5M; it is 5.3M, most of it in the 768x768 fully connected blocks). The unidirectional LSTM uses h=512 and the hybrid h=192 so that all models fall between 3.2M and 5.3M parameters. The Transformer has no conv subsampling: it would halve the emission rate for one model only, which adds a second variable.

**Context and causality (checked numerically, not assumed).** `tests/check_encoders.py` perturbs one input frame at a time and records which emissions change. "Whole input" means the 622-frame (5 s) window in training/validation and in windowed test decoding.

- TDS: each emission depends on exactly 125 input frames (4 x (32-1) + 1), i.e. 1 s, or 2,048 raw samples (1.024 s) once the 64-sample STFT window is included. The convolutions are unpadded and the residual connection is right-aligned, so an emission is stamped at the newest frame it sees: no future context, TDS is causal. The windows carry 100 ms of right padding, so the last emission of a window lines up with ~100 ms after the end of the labelled core; CTC is free to use that as lookahead/latency.
- Unidirectional LSTM: causal, with unbounded past.
- BiLSTM, BiGRU, CNN+BiLSTM, Transformer: not causal.
- The TDS vs unidirectional LSTM comparison isolates "bounded 1 s past vs unbounded past"; unidirectional vs bidirectional LSTM isolates "future context".

**Emission timing (all models).** RNNs and Transformers keep the sequence length, so they would emit over the 900 ms left padding of each window, where keystrokes are visible but not in the labels. The first 124 emissions of every length-preserving encoder are dropped (94 for the hybrid, whose two conv blocks already consume 30), so every model maps T frames to T - 124 emissions with the same time stamps as TDS.

**Test decoding (decision, 2026-11-16).** The test session is 140,757 frames. The baseline decodes it in one piece; a Transformer cannot (O(T^2) attention), and RNNs would run on a sequence ~225x longer than any training window. Therefore:

- Headline `test/CER` for every model uses the same sliding-window decoding: 622-frame windows (124 context + 498 emitting frames), stride 498, emissions concatenated, then greedy CTC. This is the same window layout as training and validation.
- For TDS, windowed decoding is mathematically identical to full-session decoding (verified: max difference 0 in `tests/check_encoders.py`).
- `test_full/CER` (full-session decoding) is also computed for every model except the Transformer and reported next to the windowed number, so the effect of windowing on the RNNs is visible. Model selection uses val CER only; neither test number is used to choose anything.

**Speed.** No claims yet. `train.py` logs seconds per training epoch (`epoch_time_s`) and test decode time; these get reported from the Colab GPU runs. (An earlier CPU observation that TDS test decoding was much slower than the RNN's says nothing about GPU speed and had no valid explanation attached.)

### Stage 2c: Channel ablation (1 seed each, best Stage 1 model)

Approach: zero-mask excluded raw EMG channels before the spectrogram.
The RotationInvariantMLP input dimension stays 528 (16 ch x 33 freq bins).
Zeroed channels give a constant log10(1e-6) = -6 in the log-spectrogram;
SpectrogramNorm (BatchNorm per channel) then sees a constant, zero-variance
input for those channels (to check when implementing: that this stays
finite and constant, i.e. carries no information). This models "those
electrodes are not there".

Details:

- For ch-8/4/2 the same electrode indices are kept on BOTH bands. left-only
  and right-only zero one whole band.
- Mask order: the mask is applied AFTER RandomBandRotation (to confirm with
  Alexander; an earlier note said "before"). Reason: the channel index is the
  hardware electrode. Band rotation rolls the signals across indices to
  mimic the band sitting one electrode further round the wrist; a missing
  electrode is missing at the same index however the band sits, and at test
  time (no rotation) it is at that fixed index. Masking before the rotation
  would instead move the dead index around by +-1 during training only.
- The rotation-invariant MLP pools over rolls of -1, 0, +1 of all 16 slots.
  With zeroed channels this still runs: the MLP sees the live channels at
  three slot alignments. It adds no information, and its interaction with
  spacing is worth one sentence in the report: with even spacing of 4 or 2
  the rolled copies never overlap a live slot with another live slot, with
  adjacent spacing they do.

| Run name       | Config                                      | Est. units |
|----------------|---------------------------------------------|------------|
| ch-left-only   | Zero all right-band channels                | 1.15-1.7  |
| ch-right-only  | Zero all left-band channels                 | 1.15-1.7  |
| ch-8-even      | Keep ch [0,2,4,6,8,10,12,14], zero rest     | 1.15-1.7  |
| ch-8-adj       | Keep ch [0,1,2,3,4,5,6,7], zero rest        | 1.15-1.7  |
| ch-4-even      | Keep ch [0,4,8,12], zero rest               | 1.15-1.7  |
| ch-4-adj       | Keep ch [0,1,2,3], zero rest                | 1.15-1.7  |
| ch-2-even      | Keep ch [0,8], zero rest                    | 1.15-1.7  |

Stage 2c subtotal: 7 runs at 80 epochs, ~11.9 units if the best model is an RNN, ~8.1 if TDS

Analysis: break CER down by left-hand vs right-hand characters for
left-only/right-only runs. Build a QWERTY layout map assigning each
character to left or right hand.

### Stage 2e: Sampling rate (1 seed each, best Stage 1 model)

Downsample raw EMG with scipy.signal.decimate (8th-order Chebyshev I
anti-aliasing filter) before the spectrogram. Adjust n_fft and hop_length
to keep the spectrogram output at 125 Hz, so CTC sequence lengths are
unchanged and the temporal encoder operates identically.

Confound to report: the frequency bin width stays 31.25 Hz, but the number
of bins drops with the rate (33 / 17 / 9 / 5 bins per channel), so the MLP
input shrinks from 528 to 272 / 144 / 80 features and its first layer has
fewer parameters. A lower-rate run therefore differs in three linked ways:
less bandwidth, fewer input features, fewer parameters. SpecAugment's
frequency mask (up to 4 bins) also covers a larger share of the band and
needs scaling or a note.

| Run name | Rate   | n_fft | hop | Nyquist | Est. units |
|----------|--------|-------|-----|---------|------------|
| sr-2000  | 2000Hz | 64    | 16  | 1000Hz  | (baseline) |
| sr-1000  | 1000Hz | 32    | 8   | 500Hz   | 1.15-1.7  |
| sr-500   | 500Hz  | 16    | 4   | 250Hz   | 1.15-1.7  |
| sr-250   | 250Hz  | 8     | 2   | 125Hz   | 1.15-1.7  |

Stage 2e subtotal: 3 runs at 80 epochs, ~3.5 units if TDS, ~5.1 if an RNN (no speed-up assumed from the lower sampling rate until measured)

### Error analysis (no training, free)

For best model and TDS baseline, on test set:
- S/D/I breakdown
- Per-character error rate vs character frequency in training data
- Substitution confusion: are errors on keyboard-neighbor or same-finger keys?
- Left-hand vs right-hand character CER
- Special key behavior (space, backspace, shift, enter)

## Budget summary

Updated 2026-11-17 from the measured TDS timing. Ablation rows use the more expensive case (best model is an RNN).

| Item                                        | Runs | Units (est.) |
|---------------------------------------------|------|--------------|
| Spent: tds-s0 (40 ep, ~20 min, estimated)   | 1    | ~0.6         |
| Spent: tds-e80-s0 (40.6 min, measured)      | 1    | 1.15         |
| Stage 1 remaining: 17 runs at 80 epochs     | 17   | ~25.9        |
| Stage 2c: Channel ablation                  | 7    | ~11.9        |
| Stage 2e: Sampling rate                     | 3    | ~5.1         |
| Overhead (session start, data copy, idle)   | --   | ~5.0         |
| **Planned total**                           | **29** | **~50**    |
| Reserve for reruns/debugging                |      | ~50          |
| **Budget cap**                              |      | **100**      |

Doubling the epochs did not raise the planned total much because the measured time per epoch is about half the first estimate. The largest uncertainty is the speed of the RNNs and the real units/h of the L4; if the RNNs turn out 2x slower than estimated, Stage 1 grows by about 15 units and still fits.

## Timeline

- Nov 16-18: Set up repo, implement models, full CPU smoke test
- Nov 19-22: Stage 1 runs on Colab
- Nov 23-26: Stage 2 runs, begin error analysis
- Nov 27-30: Finish analysis, generate all figures/tables
- Dec 1-5: Write report
- Dec 6: Buffer
- Dec 7: Submit

## LR schedule note

The warmup + cosine schedule is parametrized by max_epochs (warmup 10 epochs,
cosine decay to 1e-6 at max_epochs). All Stage 1 runs use max_epochs=80 so
the schedule is identical across models. A different epoch budget is always
a fresh run with its own name (tds-s0 is the 40-epoch run), never an
extension of an existing one. The comparison is always at equal epoch budget
with matched LR schedules.
