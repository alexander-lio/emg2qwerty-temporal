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

## Stage 1 seed-0 results (2026-11-19)

All 80 epochs, peak lr 1e-3, seed 0, greedy decoding, best-val-CER checkpoint. Test CER windowed is the headline for every model. Runs on L4 except where noted.

| Model        | Params    | Causal | Val CER | Test CER windowed | Test CER full session | Full - windowed |
|--------------|-----------|--------|---------|-------------------|-----------------------|-----------------|
| TDS          | 5,293,315 | yes    | 18.92   | 20.55             | 20.55                 | 0.00            |
| BiLSTM       | 4,135,331 | no     | 17.59   | 20.51             | 21.18                 | +0.67           |
| BiGRU        | 3,215,779 | no     | 18.61   | 19.65             | 21.76                 | +2.11           |
| CNN+BiLSTM   | 4,309,075 | no     | 18.56   | 20.40             | 19.60                 | -0.80           |
| UniLSTM      | 5,183,907 | yes    | 20.98   | 23.02             | 22.43                 | -0.59           |
| Transformer  | 3,788,195 | no     | 23.81   | 25.65             | skipped (O(T^2))      | n/a             |

Reading, one seed only: the four bidirectional or fixed-window models are within 1.3 points of each other on val and 0.9 points on test, which is likely inside seed noise. The val ranking does not carry over to test (BiLSTM is best on val by 1.0-1.3 points, tied with TDS on test). The two gaps that may be real are the unidirectional LSTM (3.4 points worse than BiLSTM on val, 2.5 on test: an estimate of what future context is worth) and the Transformer (about 5 points worse, and it trained differently, see below). Seeds 1 and 2 decide which of these hold.

The Transformer stayed at 100% val CER (blank-only output) until about epoch 25 and was still improving at epoch 80, so it got about 55 useful epochs against about 75 for the others.

## Is data loading the T4 bottleneck? (2026-11-19)

On T4 a TDS training epoch takes about 105 s (120 steps of batch 32, so about 0.88 s per step), against about 30 s on L4. The T4 runtime has 2 CPUs and train.py asked for 4 workers.

- Fix: `--num_workers` now defaults to the number of CPUs the process may use (at most 8), i.e. 2 on the T4 runtime.
- Measured with `scripts/profile_step.py` on the Mac (10 CPUs, Apple silicon), real training data, batch 32: loading takes 0.13 s per batch in one process and 0.06 s with 4 workers; the greedy decode + CER update that runs on every training batch takes 0.005 s. Loading would have to be about 7x slower per core on the Colab CPU than here before it limits a 0.88 s step, so the T4 is most likely GPU-bound. The profiler cell in the notebook measures the same three terms on the T4 itself; run it once to confirm before relying on this.
- Consequence: more workers will not make the T4 meaningfully faster. The ratio of T4 to L4 time (3.5x) is in line with the fp32 throughput gap between the two GPUs.
- Possible lever, NOT adopted: mixed precision (fp16 autocast) would use the T4's tensor cores and could roughly halve epoch time. It changes numerics in the middle of a seed study, so seeds 1-2 would no longer be comparable with seed 0 without a check run. Decide only if the budget forces it, and then switch all remaining runs, not some.
- Reproducibility note: the augmentation random streams depend on the number of workers, so a run on a 2-CPU runtime is not bitwise identical to the same seed on a bigger runtime. This acts like seed noise, not a systematic change.

## T4 plan: trimmed seeds (about 25 T4 GPU-hours left, 2026-11-19)

Time per 80-epoch run on T4 (assumed from the measured 105 s/epoch for TDS and the measured L4 ratios; validation and test add a few minutes): TDS about 2.4 h, BiLSTM about 2.0-2.4 h, UniLSTM about 2.4 h, Transformer about 2.4 h.

The key claims are about three models: TDS (fixed 1 s causal window), BiLSTM (unbounded past and future) and UniLSTM (unbounded past, no future). Only these get three seeds. BiGRU and CNN+BiLSTM keep one seed and are reported against the seed spread of the three-seed models ("within seed noise of BiLSTM" or not), without claims of their own.

| Priority | Runs | Purpose | T4 hours |
|----------|------|---------|----------|
| 0 | retest the 6 seed-0 runs (test only) | save test predictions for the analysis | ~0.5 |
| 1 | tds-e80-s1, bilstm-e80-s1, unilstm-e80-s1 | second seed of the key comparison | ~7.0 |
| 2 | tds-e80-s2, bilstm-e80-s2, unilstm-e80-s2 | third seed | ~7.0 |
| 3 | xfmr-lr3e-4-e80-s0 | tuned Transformer (below) | ~2.4 |
| 4 | Stage 2, one direction, 3 runs on the best model by mean val CER (code not built yet) | required (b)-(f) part | ~6.6 |
|   | **total** | | **~23.5** |
|   | reserve (about one rerun) | | ~1.5 |

Seed 1 of all three models runs before seed 2, so a budget shortfall still leaves two seeds of each. Stage 2 must stay in the plan: the handout requires at least one of (b)-(f). With three runs, the sampling-rate direction (1000 / 500 / 250 Hz, with the 2000 Hz point already given by Stage 1) gives a complete curve; a channel ablation would have to drop to three of its seven configs (left-only, right-only, 8-even). Recommendation: sampling rate. Channel ablation only if time is freed (e.g. L4 access or mixed precision).

Error bars this gives: mean +- std over 3 seeds of val and test CER for TDS, BiLSTM and UniLSTM; on top of that, a paired bootstrap over test utterances for each pair of runs, which gives test-set uncertainty and is the basis for "A beats B" statements.

## Tuned Transformer run (one run, chosen on val only)

Question: did the Transformer lose on architecture or on the shared optimisation schedule?

Evidence that the schedule is the issue: 15 epochs at peak lr 1e-3 (epochs 10-25) with blank-only output, then steady improvement until epoch 80. A long blank plateau under CTC is a known optimisation failure, and Adam at a peak of 1e-3 is often too high for attention models trained from scratch.

Run: `xfmr-lr3e-4-e80-s0`, peak lr 3e-4, everything else unchanged (warmup 10 epochs, cosine to 80, same data, augmentation, seed, model). One change only, so any difference is the learning rate.

Decision rule, val only: the Transformer configuration with the lower best val CER of the two (1e-3 or 3e-4) is reported as "Transformer (lr tuned on val)" in a separately labelled row; the untuned row stays in the table. Interpretation: if the tuned run comes within seed noise of the RNNs/TDS, the earlier gap was the schedule; if it stays well behind, it is the architecture at this data size (about 4 h of training data). Caveat for the write-up: the Transformer then had two tries at the learning rate and the other models one, so a tuned Transformer that only matches them does not show it is better.

Before launching, check `curves('xfmr-e80-s0')`: if train loss also sat flat at the blank level during epochs 10-25, it is an optimisation plateau, which supports this run. If train loss fell while val CER stayed at 100%, the problem is elsewhere (decoding of a model that emits few non-blank frames) and lr is the wrong knob.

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

### Analysis item: windowed vs full-session test decoding of RNNs

Seed-0 gaps (full - windowed test CER): TDS 0.00 (identical by construction), BiLSTM +0.67, BiGRU +2.11, CNN+BiLSTM -0.80, UniLSTM -0.59. With one seed, the signs are mixed: the two plain bidirectional RNNs get worse on the whole session, the unidirectional LSTM and the hybrid get better.

Two mechanisms pull in opposite directions, and they should be separated, not averaged:
1. Length extrapolation. All models are trained on 5 s windows. On the full session an RNN carries its state over 18.8 minutes (140,757 steps), 225 times longer than any training sequence; a bidirectional model also runs its backward pass from the end of the session. Hidden state drifting into regimes never seen in training would make full-session decoding worse, more so for bidirectional models.
2. Window-edge context loss. In windowed decoding every window restarts from zero state with only 124 frames (1 s) of context before its first emission and none after its last. Models that use long context (especially the unidirectional LSTM, which can only look back) lose information at every window start; full-session decoding removes those edges.

Analysis, from saved predictions (`test_predictions.npz`: target text, predicted text and per-frame argmax for both modes; no training needed):
- Gap with error bars: the per-seed gap for TDS, BiLSTM and UniLSTM (3 seeds), plus a paired bootstrap over test utterances within each run.
- Edge effect: windowed-mode error rate as a function of position inside the 498-frame emitting part of a window (first and last 0.5 s vs the middle). Mechanism 2 predicts more errors near window starts, most for UniLSTM.
- Drift: full-session error rate against time into the session (e.g. per 1-minute segment), compared with windowed mode on the same segments. Mechanism 1 predicts a full-session excess that grows with time or appears early in the backward direction.
- Where errors differ: substitutions vs deletions vs insertions for the two modes.
The CNN+BiLSTM fits neither mechanism cleanly (bidirectional, yet better on full sessions); if this holds across the analysis, say so rather than forcing it into one story.

## Budget summary

Colab units (L4) were the budget until 2026-11-19; the remaining budget is now about 25 T4 GPU-hours, planned in "T4 plan" above. Spent so far: tds-s0 (40 epochs), tds-e80-s0, the crashed bilstm-s0, and seed 0 of all six models at 80 epochs (L4 and T4).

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
