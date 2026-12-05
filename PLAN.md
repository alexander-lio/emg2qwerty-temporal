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

## Stage 1 results, all seeds (2026-11-20; third seeds of BiGRU, CNN+BiLSTM, Transformer 2026-11-21)

80 epochs, peak lr 1e-3, best-val-CER checkpoint, greedy decoding. Test CER windowed is the headline. Mean ± sd over seeds (sd with ddof=1). Val CER per seed: BiLSTM 17.59 / 18.19 / 17.61, TDS 18.92 / 19.41 / 18.83, UniLSTM 20.98 / 21.29 / 21.49, BiGRU 18.61 / 19.03 / 19.12, CNN+BiLSTM 18.56 / 17.21 / 18.25, Transformer 23.81 / 24.70 / 24.57.

| Model       | Seeds | Val CER                | Test CER windowed (per seed)              | Mean ± sd     | Test CER full session (per seed)     |
|-------------|-------|------------------------|-------------------------------------------|---------------|--------------------------------------|
| BiLSTM      | 3     | 17.80 ± 0.34           | 20.51, 20.25, 18.76                       | 19.84 ± 0.94  | 21.18, 29.63, 16.90                  |
| BiGRU       | 3     | 18.92 ± 0.27           | 19.65, 19.65, 20.62                       | 19.97 ± 0.56  | 21.76, 19.71, 21.31                  |
| CNN+BiLSTM  | 3     | 18.01 ± 0.71           | 20.40, 19.88, 20.75                       | 20.34 ± 0.44  | 19.60, 18.93, 19.41                  |
| TDS         | 3     | 19.05 ± 0.31           | 20.55, 21.79, 21.09                       | 21.14 ± 0.62  | = windowed (all 3)                   |
| UniLSTM     | 3     | 21.25 ± 0.26           | 23.02, 22.82, 22.11                       | 22.65 ± 0.48  | 22.43, 22.48, 21.81                  |
| Transformer | 3     | 24.36 ± 0.48           | 25.65, 25.33, 25.78                       | 25.59 ± 0.23  | skipped (O(T^2))                     |

bigru-e80-s0: the numbers above are its original results (val 18.61, test 19.65, full 21.76). A retest on 2026-11-21 loaded the checkpoint of an accidental restart in the same folder (epoch 1, CER 100). Its original best checkpoint is gone, so the repair cell restored results.json from results.prev.json and marked the run NO_PREDICTIONS: its CERs stand, but it is not in the error analysis. The same holds for unilstm-e80-s0 and cnn-rnn-e80-s0 (best checkpoints missing; results.json kept).

**Numbers are the latest retest values (2026-11-22).** Every run with a usable checkpoint was retested for the symmetric-context pass, and a retest re-decodes val and test. GPU decoding is not bitwise deterministic (cuDNN's RNN kernels), so some CERs moved by up to 0.05, e.g. bigru-e80-s2 test 20.60 -> 20.62, unilstm-e80-s1 test 22.78 -> 22.82 and val 21.25 -> 21.29, bilstm-sr250-e80-s0 test 22.09 -> 22.04 and val 21.71 -> 21.75. These are far below the seed sd (0.3 on val, 0.5-0.9 on test) and change no reading. This file, the report and the analysis all use the values in each run's latest results.json (`report/tables/runs.csv`); the three runs above that could not be retested keep their original values. The full-session column now has all seeds where the retest ran it.

Same-seed differences in test CER (windowed):
- BiLSTM - UniLSTM: -2.51, -2.57, -3.35. Every seed, about 2.8 points: future context is worth something, and this is the most solid claim so far.
- BiLSTM - TDS: -0.04, -1.54, -2.33. Mean -1.3, but one seed is a tie; the paired bootstrap (`scripts/analyze.py`) decides whether to call it.
- TDS - UniLSTM: -2.47, -1.03, -1.02. A fixed 1 s causal window beats an LSTM with unbounded past, at least under windowed decoding, which restarts the LSTM state every 4 s (see the windowed vs full-session analysis item: UniLSTM's full-session CER for seed 0 was 0.6 lower).
- BiGRU (19.97 ± 0.55) and CNN+BiLSTM (20.34 ± 0.44) sit inside the BiLSTM-TDS range on test, now with three seeds each; neither is separable from BiLSTM (19.84 ± 0.94). The third seeds did not change any ordering: the Transformer's s2 (25.78) is as far behind as s0 and s1. CNN+BiLSTM seed 1 has the lowest val CER of any run (17.21) but a test CER of 19.88, and its seeds span 1.35 points on val (17.21-18.56): one more reason not to rank models on single val numbers. With three seeds, CNN+BiLSTM's val mean (18.01) is 0.21 behind BiLSTM's (17.80), well inside its sd of 0.71.
- Val and test agree on the ordering of the three key models: BiLSTM (17.80) < TDS (19.05) < UniLSTM (21.25) on val, the same order on test.
- Full session vs windowed for BiLSTM: +0.67, +9.38, -1.86. The seed-1 jump to 29.63 shows that full-session decoding of a bidirectional RNN can break down badly. The analysis item below finds a constant offset from minute 0, not a drift, so it is not evidence that the state degrades over the 18.8 minutes.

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

Status 2026-11-21: everything done. Priorities 1-3, the six Stage 2 sampling-rate runs, and the optional third seeds bigru-e80-s2, cnn-rnn-e80-s2, xfmr-e80-s2, so every Stage 1 model has three seeds. Left: repair bigru-e80-s0 (no training), then the analysis. Priority 0 is replaced by the generic "runs without test predictions" cell (any run missing `test_predictions.npz`). Stage 2 is now sampling rate for TDS and BiLSTM, 6 runs (below).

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

**Result (2026-11-20): rejected.** `xfmr-lr3e-4-e80-s0`: best val CER 62.43 (vs 23.81 at 1e-3), test 64.02, about 57% of characters missed (deletions), blank-only output until about epoch 26. By the val rule the Transformer row stays at lr 1e-3. Reading: a lower peak lr did not shorten the blank plateau (it ended at about the same epoch, 26 vs 25) and the epochs after it, at a lower lr, achieved far less, so "the peak lr is too high" is not the explanation. The Transformer's deficit is reported as architecture at this data size under the shared schedule, with one tried alternative that made it worse. Not tested (no budget): longer training, a higher lr, conv subsampling. Note for the report: the earlier plan text said a plateau at too high an lr is a known failure; this run is evidence against that explanation here.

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
- Mask order: the mask is applied AFTER RandomBandRotation (an earlier note
  said "before"; not settled, since the ablation was not run). Reason: the channel index is the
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

### Stage 2e: Sampling rate (TDS and BiLSTM, seed 0) -- done 2026-11-21

Results (seed 0, latest retest values; the 2000 Hz points are tds-e80-s0 and bilstm-e80-s0 from Stage 1). Δ = against the same model's 2000 Hz seed-0 run. Parameters: the first MLP layer shrinks by (528 - inputs) x 384 per band, two bands.

| Rate    | TDS params | TDS val | Δ val | TDS test (windowed = full) | Δ test | BiLSTM params | BiLSTM val | Δ val | BiLSTM test windowed | Δ test | BiLSTM full session | Full - windowed |
|---------|------------|---------|-------|----------------------------|--------|---------------|------------|-------|----------------------|--------|---------------------|-----------------|
| 2000 Hz | 5,293,315  | 18.92   |       | 20.55                      |        | 4,135,331     | 17.59      |       | 20.51                |        | 21.18               | +0.67           |
| 1000 Hz | 5,096,707  | 18.17   | -0.75 | 20.40                      | -0.15  | 3,938,723     | 16.95      | -0.64 | 18.02                | -2.49  | 25.42               | +7.40           |
| 500 Hz  | 4,998,403  | 18.90   | -0.02 | 21.87                      | +1.32  | 3,840,419     | 17.90      | +0.31 | 19.04                | -1.47  | 23.23               | +4.19           |
| 250 Hz  | 4,949,251  | 22.88   | +3.96 | 24.21                      | +3.66  | 3,791,267     | 21.75      | +4.16 | 22.04                | +1.53  | 21.96               | -0.08           |

Reading (one seed per rate). The noise floor is the Stage 1 seed sd: on val 0.31 for TDS and 0.34 for BiLSTM; on test 0.62 and 0.94. As everywhere, val is the split the reading leans on; test is reported next to it.
- **250 Hz is a clear loss for both models, on both splits.** Val +3.96 (TDS) and +4.16 (BiLSTM), more than 10 val sd. Test +3.66 and +1.53 (+2.20 against BiLSTM's three-seed mean of 19.84). The 125-250 Hz band carries information both models use.
- **1000 Hz costs nothing.** Both splits put both models level or slightly better: val -0.75 and -0.64, test -0.15 and -2.49. Content above 500 Hz is not needed, as expected for sEMG. The val gains are about 2 val sd. Against the three-seed val means (TDS 19.05, BiLSTM 17.80) they are -0.88 and -0.85. That is suggestive, but one seed cannot separate "the high bins are noise" or "the smaller MLP regularises" (confound 1) from seed luck, so it is not claimed as an improvement.
- **500 Hz: no loss on val; the splits disagree on test.** Val is flat for both: TDS -0.02, BiLSTM +0.31, within 1 sd. Test moves in opposite directions: TDS +1.32, BiLSTM -1.47, both within about 2 test sd. Read as no clear effect at 500 Hz.
- **The big BiLSTM test gain at 1000 Hz (-2.49) is mostly a test-split effect.** Val shows only -0.64. Also, bilstm-e80-s0 is the worst of BiLSTM's three 2 kHz seeds on test (20.51, against 20.25 and 18.76), and 18.02 is only 0.74 below the best of them.
- **Report:** "Downsampling to 500 Hz (Nyquist 250 Hz) causes no measurable loss for either model; at 250 Hz (Nyquist 125 Hz) both lose about 4 points of val CER. The threshold lies between 125 and 250 Hz of bandwidth."
- **BiLSTM full-session gaps are +7.40, +4.19, -0.08** at 1000, 500 and 250 Hz. They are as erratic as the 2 kHz seeds (+0.67, +9.38, -1.86), so they say nothing about rate. They add four more examples of the full-session instability of the bidirectional LSTM, for the analysis item below.
- **Windowed vs full for TDS** is identical at every rate, as by construction.
- Paired bootstrap of each lower rate against the 2 kHz group (`--pairs` in the notebook's analysis cell): the same-seed s0 row is the like-for-like comparison; the utterance interval covers test noise only, not seed noise.

Design (implemented 2026-11-20):

Question: how much of the EMG bandwidth do the models need? sEMG power sits mostly at 20-450 Hz, so 1000 Hz (Nyquist 500) should cost little and 250 Hz (Nyquist 125) should cost a lot.

Implementation (`src/transforms.py`, `--sample_rate_hz` in train.py):
- The dataset still cuts windows from the 2 kHz recording (labels, window length, padding, band rotation and the 60 ms left/right alignment jitter are all in 2 kHz samples and unchanged). Then `Downsample` low-pass filters and decimates with `scipy.signal.resample_poly(x, 1, factor)`: Kaiser-windowed FIR, cutoff at the new Nyquist frequency, applied with zero phase (no time shift against the labels). Checked: at 500 Hz a 100 Hz tone keeps rms 1.000, a 300 Hz tone drops to 0.002.
- n_fft and hop scale with the rate, so the STFT window stays 32 ms, frames stay at 125 Hz, a window still gives 622 frames (checked for every rate), and the encoders and CTC see sequences of identical length.

| Rate    | n_fft | hop | Nyquist | Freq bins | MLP input per band | SpecAugment freq mask | Runs |
|---------|-------|-----|---------|-----------|--------------------|-----------------------|------|
| 2000 Hz | 64    | 16  | 1000 Hz | 33        | 528                | up to 4 bins          | tds-e80-s0, bilstm-e80-s0 (Stage 1) |
| 1000 Hz | 32    | 8   | 500 Hz  | 17        | 272                | up to 2 bins          | tds-sr1000-e80-s0, bilstm-sr1000-e80-s0 |
| 500 Hz  | 16    | 4   | 250 Hz  | 9         | 144                | up to 1 bin           | tds-sr500-e80-s0, bilstm-sr500-e80-s0 |
| 250 Hz  | 8     | 2   | 125 Hz  | 5         | 80                 | up to 1 bin           | tds-sr250-e80-s0, bilstm-sr250-e80-s0 |

Confounds to state in the report (a lower-rate run differs in more than bandwidth):
1. **Smaller MLP input.** The bin width stays 31.25 Hz, so fewer bins means the per-band MLP's first layer shrinks (528 -> 80 inputs), and the model has fewer parameters (exact counts in each run's results.json / config.json, `total_params`). The encoders are unchanged. Not corrected for: matching the parameter count would mean changing the MLP width, a second variable.
2. **SpecAugment frequency masking** is scaled to hide the same share of the bins (4/33 -> 2/17, 1/9, 1/5). At 500 and 250 Hz one bin is 11% and 20% of the spectrum, so the augmentation is coarser and relatively stronger at 250 Hz.
3. **Filter lookahead.** The zero-phase filter looks 5 x factor ms ahead (40 ms at 250 Hz). This does not matter for BiLSTM; for TDS it means the 250 Hz model is not strictly causal (40 ms of lookahead).
4. **Window edges.** In training each window is filtered on its own, so its first and last ~10 output samples see zero-padding; the test session is filtered as a whole. Those samples lie inside the 900 ms / 100 ms context padding, so the effect should be negligible.
5. One seed per rate. The noise floor is the Stage 1 seed spread (sd 0.6 for TDS, 0.9 for BiLSTM on test; 0.3 on val for both).

Runs: TDS and BiLSTM at 1000 / 500 / 250 Hz, seed 0 (same seed as their 2000 Hz point). Order in the notebook: 250, 1000, 500, so the ends of the curve exist first. About 2.4 h per run on T4 (same frame rate and model, so no speed-up is expected; the decimation adds about 1 ms of CPU per window): about 14 T4 hours for all six.

Smoke tests (CPU, 2 epochs): all six encoders ran from the repo root on 2 training sessions (2 epochs, 1 warm-up epoch, full val and test). Train loss fell from about 100-130 in the warm-up epoch to about 3.4-5.8 in the second; val/test CER was 100% (all blanks), as expected after one real epoch. This only shows that the pipeline runs.

### Error analysis (no training, free) -- `scripts/analyze.py`, 2026-11-20

Runs from the saved `test_predictions.npz` of every run (notebook section 4); writes CSV + Markdown tables, figures and `analysis.md`. Test data is used for reporting only.
- Runs and groups: val / windowed / full-session CER per run and mean ± sd per group; the CER recomputed from the saved predictions is checked against the logged one.
- S/D/I breakdown, computed with `editops(target, pred)`, so deletion = missed target character and insertion = extra predicted character (the course metric swaps these two names; CER is unaffected).
- Top substitution pairs per group, and the share of substitutions between adjacent QWERTY keys (key centres <= 1.3 key widths apart, with row stagger) against the share expected for a uniformly random wrong key.
- Left- vs right-hand error rate (standard touch-typing assignment; space and shift kept apart; insertions counted by the hand of the inserted key). Left hand = left wristband, so this is also a per-band comparison.
- Paired bootstrap over the 153 test utterances (prompts): BiLSTM vs TDS and BiLSTM vs UniLSTM by default (`--pairs`). Two intervals: utterances only (errors averaged over seeds), and seeds + utterances (training noise included).
- Windowed vs full-session gap (next section).
Tested on synthetic runs built from the real test targets with planted error patterns (window-start errors, drift over the session, neighbour substitutions): all were recovered, and TDS's windowed = full gap comes out as exactly 0 with a zero-width interval.
Dropped from the original list: per-character error vs training frequency (needs the training label counts; add if time allows).

### Analysis item: windowed vs full-session test decoding of RNNs

Seed-0 gaps (full - windowed test CER): TDS 0.00 (identical by construction), BiLSTM +0.67, BiGRU +2.11, CNN+BiLSTM -0.80, UniLSTM -0.59. With one seed, the signs are mixed: the two plain bidirectional RNNs get worse on the whole session, the unidirectional LSTM and the hybrid get better.

Two mechanisms pull in opposite directions, and they should be separated, not averaged:
1. Length extrapolation. All models are trained on 5 s windows. On the full session an RNN carries its state over 18.8 minutes (140,757 steps), 225 times longer than any training sequence; a bidirectional model also runs its backward pass from the end of the session. Hidden state moving into regimes never seen in training would make full-session decoding worse, more so for bidirectional models. (Checked below: the excess is constant over the session, not growing, so "degrades over time" is ruled out.)
2. Window-edge context loss. In windowed decoding every window restarts from zero state with only 124 frames (1 s) of context before its first emission and none after its last. Models that use long context (especially the unidirectional LSTM, which can only look back) lose information at every window start; full-session decoding removes those edges.

Analysis, from saved predictions (`test_predictions.npz`: target text, predicted text and per-frame argmax for both modes; no training needed):
- Gap with error bars: the per-seed gap for TDS, BiLSTM and UniLSTM (3 seeds), plus a paired bootstrap over test utterances within each run.
- Edge effect: windowed-mode error rate as a function of position inside the 498-frame emitting part of a window (first and last 0.5 s vs the middle). Mechanism 2 predicts more errors near window starts, most for UniLSTM.
- Drift: full-session error rate against time into the session (e.g. per 1-minute segment), compared with windowed mode on the same segments. Mechanism 1 predicts a full-session excess that grows with time or appears early in the backward direction.
- Where errors differ: substitutions vs deletions vs insertions for the two modes.
Implemented in `scripts/analyze.py` (tables `gap`, `gap_window_position`, `gap_session_time`, `gap_drift`, figures `gap_window_position.png`, `gap_session_time.png`). The full-session row of the window-position table is the control: it has no windows, so any rise at a window edge in the windowed row is an edge effect. Stage 1 gaps for BiLSTM over three seeds: +0.67, +9.38, -1.86, so one seed breaks down badly on the full session. The Stage 2e BiLSTM runs add +7.40 (1000 Hz), +4.19 (500 Hz) and -0.08 (250 Hz). Six BiLSTM checkpoints in all: three are 4-9 points worse on the full session, one slightly worse, two level or better. So the breakdown is not one bad seed, but it is not systematic either. TDS is identical at every rate.
The CNN+BiLSTM fits neither mechanism cleanly (bidirectional, yet better on full sessions); if this holds across the analysis, say so rather than forcing it into one story.

**Results of the first analysis run (report/, 2026-11-22):**

Mechanism 1, over time: the full-session excess is a **level shift, not a drift**. The table below comes from `report/tables/gap_session_time.csv` (pooled over seeds, unweighted). The next analyze.py run writes it as table `gap_drift`.

| group | mean excess | minute 0 | minutes 0-5 | minutes 13-18 | slope per minute |
|---|---|---|---|---|---|
| bilstm-e80 | +2.79 | +4 | +2.83 | +2.83 | -0.02 |
| bilstm-sr1000-e80 | +7.16 | +12 | +8.00 | +6.33 | -0.17 |
| bilstm-sr500-e80 | +4.16 | +9 | +5.00 | +3.33 | -0.16 |
| bigru-e80 | +0.37 | +3 | +0.83 | -0.17 | -0.08 |

- Every BiLSTM group with an excess has it from minute 0, at about its full size. No group's excess grows over the session; all slopes are about zero or negative.
- So the report must **not** claim that the RNN state degrades over the session. That shape is absent.
- What the data allow: full-session decoding of the BiLSTM is worse everywhere, from the start. Two explanations fit a constant offset; with this data I cannot separate them:
  - the forward state leaves the training regime within the first seconds and stays there;
  - the backward pass is already off-regime at minute 0, because it starts from the end of the session.
- State it as "a constant offset whose cause is not identified", not as length extrapolation.

Mechanism 2, window edges:
- The edge effect sits at the **end** of each window, and only for models that look ahead. BiLSTM, BiGRU and CNN+BiLSTM run 27-36 errors/100 in the last 0.4 s of each window, against about 15-20 mid-window. Their first 0.4 s is mildly raised (18-26).
- TDS and UniLSTM are flat. The UniLSTM window-start prediction above was wrong: 1 s of past context is enough for it.
- Cause: a window has 1 s of past context but no future context after its last emitted frame. In training, every labelled key had at least the 100 ms right padding after it. The symmetric-context test below tests this directly.

### Analysis item: symmetric-context test decoding (test only, no training) -- implemented 2026-11-22

Question: is the window-end error spike of the bidirectional models caused by missing future context?

Method:
- `test_sym/CER` decodes the same windows as `test/CER` (same 498 emitted frames per window, same stride), but each window gets 124 extra input frames (1 s) on the right. Their emissions are dropped, so the only change is 1 s of future context after the last emitted frame.
- It runs in every test pass (`--test_future_frames 124`, a test-time setting, not part of the run config), so `--retest` adds it to existing runs. The notebook retests every e80 and sampling-rate run.
- Checked in `tests/check_encoders.py`: identical to plain windowed decoding, bitwise (max diff 0), for TDS and UniLSTM. It differs for BiLSTM, BiGRU, CNN+BiLSTM and the Transformer, and it equals "decode window + 124 frames, keep the first 498" for every encoder, including the last windows where the session runs out of future frames.
- Reported next to the windowed CER, not instead of it. The headline stays `test/CER`, the decoding that matches the training window layout. The decoding mode is not selected on test.
- Val as well as test: the same retest decodes the validation session exactly like the test session, windowed (`val_win/CER`) and symmetric (`val_sym/CER`). The effect on val is `val_sym - val_win`: same checkpoint, only the right context differs.
  - `val/CER` is not comparable here, because it comes from the training-style windows of the val dataset. It stays the selection metric.
  - The claim "future context at window edges helps the bidirectional models" is made only if val and test agree in sign and rough size.
- **Latency.** Symmetric decoding cannot emit a window's last frame until 124 more frames (1 s) of EMG have arrived, so it adds 1 s of output latency.
  - It is an offline-accuracy result (decoding a finished recording), not a free gain for real-time typing.
  - The bidirectional models need future input at any decoding mode; the symmetric mode only makes the amount explicit and the same at every emitted frame.
  - TDS and UniLSTM need no lookahead: their emissions are final as soon as the frame arrives, within the model's own causal receptive field, and the symmetric mode does not change them.
  - The report should compare models at equal latency when it talks about real-time use: the windowed numbers for TDS/UniLSTM against the bidirectional models' windowed numbers, with the caveat that even those see up to 4 s of future inside a window.

**Prediction, written before running:**
1. TDS and UniLSTM: `test_sym/CER` equals `test/CER` and `val_sym/CER` equals `val_win/CER` exactly, for every seed and sampling rate. This is guaranteed by construction; it checks the plumbing.
2. BiLSTM, BiGRU, CNN+BiLSTM and the Transformer improve on both val (`val_sym < val_win`) and test, and the improvement sits in the last 0.4 s of each window (window position is shown for test only). In the window-position table their symmetric curve should be about flat at the mid-window level (15-20 errors/100 instead of 27-36).
   - Size, roughly: the last bin holds a tenth of the characters and is about 15 points worse, so flattening it is worth about 1.5 points of CER. Somewhat more if the 0.4-0.8 s bin also improves.
   - The first-bin rise (past side) should stay, since past context is unchanged.
3. If the bidirectional models improve by about that much, the remaining BiLSTM vs UniLSTM gap (about 2.8 points under windowed decoding) is a lower bound on what future context is worth. The windowed decoding understates it.

**Results, first symmetric pass (report/, 2026-11-22).** Not every run was retested yet: tds-e80 s1/s2, cnn-rnn-e80 s1, xfmr-e80 s1 and the 500 and 1000 Hz runs (TDS and BiLSTM) are still missing; the notebook cell now lists what it will do and resumes. Symmetric minus windowed CER, same checkpoints:

| group | seeds | test (per seed) | test mean [95% CI] | val (per seed) | val mean |
|---|---|---|---|---|---|
| BiGRU | s1, s2 | -1.19, -1.45 | -1.32 [-1.91, -0.73] | -1.06, -1.02 | -1.04 |
| BiLSTM | s0, s1, s2 | -2.16, +0.76, -1.73 | -1.04 [-2.34, +0.62] | -0.29, +1.90, -1.92 | -0.10 |
| BiLSTM 250 Hz | s0 | -1.36 | -1.36 [-2.05, -0.70] | -0.77 | -0.77 |
| CNN+BiLSTM | s2 | -0.84 | -0.84 [-1.26, -0.44] | -0.97 | -0.97 |
| Transformer | s0, s2 | -0.73, -0.24 | -0.49 [-1.15, +0.13] | +0.09, -0.33 | -0.12 |
| TDS (2 kHz s0, 250 Hz s0), UniLSTM (s1, s2) | | 0.00 | 0.00 | 0.00 | 0.00 |

- Prediction 1 held: TDS and UniLSTM are unchanged, exactly, on both splits.
- Prediction 2 held for the recurrent bidirectional models, with one exception: BiGRU (both seeds), CNN+BiLSTM (one seed), BiLSTM s0 and s2 and the 250 Hz BiLSTM improve on val and test. bilstm-e80-s1 gets worse (next paragraph). The Transformer shows no clear effect (val -0.12, test interval includes 0). So the claim is "future context at the window end helps the bidirectional RNNs", not "all bidirectional models".
- Window position: the last 0.4 s is flattened as predicted (BiGRU 34.8 -> 17.7, BiLSTM 36.4 -> 17.7 errors/100, the mid-window level).
- The first-bin part of the prediction was wrong. It did not stay; it rose: BiGRU 26.6 -> 30.8, BiLSTM 23.1 -> 27.8 (and 20.1 -> 23.5 in BiLSTM's 0.4-0.8 s bin). The past context of those frames did not change, so something else is going on (boundary analysis below). It is why the net gain (about 1.0-1.3 points) is below the 1.5 predicted.

**One checkpoint is fragile to inputs longer than training windows.** bilstm-e80-s1 is the only run that gets worse with symmetric context (+0.76 test, +1.90 val), and it is also the seed that collapsed on the full session (+9.38). A symmetric window is 746 frames, 124 more than any training window (622); the full session is 140,757. Both inputs are longer than anything seen in training, and on both this checkpoint gets worse where its two siblings improve or stay level. So its symmetric result mixes two effects: more future context (helps) and a longer input (hurts this checkpoint). It also pulls the BiLSTM group mean down (-1.04, val -0.10; s0 and s2 alone: test -1.95, val -1.11).
- Test of the link, written before the remaining runs finish: bilstm-sr1000-e80-s0 and bilstm-sr500-e80-s0, the other BiLSTM checkpoints with large full-session gaps (+7.40, +4.19), should gain less from symmetric context than s0 and s2 (about -2 on test), or get worse, at least on val. bilstm-sr250-e80-s0 (full-session gap -0.08) gained -1.36 / -0.77, consistent with the link.
- Report wording: "one of six BiLSTM checkpoints is fragile to inputs longer than its training windows", not a property of the architecture.

### Analysis item: why the first 0.4 s of a window gets worse under symmetric decoding -- implemented 2026-11-22

**Hypothesis (duplicates at the boundary).** A keystroke just before a window boundary is now seen by window k, because of its future context, and emitted at the end of window k. Window k+1 sees the same keystroke in its past context and emits it again at its start. Window k+1's copy is an extra character: an insertion in the first bin. Under windowed decoding window k never saw the keystroke (that was the end-of-window deletion), so there was only one copy.

Alternative: a symmetric window is longer than any training window (746 vs 622 frames), and the backward pass reaches the start of the window after 124 more steps than in training. That would raise substitutions and deletions as well as insertions, would not involve repeated characters, and should be strongest in bilstm-e80-s1.

Test, from the saved predictions (no GPU; analyze.py tables `window_position_sdi` and `boundary_repeats`):
- `window_position_sdi`: the window-position table split into substitutions, deletions and insertions, with the same runs in every row of a group.
- `boundary_repeats`: the same character emitted on both sides of a window boundary (one emission before a multiple of 498 frames, the next one after it), per 100 boundaries, by the gap between the two. The full-session row counts the same positions, where nothing is cut, as the base rate of genuine double letters.

**Prediction, written before running:**
1. BiGRU and BiLSTM, first 0.4 s: the symmetric rise (about +4 to +5 errors/100) is almost all insertions; substitutions and deletions change by less than 1.
2. Last 0.4 s: the windowed excess that the symmetric mode removes (about 17-19 errors/100) is mostly deletions.
3. `boundary_repeats`, gap up to 12 frames (96 ms): symmetric well above windowed and full session for BiGRU and BiLSTM, with most of them having one copy counted as an insertion. Size: a 0.4 s bin holds about 1.6 target characters per window (4627 characters, 283 windows), so a rise of 4.5 per 100 is about 7 duplicates per 100 boundaries. Windowed and full session: about 0-1 per 100.
4. TDS and UniLSTM: every row identical between windowed and symmetric.
If instead the first-bin rise is mainly substitutions and deletions, and repeats are not raised, the duplicate hypothesis is wrong and the longer-window explanation is the better candidate.

**Boundary rule (test-time post-processing, no training), if the hypothesis holds.** "Keep only window k's emissions up to the boundary" is already the layout: each window emits only its own 498 frames, and the two copies are each inside their own window. The rule therefore looks across the boundary:
- If the last character emitted by window k and the first character emitted by window k+1 are the same and at most 12 frames (96 ms) apart, drop window k+1's copy.
- The gap is fixed in advance, not tuned. The two copies of one keystroke should be a few frames apart, since both windows place the CTC spike at about the same time. Two real presses of the same key are rarely closer than about 100 ms. The full-session row of `boundary_repeats` measures how often a real pair falls within the gap.
- Applied to the symmetric decoding (`symmetric + boundary rule` rows; table `boundary_rule`). Computed from the saved per-frame argmax, so it is exact: greedy decoding depends only on the argmax.
- Val as well as test. Every retest now also writes `val_predictions.npz` (the val session, windowed and symmetric). Runs already retested get it from `--retest --val_predictions_only`, which decodes only the val session and leaves results.json and the test numbers alone. The val columns of `boundary_rule` include a sweep of the gap (4-25 frames) for sensitivity only: nothing is chosen on test, and the reported gap stays 12.
- Reported next to the windowed and symmetric numbers; the headline stays `test/CER`.

**Prediction for the rule, written before running:**
1. BiGRU and BiLSTM: rule minus symmetric about -0.3 to -0.4 points, on test and on val: it removes most of the first-bin rise, about 4.5 errors/100 in one bin of ten. The first bin returns to about its windowed level (BiGRU about 27, BiLSTM about 23). It does not return to the mid-window level: that bin was already raised under windowed decoding, for some other reason.
2. Symmetric + rule minus windowed then comes to about -1.4 to -1.7 points for BiGRU, close to the original 1.5-point prediction.
3. TDS and UniLSTM (symmetric = windowed): cost at most 0.05 points, from genuine double letters within 12 frames across a boundary.
4. CNN+BiLSTM and the Transformer: about 0. Their first bin did not rise under symmetric decoding (CNN+BiLSTM 18.2 -> 17.2, Transformer 28.6 -> 28.6).
5. bilstm-e80-s1: less gain than s0 and s2, if part of its first-bin damage comes from the longer window rather than duplicates.
6. The val sweep: about flat from 8 to 16 frames; at 25 frames it starts removing genuine doubles on TDS and UniLSTM.

**Results of the final analysis (report/, 2026-11-22). The analysis is frozen after this run.**

Runs that could not be retested. Their best checkpoints were deleted in a Drive cleanup, and the Drive trash was already emptied: bilstm-sr1000-e80-s0, bilstm-sr500-e80-s0, cnn-rnn-e80-s1, tds-e80-s2, tds-sr1000-e80-s0, tds-sr500-e80-s0, xfmr-e80-s1. Their windowed and full-session test CERs, val CER and test predictions are intact (they are in every windowed table). They have no symmetric decoding, no val-session decoding and no boundary-rule numbers. So the symmetric and boundary tables use a subset of seeds: TDS s0, s1; BiGRU s1, s2; BiLSTM s0-s2; CNN+BiLSTM s2; Transformer s0, s2; UniLSTM s1, s2; BiLSTM 250 Hz s0; TDS 250 Hz s0. Three further runs have no predictions at all (bigru-e80-s0, cnn-rnn-e80-s0, unilstm-e80-s0; best checkpoints lost earlier). Their CERs stand in the Stage 1 table. In the error-analysis tables, BiGRU, CNN+BiLSTM and UniLSTM are therefore two-seed groups.

The fragility test above (bilstm-sr1000 and bilstm-sr500 should gain less from symmetric context) **cannot be run**: both are among the seven. The link between symmetric and full-session fragility rests on bilstm-e80-s1 alone, plus bilstm-sr250 as the one consistent counter-case.

Boundary analysis, prediction vs result (tables `window_position_sdi`, `boundary_repeats`, `boundary_rule`; test unless noted):

| # | Prediction | Result | Verdict |
|---|---|---|---|
| 1 | First 0.4 s: the symmetric rise is almost all insertions; sub and del change by < 1 | BiGRU: ins 3.2 -> 12.4 (+9.2), del 9.0 -> 3.0 (-6.0), sub +1.1, net +4.3. BiLSTM: ins 2.1 -> 8.0 (+5.9), del 9.4 -> 4.4 (-5.0), sub 11.7 -> 15.4 (+3.7) | Partly wrong. Insertions do carry the rise. But symmetric decoding also removes about 5-6 deletions/100 at the window start, so it converts start-of-window deletions into insertions rather than only adding insertions. BiLSTM substitutions also rise. |
| 2 | Last 0.4 s: the removed excess is mostly deletions | BiGRU del 22.0 -> 3.9, BiLSTM 23.5 -> 3.7; sub and ins change by < 2 | Held. |
| 3 | Cross-boundary repeats within 12 frames: symmetric well above windowed and full session, about 7 per 100 boundaries, mostly insertions | BiGRU 5.85 per 100 (windowed 0.00, full 0.00), 85% with one copy an insertion; BiLSTM 2.25 (0.24, 0.47), 79%. Val: 7.55 vs 0.47 and 6.29 vs 0.31, 81-88%. But many more repeats at 13-25 frames: BiGRU 7.80 (windowed 0.18, full 0.35), BiLSTM 4.61 (0.47, 1.06) | Duplicates confirmed. The gap assumption was wrong: the two copies are often 100-200 ms apart, not "a few frames". |
| 4 | TDS and UniLSTM identical between windowed and symmetric | Identical in every row | Held. |

Boundary rule (gap 12 frames, fixed in advance), prediction vs result:

| # | Prediction | Result | Verdict |
|---|---|---|---|
| 1 | BiGRU and BiLSTM: rule - symmetric about -0.3 to -0.4, test and val; first bin back to about its windowed level (BiGRU about 27, BiLSTM about 23) | BiGRU -0.31 test [-0.50, -0.17], val -0.30. BiLSTM -0.11 test [-0.20, -0.04], val -0.26. First bin after the rule: BiGRU 27.7, BiLSTM 26.8 | Held for BiGRU. BiLSTM below the range on test and its first bin stays raised. |
| 2 | Symmetric + rule - windowed: about -1.4 to -1.7 for BiGRU | 18.50 - 20.13 = -1.63 (s1, s2) | Held. |
| 3 | TDS, UniLSTM cost at most 0.05 | 0.00 on test and val | Held. |
| 4 | CNN+BiLSTM, Transformer about 0 | 0.00 | Held. |
| 5 | bilstm-e80-s1 gains less than s0 and s2 | s0 -0.06, s1 -0.11, s2 -0.15 (val -0.20, -0.24, -0.33) | Not held; s1 is in between. |
| 6 | Val sweep about flat from 8 to 16 frames | BiGRU val -0.07 / -0.30 / -0.53 / -0.61 at 8 / 12 / 16 / 25 frames; BiLSTM -0.08 / -0.26 / -0.36 / -0.43. TDS/UniLSTM cost at 25 frames: +0.01 / +0.02 | Wrong. The gain keeps growing to 25 frames, consistent with result 3. Genuine doubles cost almost nothing even at 25 frames. |

Reading for the report:
- The window-edge mechanism is confirmed end to end. Windowed decoding of bidirectional RNNs loses keystrokes at the end of each window (deletions). Giving the window 1 s of future context recovers them, but window k+1 often emits the same keystroke again, 0.1-0.2 s later than window k did. The pre-registered 12-frame rule removes only part of these (-0.31 BiGRU, -0.11 BiLSTM on test).
- Val suggests that a 16-25 frame gap would remove more (BiGRU val -0.53 to -0.61) at no cost to TDS/UniLSTM. That was not tested on test, and it is not claimed. The report states the pre-registered result and the val sensitivity.
- A rule on the decoded text is a patch. The clean fix is to stitch windows on the frame posteriors in an overlap region, or to train with windows whose future context matches the decoding. That goes in future work.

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
