# Claims in the report draft and where each number comes from

Each row is one claim in `main.tex`, with the exact value(s) behind the rounded number in the text and the source. Sources are `PLAN.md` (section name) and `report/tables/<name>.csv` (the frozen analysis of 2026-11-22). The text rounds CER values to 0.1. `main.tex` carries a `% src:` comment next to each claim.

**Seed sets.**
- The architecture table (Table 1, Fig. 1) uses all three seeds of every model, from PLAN.md's Stage 1 table: the latest results.json values, plus the original values of the three seed-0 runs whose checkpoints were lost.
- The analysis tables in `report/tables/` use only runs with saved predictions. BiGRU, CNN+BiLSTM and UniLSTM are therefore two-seed groups there (seeds 1 and 2).
- The symmetric and boundary analyses use only the runs that could be re-decoded.

**Runs with missing checkpoints** (their CERs stand everywhere they appear):

| Run | What is missing | Effect |
|---|---|---|
| bigru-e80-s0 | best checkpoint (overwritten by an accidental restart) | not in any error analysis |
| cnn-rnn-e80-s0 | best checkpoint | not in any error analysis |
| unilstm-e80-s0 | best checkpoint | not in any error analysis |
| bilstm-sr1000-e80-s0, bilstm-sr500-e80-s0, cnn-rnn-e80-s1, tds-e80-s2, tds-sr1000-e80-s0, tds-sr500-e80-s0, xfmr-e80-s1 | best checkpoint (deleted in a Drive cleanup, trash emptied) | windowed and full-session analyses only; no symmetric, val-session or boundary numbers |

So the symmetric and boundary tables cover: TDS s0, s1; BiGRU s1, s2; BiLSTM s0-s2; CNN+BiLSTM s2; Transformer s0, s2; UniLSTM s1, s2; BiLSTM 250 Hz; TDS 250 Hz.

## Abstract and introduction bullets

The abstract now carries four result numbers only: BiLSTM test 19.8 (A2), UniLSTM -2.6 (A3), 250 Hz about +4 (A10) and symmetric BiGRU -1.3 (A12). The rest of the claims it makes (encoders not separable, Transformer trails, 500 Hz loses nothing measurable on val, duplicates, BiLSTM full session unreliable) are qualitative, and their numbers are in A6-A9, A15 and R16.

| # | Claim | Value(s) | Source |
|---|---|---|---|
| I1 | Kaifosh et al. 2025: the online handwriting decoder is a conformer with self-attention restricted to a fixed local window before the current time step, run as a streaming (causal) model | Methods: "To ensure that the model functioned in a streaming manner, a modified conformer architecture was used", "adjustments to ensure causality", "self-attention is solely applied to a fixed local window situated directly before the current time step" | Nature 645:702-711 (2025), doi 10.1038/s41586-025-09255-w; text checked via PMC12443603 |
| I2 | emg2pose embeds sEMG with a causal strided convolutional featurizer and a TDS network | "sEMG is first embedded via a causal strided convolutional featurizer, which temporally down-samples sEMG from 2 kHz to 50 Hz"; TDS network used for the featurizer | Salter et al., NeurIPS 2024 Datasets and Benchmarks, arXiv:2412.02725 (HTML v1) |
| I3 | emg2qwerty is a NeurIPS 2024 Datasets and Benchmarks paper | | arXiv:2410.20081 listing; NeurIPS 2024 poster 97743 |


| # | Claim | Value(s) | Source |
|---|---|---|---|
| A1 | BiLSTM has the lowest val CER of the six encoders | 17.80 ± 0.34 (17.59, 18.19, 17.61); next CNN+BiLSTM 18.01 ± 0.71 | PLAN.md Stage 1 table |
| A2 | BiLSTM test CER | 19.84 ± 0.94 (20.51, 20.25, 18.76) | PLAN.md Stage 1 table |
| A3 | UniLSTM 2.6 points worse than BiLSTM, interval excludes 0 | -2.63, 95% [-4.13, -1.21] (seeds+utterances), p < 0.0001. BiLSTM 3 seeds vs UniLSTM 2 seeds (s0 has no predictions) | report/tables/bootstrap.csv |
| A4 | Same-seed BiLSTM - UniLSTM, every seed | -2.51 (s0), -2.57 (s1), -3.35 (s2) | PLAN.md Stage 1 same-seed differences (s0 uses unilstm-s0's original 23.02) |
| A5 | TDS beats UniLSTM on every seed | TDS - UniLSTM: -2.47, -1.03, -1.02 | PLAN.md Stage 1 same-seed differences |
| A6 | BiLSTM, CNN+BiLSTM, BiGRU and TDS within 1.3 points | val 17.80-19.05 (1.25), test 19.84-21.14 (1.30) | PLAN.md Stage 1 table |
| A7 | BiLSTM - TDS: -1.3, interval includes 0 once seeds are resampled | -1.30; utterances only [-2.28, -0.33]; seeds+utterances [-2.94, +0.15], p = 0.081; same-seed -0.04, -1.53 (table) / -1.54 (PLAN), -2.33 | report/tables/bootstrap.csv; PLAN.md |
| A8 | Transformer trails by about 6 points; lower lr made it worse | test 25.59 ± 0.23 vs BiLSTM 19.84; lr 3e-4: val 62.43, test 64.02 | PLAN.md Stage 1 table; Tuned Transformer result |
| A9 | Bullet heading "500 Hz loses nothing measurable on validation"; 1000 and 500 Hz: val unchanged (within ±0.8) | val Δ vs 2 kHz s0: TDS -0.75 / -0.02, BiLSTM -0.64 / +0.31 | PLAN.md Stage 2e table |
| A10 | 250 Hz costs about 4 val points for both | TDS +3.96, BiLSTM +4.16 | PLAN.md Stage 2e table |
| A11 | Last 0.4 s of a window: error rate doubles, excess almost all deletions | BiGRU 34.8, BiLSTM 36.4 vs 15-20 mid-window; deletions 22.0 / 23.5 vs 2.3-5.6 mid-window | report/tables/gap_window_position.csv, window_position_sdi.csv |
| A12 | Symmetric decoding: BiGRU -1.3 test, -1.0 val | test -1.32 [-1.91, -0.73] (s1 -1.19, s2 -1.45); val -1.04 (s1 -1.06, s2 -1.02) | report/tables/symmetric.csv |
| A13 | Boundary rule ("fixed before the analysis was run"; formerly "pre-registered") adds about 0.3 points for BiGRU | test -0.31 [-0.50, -0.17]; val -0.30 | report/tables/boundary_rule.csv |
| A14 | TDS and UniLSTM unaffected by symmetric decoding | exactly 0.00 on test and val (TDS s0, s1; UniLSTM s1, s2; TDS 250 Hz) | report/tables/symmetric.csv; by construction (tests/check_encoders.py) |
| A15 | Full-session decoding of the BiLSTM: -1.9 to +9.4 across six checkpoints | 2 kHz s0 +0.67, s1 +9.38, s2 -1.86; 1000 Hz +7.39, 500 Hz +4.19, 250 Hz -0.09 | report/tables/gap.csv (PLAN.md Stage 2e gives +7.40 / -0.08: differences of rounded values) |
| A16 | Constant offset, not drift | BiLSTM 2 kHz: mean +2.73, first third +2.71, last third +2.71, slope -0.01 points/min | report/tables/gap_drift.csv |

## Methods

| # | Claim | Value(s) | Source |
|---|---|---|---|
| M1 | Split 16 / 1 / 1 sessions, about 4 h of training data | | README.md; PLAN.md Tuned Transformer ("about 4 h") |
| M2 | Test session: 4627 characters, 153 prompts | | report/analysis.md header |
| M3 | Front end: 64-pt FFT, hop 16, 33 bins, 125 frames/s, MLP 528 -> 384 per band, 768-dim encoder input, 99 classes | | PLAN.md Run table; scripts/train.py |
| M4 | Training windows 4 s + 900 ms left / 100 ms right padding = 622 frames | 8000 samples, padding (1800, 200) | scripts/train.py build_datasets |
| M5 | Augmentation: band rotation ±1, jitter 120 samples (60 ms), SpecAugment 3 time masks (25) / 2 freq masks | | scripts/train.py build_transforms |
| M6 | Adam, batch 32, peak lr 1e-3, 10 warm-up epochs, cosine decay to 80, greedy decoding, best-val checkpoint | | PLAN.md Compute assumptions, LR schedule note; scripts/train.py |
| M7 | 80 epochs chosen on val: TDS val 23.1 -> 18.9 | 23.11 -> 18.92 | PLAN.md Stage 0 result |
| M8 | Parameter counts 3.2-5.3 M; per model | TDS 5,293,315; BiLSTM 4,135,331; BiGRU 3,215,779; UniLSTM 5,183,907; CNN+BiLSTM 4,309,075; Transformer 3,788,195 | PLAN.md Run table, Stage 1 seed-0 results |
| M9 | Encoder sizes (layers, units, heads) | | PLAN.md Run table; scripts/train.py ENCODER_CONFIGS |
| M10 | TDS output depends on exactly 125 frames (1 s) of past and no future; UniLSTM causal | checked by perturbation | PLAN.md "Context and causality"; tests/check_encoders.py |
| M11 | First 124 outputs dropped for length-preserving encoders | 94 for the hybrid | PLAN.md "Emission timing" |
| M12 | Windowed = full-session for TDS, exactly; symmetric = windowed for TDS and UniLSTM, bitwise | max diff 0 | PLAN.md Test decoding, symmetric item; tests/check_encoders.py |
| M13 | Test session 140,757 frames, 18.8 min | | PLAN.md windowed vs full-session item |
| M14 | Sampling-rate front end: 17 / 9 / 5 bins at 1000 / 500 / 250 Hz; confounds | | PLAN.md Stage 2e design table and confounds |
| M15 | Bootstrap: 153 prompts, 10,000 resamples | | report/tables/bootstrap.md note |
| M16 | GPU re-decoding moves CERs by at most 0.05 | e.g. bigru-s2 20.60 -> 20.62 | PLAN.md Stage 1 note on retest values |

## Table 1 (means and sd recomputed from PLAN.md per-seed values, ddof = 1)

| Model | Val | Test windowed | Test full session |
|---|---|---|---|
| BiLSTM | 17.797 ± 0.341 | 19.840 ± 0.944 | 22.570 ± 6.478 (21.18, 29.63, 16.90) |
| CNN+BiLSTM | 18.007 ± 0.707 | 20.343 ± 0.438 | 19.313 ± 0.345 (19.60, 18.93, 19.41) |
| BiGRU | 18.920 ± 0.272 | 19.973 ± 0.560 | 20.927 ± 1.077 (21.76, 19.71, 21.31) |
| TDS | 19.053 ± 0.312 | 21.143 ± 0.622 | identical to windowed |
| UniLSTM | 21.253 ± 0.257 | 22.650 ± 0.478 | 22.240 ± 0.373 (22.43, 22.48, 21.81) |
| Transformer | 24.360 ± 0.481 | 25.587 ± 0.232 | not run (O(T²) attention) |

The full-session means for BiGRU, CNN+BiLSTM and UniLSTM are new in the paper (PLAN.md lists only the per-seed values). Note: `report/tables/groups.csv` shows different means for BiGRU, CNN+BiLSTM and UniLSTM because it uses only seeds 1-2.

## Table 2 (decodings on the re-decodable checkpoints; means over the listed seeds)

Computed from `report/tables/runs.csv` (per-run CERs) and `report/tables/boundary_rule.csv` (+rule). No new decoding or analysis: these are means of values already in the frozen tables. Val is the val session decoded like the test session ("val CER (windowed session)" and "val CER (symmetric)" in runs.csv), not the selection CER of Table 1. Val +rule = boundary_rule "val CER symmetric" + "val: rule - symmetric, gap <= 12".

| Encoder | Seeds | Test windowed | Test +1 s | Test +rule | Test full | Val windowed | Val +1 s | Val +rule |
|---|---|---|---|---|---|---|---|---|
| BiGRU | 1, 2 | 20.135 | 18.815 | 18.50 | 20.510 | 18.975 | 17.935 | 17.64 |
| BiLSTM | 0, 1, 2 | 19.840 | 18.797 | 18.69 | 22.570 | 17.537 | 17.433 | 17.17 |
| CNN+BiLSTM | 2 | 20.75 | 19.90 | 19.90 | 19.41 | 18.19 | 17.22 | 17.22 |
| TDS | 0, 1 | 21.170 | 21.170 | 21.17 | 21.170 | 18.635 | 18.635 | 18.63 |
| UniLSTM | 1, 2 | 22.465 | 22.465 | 22.47 | 22.145 | 20.280 | 20.280 | 20.28 |
| Transformer | 0, 2 | 25.715 | 25.235 | 25.23 | not run | 23.785 | 23.665 | 23.66 |

Rounded half up to 0.1 in the paper. The TDS windowed value (21.2, seeds 0-1) differs from Table 1 (21.1, three seeds) because of the seed set; the caption says so.

## Results

| # | Claim | Value(s) | Source |
|---|---|---|---|
| P1 | Handout baseline: about 30% val CER for TDS after 40 epochs | "approximately 1 hour on Google Colab for 40 epochs and achieved a validation CER of 30%" | docs/final_project.pdf p. 4 |
| P2 | Our 40-epoch TDS: 23.1 val, 23.8 test; 80 epochs, same seed: 18.9 val, 20.6 test; three-seed TDS 21.1 test | 23.11 / 23.77; 18.92 / 20.55; 21.14 | PLAN.md Stage 0 result; Stage 1 table |
| P3 | Longer training accounts for 3.2 of the 4.0 test points between our 40-epoch TDS and the BiLSTM | 23.77 - 20.55 = 3.22; 23.77 - 19.84 = 3.93 | P2, A2. Note: our 40-epoch run is already 7 val points below the handout's 30%; the paper does not explain that difference |

| # | Claim | Value(s) | Source |
|---|---|---|---|
| R1 | Val order does not carry over: CNN+BiLSTM s1 has the lowest val of any run, test 19.9 | val 17.21, test 19.88 | PLAN.md Stage 1 notes |
| R2 | Transformer blank-only until about epoch 25 | | PLAN.md Stage 1 seed-0 results |
| R3a | 500 Hz val change for TDS printed as 0.0 (was the typo "-0.0") | -0.02 | PLAN.md Stage 2e table |
| R3 | 250 Hz on test: TDS +3.7, BiLSTM +1.5 | +3.66, +1.53 | PLAN.md Stage 2e table |
| R4 | Test changes at 1000 / 500 Hz disagree in sign | TDS -0.15 / +1.32, BiLSTM -2.49 / -1.47 | PLAN.md Stage 2e table |
| R5 | "Information below 250 Hz but above 125 Hz is used" | inference from R3, A9, A10 (one seed per rate) | PLAN.md Stage 2e reading |
| R6 | Full session: UniLSTM -0.3, CNN+BiLSTM -1.2 (interval excludes 0) | UniLSTM -0.32 [-0.84, +0.19]; CNN+BiLSTM -1.15 [-1.71, -0.60] (2 seeds each) | report/tables/gap.csv |
| R7 | Three BiLSTM checkpoints 4-9 points worse on the full session | +9.38, +7.39, +4.19 | report/tables/gap.csv |
| R8 | No group's excess grows by more than 0.2 points from the first to the last minute | largest positive "slope x session length": CNN+BiLSTM +0.15, UniLSTM +0.15 | report/tables/gap_drift.csv |
| R9 | Symmetric: end-of-window deletions disappear (text now qualitative; numbers kept here as backing) | BiGRU 34.8 -> 17.7, BiLSTM 36.4 -> 17.7 | report/tables/gap_window_position.csv, window_position_sdi.csv |
| R10 | CNN+BiLSTM symmetric -0.8 test, -1.0 val (one seed) | -0.84 [-1.26, -0.44]; val -0.97 (s2 only) | report/tables/symmetric.csv |
| R11 | Transformer no clear change | test -0.49 [-1.15, +0.13]; val -0.12 (s0, s2) | report/tables/symmetric.csv |
| R12 | BiLSTM symmetric: s0 -2.2, s2 -1.7; s1 +0.8 test, +1.9 val | -2.16, -1.73, +0.76; val -0.29, -1.92, +1.90 | report/tables/symmetric.csv |
| R13 | s1 is also the full-session collapse; both decodings are longer than training windows (746 frames, whole session vs 622) | gap +9.38 | report/tables/gap.csv; PLAN.md "One checkpoint is fragile ..." |
| R14 | Start of window does not stay unchanged under symmetric decoding (contrary to our prediction; text now qualitative) | BiGRU 26.6 -> 30.8, BiLSTM 23.1 -> 27.8 | report/tables/gap_window_position.csv; PLAN.md symmetric results |
| R15 | First 0.4 s: deletions fall, insertions rise by more (text now qualitative) | BiGRU del 9.0 -> 3.0, ins 3.2 -> 12.4; BiLSTM del 9.4 -> 4.4, ins 2.1 -> 8.0 | report/tables/window_position_sdi.csv |
| R16 | Cross-boundary repeats within 12 frames: BiGRU 5.9 per 100 boundaries symmetric vs 0 windowed, 85% insertions (BiLSTM values no longer in the text) | BiGRU 5.85, 0.00, 0.00, 84.85%; BiLSTM 2.25, 0.24, 0.47 (78.95%) | report/tables/boundary_repeats.csv |
| R17 | Many duplicates further apart (13-25 frames; the 7.8 is no longer in the text) | 7.80 (windowed 0.18, full 0.35) | report/tables/boundary_repeats.csv |
| R18 | Rule fixed before running (12 frames) | | PLAN.md boundary-rule prediction (written before the run) |
| R19 | Rule costs TDS / UniLSTM nothing (BiLSTM values now only via Table 2) | -0.11 [-0.20, -0.04]; val -0.26; TDS / UniLSTM 0.00 | report/tables/boundary_rule.csv |
| R20 | BiGRU with the rule: 18.5 test, 1.6 below windowed on the same seeds (now in Table 2: 18.5 vs 20.1) | 18.50 vs 20.13 (s1, s2) = -1.63 | report/tables/boundary_rule.csv, groups.csv |
| R21 | Val sweep: wider gaps would remove more, BiGRU -0.6 at 25 frames (16-frame value no longer in the text); not tested on test | -0.53, -0.61; TDS / UniLSTM +0.02 / +0.01 to +0.02 | report/tables/boundary_rule.csv |
| R22 | Substitutions 12-16 of about 20-26 errors per 100 chars | sub: BiGRU 12.25, BiLSTM 12.09, CNN 13.25, TDS 14.37, UniLSTM 15.51, Xfmr 14.08 | report/tables/groups.csv |
| R23 | About 80% of substitutions go to adjacent keys vs 12% at random | BiLSTM 80.38 vs 12.06; TDS 81.56 vs 12.06; range over groups (without failed lr 3e-4) 75.8-83.8 | report/tables/neighbours.csv |
| R24 | Top confusions r<->t, s->e, u->i | | report/tables/confusions.csv |
| R25 | Left- vs right-hand errors similar | BiLSTM sub+del 19.75 vs 20.01 | report/tables/hands.csv |

## Discussion

| # | Claim | Basis |
|---|---|---|
| D1 | Future context is the only property that consistently helped; unbounded past does not substitute for it | A3-A5, A7 |
| D2 | Windowed decoding understates the bidirectional advantage by about 1-1.6 points for BiGRU | A12 (-1.32), R20 (-1.63) |
| D3 | Bidirectional models see up to 4 s of future inside a window; symmetric decoding adds 1 s of latency | PLAN.md symmetric item (latency note) |
| D4 | Cell type and conv stage not separable at three seeds | A6, Table 1 |
| D5 | Transformer deficit consistent with too little data / schedule; one lr tried; no conv subsampling / longer training | PLAN.md Tuned Transformer. This is an interpretation, not a test. |
| D6 | 500 Hz loses nothing measurable at a quarter of the data rate | A9; 500 / 2000 = 1/4 |
| D7 | BiLSTM most sensitive to longer inputs (level shift up to 9 points; one checkpoint degrades with about 6 s windows) | A15, R12, R13 (746 frames ≈ 6 s) |
| D8 | Stitching on posteriors or matched training windows as future work | PLAN.md boundary reading (not tested) |
| D10 | sEMG is conventionally recorded with a 20-500 Hz bandwidth; the decoders use 125-250 Hz but nothing measurable above 250 Hz | De Luca 1997, J. Appl. Biomech. 13(2):135-163, Recommendations: "bandwidth of 20 - 500 Hz with a roll-off at least 12 dB/octave"; R3-R5, A9-A10. The suggested wording "most sEMG power is roughly 20-250 Hz" was not found in De Luca 1997, so the paper does not attribute it |
| D11 | Real-time comparison at fixed latency is a deployment constraint: the online handwriting decoder of Kaifosh et al. is causal | I1 |
| D12 | Decoding choices moved CER as much as the choice among the better architectures | BiGRU symmetric + rule vs windowed -1.63 (R20); top four encoders within 1.30 test points (A6) |
| D13 | The same pattern (architectures not separable, pipeline choices matter more) appeared in a related cross-subject wrist-angle regression benchmark | Author's own unpublished lab work; qualitative, no numbers. Text written by the author |
| D9 | Limitations: best TDS epoch 78 of 80; channel ablation designed but not run; fragility test could not run | PLAN.md Stage 0 result, Stage 2c, "Results of the final analysis" |

## Predictions that turned out wrong (stated as such in the paper or PLAN.md)

- The first 0.4 s would stay unchanged under symmetric decoding. It rose (R14). Stated in the paper.
- The two copies of a duplicated keystroke would be a few frames apart. Many are 13-25 frames apart (R17). Stated in the paper.
- The windowed UniLSTM would show a window-start effect. It is flat. PLAN.md only; not in the paper.
- Full-session decoding would show a drift. It is a level shift (A16). The paper states the result, not the prediction.
