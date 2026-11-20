# HANDOFF (read this first)

State as of 2026-11-19. Read this, then `PLAN.md`, then `../claude_code_prompt.md` (the full brief, including rubric and quality bar), then continue from "Next steps".

## Layout (verified)

```
final_project/
  claude_code_prompt.md      full brief for the project (read it)
  final_project.pdf          handout (also in docs/, which is NOT committed, see Open questions)
  .venv/                     local Python env: ../.venv/bin/python (outside the repo on purpose; no pandas/matplotlib in it)
  emg2qwerty-temporal/       MY REPO = the submission. Work only in here. Remote: github.com/alexander-lio/emg2qwerty-temporal (nothing pushed yet)
    data/89335547/           18 .hdf5 sessions, 4.5 GB (gitignored)
    third_party/emg2qwerty/  course repo, Calvin-Pang/emg2qwerty @ 376923bcb4892d8cddae0ca7cd3d472ae11d93aa (gitignored, DO NOT EDIT)
    src/temporal_encoders.py RNNEncoder, CNNRNNEncoder, PositionalEncoding, TransformerEncoder
    src/lightning_module.py  EMGModule (shared front end + any temporal encoder + CTC; emission trim; windowed test decoding)
    scripts/train.py         --encoder {tds,bilstm,bigru,unilstm,cnn_rnn,transformer} --seed --max_epochs --warmup_epochs --data_root --output_dir --accelerator --smoke
    tests/check_encoders.py  exact param counts, output lengths, measured past/future context, windowed-decoding checks
    notebooks/colab_run.ipynb  Colab runner (NOT yet run on Colab)
    README.md, requirements.txt, PLAN.md
    logs/                    smoke-test outputs (gitignored)
```

Google Drive: `MyDrive/emg2qwerty_data/89335547/` (same 18 files), runs go to `MyDrive/emg2qwerty_runs/<run_name>/`. Compute: Colab, about 100 units, L4 preferred.

## Done (do not redo)

- Handout, emg2qwerty paper and course code read. Data verified against `single_user.yaml` (16 train / 1 val / 1 test). Val session is 106,240 frames (14.2 min), test session 140,757 frames (18.8 min) at 125 Hz.
- All 6 encoders pass the CPU smoke test from the repo root (2 train sessions, 2 epochs with 1 warmup epoch, full val, full test). In every one the train loss falls from ~100-130 in the warmup epoch to ~3.4-5.8 in the second; val/test CER is 100% (all blanks), which is expected after one real epoch and only shows the pipeline runs. Outputs in `logs/<encoder>-s42/`, console logs in `logs/_smoke/`.
- Resume logic tested for real: killed a run mid-epoch 1, reran the same command, it resumed from `last.ckpt` and finished. Also tested: finished run is skipped; a changed config in the same directory is refused.
- README, requirements.txt, Colab notebook written. First commit made (local only).

## Decisions made this session (Alexander should know and be able to defend these)

1. **Transformer size.** The config in train.py was 22.5M parameters (d=768, FFN 2048), 4x the others. Now Linear 768->256 + 4 layers, d=256, 4 heads, FFN 1024 = 3,788,195 total. All six models are between 3.2M and 5.3M (exact table in PLAN.md). No conv subsampling (it would change the emission rate for one model only).
2. **Emission timing is the same for every model.** TDS maps T frames to T-124 emissions (unpadded convs), which lines emissions up with the labelled 4 s core of a window. RNN/Transformer keep length, so before this fix they also emitted over the 900 ms left padding, where keys are visible but unlabelled. Now `EMGModule.forward` drops the leading emissions so every model returns T-124 frames, stamped like TDS. Explained in the docstring of `src/lightning_module.py`.
3. **Test decoding is windowed for every model** (`EMGModule.forward_windowed`, used for `test/CER`): 622-frame windows (124 context + 498 emitting), stride 498, concatenated, then greedy CTC. Reason: the Transformer cannot attend over 140k frames, and all models must be scored the same way. For TDS, windowed == full-session exactly (verified numerically, max diff 0). Full-session decoding is also run and logged as `test_full/CER` for every model except the Transformer, so the report can state what windowing changes for the RNNs. On the smoke runs both are 100% (untrained), so the real comparison comes from the Colab runs: **report `test/CER` vs `test_full/CER` for TDS and BiLSTM (and the other RNNs) in the results table.**
4. **Causality checked, not assumed** (`tests/check_encoders.py`, bitwise perturbation test): TDS depends on exactly 125 frames (1 s) of past and 0 future frames, so "causal" in PLAN.md was right, with the caveat that windows carry 100 ms right padding that CTC can use as lookahead. Unidirectional LSTM: 0 future frames. The other four are not causal.
5. **PLAN.md now matches the code** (it listed unilstm h=384, hybrid h=256, Transformer with conv subsampling; code has h=512, h=192, no subsampling) and has exact parameter counts.
6. **train.py**: auto-resume from `<output_dir>/checkpoints/last.ckpt` only if `config.json` matches; skips finished runs; records git commit per (re)start; CSV logs in `csv/version_N/` (one per restart); logs `epoch_time_s` and test decode time; `np.Inf` shim for NumPy 2 on Colab.

## Stage 0 results (Colab L4, 2026-11-17)

- `tds-s0` (40 epochs): best val CER 23.11, test 23.77.
- `tds-e80-s0` (80 epochs): best val CER 18.92 at epoch 78, test 20.55 windowed = 20.55 full session, 40.6 min, train loss 0.21 vs val loss 0.85.
- Decision by Alexander: all Stage 1 runs use 80 epochs; `tds-e80-s0` is TDS seed 0. Run names are `<encoder>-e80-s<seed>`. Details and caveats for the report are in PLAN.md ("Stage 0 result").
- The lr panel in `curves()` was empty because of a plotting bug (lr rows have no epoch); fixed, and `curves()` now checks the logged lr against the schedule formula.

## Crash of bilstm-s0 (2026-11-17)

- `bilstm-s0` (old naming, started before the 80-epoch rename, so most likely a 40-epoch config; check its config.json) died after about 2 h with no visible error, because the old `run()` used `subprocess.run` and Colab does not show a child process's output.
- Fixed: `run()` now streams output into the cell and appends it to `<run>/train.log` on Drive, with `===== start` / `===== end <exit code>` lines (exit -9 = killed, usually out of RAM; no end line = the runtime died). `train.py` prints one timestamped line per epoch and before validate/test when not attached to a terminal, and enables faulthandler (segfaults print a traceback).
- Cause of the crash is still unknown. The last cell of the notebook shows how far it got (`load_metrics('bilstm-s0')`). **2 h is a warning sign for the budget**: TDS takes 0.51 min/epoch; if BiLSTM is near 3 min/epoch, 80 epochs is ~4 h (~7 units) per run and Stage 1 needs re-planning.
- `bilstm-s0` is not part of Stage 1; the queue uses `bilstm-e80-s0`. Names without `-e<epochs>` are now only accepted for folders that already exist, with epochs read from their config.json.
- kenlm: removed from requirements.txt. The install cell writes a stub `kenlm` module if the real one is missing (the course decoder imports kenlm at module level; only LM beam search uses it). Verified locally that the course greedy decoder imports and works with the stub.

## bilstm-e80-s0 and the full-session test pass (2026-11-17)

- `bilstm-e80-s0` trained fine: best val CER 17.59 at epoch 73, 34.9 min, 24.5 s/epoch. Then the test pass crashed in the full-session forward: `cuDNN error: CUDNN_STATUS_NOT_SUPPORTED` from `self.rnn(inputs)`. cuDNN's LSTM rejects the 140,757-step sequence. The windowed pass had already run (it runs first in `test_step`), but its CER was lost because the exception ended the test epoch before metrics were logged. No results.json was written.
- Fix (`src/lightning_module.py`): the full-session forward of RNN encoders (BiLSTM, BiGRU, uniLSTM, CNN+BiLSTM) runs with `torch.backends.cudnn.flags(enabled=False)`. Before it runs, its time is estimated from a 12,500-frame prefix; if the estimate exceeds `--test_full_budget_s` (default 300 s) the pass is skipped. A RuntimeError in the full-session pass is caught and recorded. Every outcome goes into `results.json` under `test_full` (`status` done / skipped / failed, `estimated_forward_s`, `time_s`, `reason` or `error`); `test_full/CER` exists only when the status is done. The windowed `test/CER` is the headline for every model and is never affected.
- Not yet verified on GPU: the cuDNN error cannot be reproduced on the Mac, and the native-kernel GPU time is unknown. On CPU the full-session BiLSTM forward was estimated at ~6 s and the whole full-session pass (forward + CTC loss + greedy decode) took 14-17 s. If the L4 estimate comes out above 300 s, the pass is skipped and results.json says so: then report full-session CER for TDS only and state why.
- Rerun after a crash: tested locally by deleting results.json from a finished smoke run. The rerun resumes from `last.ckpt` at the final epoch, trains nothing (0 s), then validates and tests. So `run('bilstm-e80-s0')` in Colab now just finishes the test pass. If the best checkpoint path in the callback state is missing, train.py falls back to the single non-`last` checkpoint in the folder.

## Seed 0 of all six done; move to T4 (2026-11-19)

- Seed-0 val / test windowed / test full: tds 18.92/20.55/20.55, bilstm 17.59/20.51/21.18, bigru 18.61/19.65/21.76, cnn-rnn 18.56/20.40/19.60, unilstm 20.98/23.02/22.43, xfmr 23.81/25.65/skipped. Table and reading in PLAN.md ("Stage 1 seed-0 results").
- Remaining compute: about 25 T4 GPU-hours. T4 epochs take ~105 s (TDS) vs ~30 s on L4.
- `--num_workers` now defaults to the CPU count (max 8); the T4 runtime has 2. Profiling (`scripts/profile_step.py`, on the Mac) says data loading is far from the bottleneck: the T4 is most likely GPU-bound. To confirm on the T4, run the profiler cell in the notebook once.
- New: `--lr` (peak lr; recorded in config.json only when not 1e-3, so old runs still resume), run names `<enc>[-lr<x>]-e80-s<seed>`, `--retest` (validation + test only on a finished run; old results kept as results.prev.json), and `test_predictions.npz` per run (target text, predicted text, per-frame argmax, for windowed and full-session decoding). All tested locally on smoke runs.
- Plan (PLAN.md "T4 plan"): retest the 6 seed-0 runs for predictions; seeds 1-2 only for TDS, BiLSTM, UniLSTM (seed 1 of all three first); one tuned Transformer `xfmr-lr3e-4-e80-s0` (peak lr 3e-4, one change, chosen on val against the 1e-3 run); then Stage 2 with three runs. About 23.5 of 25 hours.
- Windowed vs full-session gap for the RNNs is now an analysis item in PLAN.md (two competing mechanisms and how to test them from the saved predictions).

## Next steps, in order

1. In Colab: rerun the clone and run-helper cells, run the profiler cell once (paste its output to Claude), then the seed-0 retest cell, then the T4 RUN_QUEUE cell.
2. Before the tuned Transformer runs: look at `curves('xfmr-e80-s0')` (see PLAN.md: was train loss flat during the blank plateau?).
3. Build while the queue runs: Stage 2 sampling-rate code (decimation + n_fft/hop per rate, plus a matched SpecAugment frequency mask or a note), the analysis scripts (runs.csv, mean +- std tables, paired bootstrap, windowed vs full-session analysis from test_predictions.npz), then the report.
4. Decision for Alexander: Stage 2 direction with three runs (recommended: sampling rate; channel ablation only if time is freed).

## Open questions / issues

- **Channel-mask order (needs Alexander's OK).** The earlier note said to mask before RandomBandRotation. PLAN.md now recommends AFTER, with the reasoning: the channel index is the hardware electrode, so a missing electrode stays at the same index however the band sits. Not implemented yet.
- **docs/final_project.pdf is left out of the commit.** It is the course handout (with the Box data link); if the GitHub repo is public it probably should not be redistributed. Add it with `git add docs` if Alexander wants it in.
- **Metric naming.** The course `CharacterErrorRates` calls a character that is in the prediction but not in the target a "deletion" (`DER`), and the reverse an "insertion" (`IER`): the opposite of ASR convention (checked: `Levenshtein.editops('abc','ab')` gives `delete`). CER is unaffected. Swap or relabel in the error analysis and say so in the report.
- **Padding inside batches.** Windows at the end of a session are shorter and get zero-padded by the collate function. The BiLSTM backward pass and the Transformer attention see that padding (no mask). It affects very few windows; mention or fix if it shows up.
- **Transformer at lr 1e-3** with the shared schedule may train badly. The comparison rule is "same optimiser and schedule for all"; if it diverges, say so and treat a tuned-lr Transformer as a separate, clearly labelled run.
- **Compute estimates.** Only TDS is measured (40.6 min for 80 epochs on L4). The other models' times and the L4 units/h are still guesses; measure from the first seed of each.
- **Sampling-rate confound and channel-ablation details**: written into PLAN.md, to carry into the report.
- Run scripts from the repo root (train.py sets sys.path itself).

## Rules carried over

New run name for every config change; never resume across configs (train.py enforces it). Never select anything on test. 3 seeds for Stage 1, 1 seed for ablations with the Stage-1 seed spread as the noise floor. Don't edit third_party/. Explain choices to Alexander so he can defend them.

Commits: authored by Alexander only. Do not add Claude co-author or attribution lines to commit messages (his instruction, 2026-11-16).
