# HANDOFF (read this first)

State as of 2026-11-22 (evening). Read this, then `PLAN.md`, then `../claude_code_prompt.md` (the full brief, including rubric and quality bar), then continue from "Next steps".

## Layout (verified)

```
final_project/
  claude_code_prompt.md      full brief for the project (read it)
  final_project.pdf          handout (also in docs/, which is NOT committed, see Open questions)
  .venv/                     local Python env: ../.venv/bin/python (outside the repo on purpose; no pandas/matplotlib in it)
  emg2qwerty-temporal/       MY REPO = the submission. Work only in here. Remote: github.com/alexander-lio/emg2qwerty-temporal (ask before every push)
    data/89335547/           18 .hdf5 sessions, 4.5 GB (gitignored)
    third_party/emg2qwerty/  course repo, Calvin-Pang/emg2qwerty @ 376923bcb4892d8cddae0ca7cd3d472ae11d93aa (gitignored, DO NOT EDIT)
    src/temporal_encoders.py RNNEncoder, CNNRNNEncoder, PositionalEncoding, TransformerEncoder
    src/lightning_module.py  EMGModule (shared front end + any temporal encoder + CTC; emission trim; windowed test decoding)
    src/transforms.py        Downsample + front_end(rate): sampling-rate experiment (Stage 2)
    scripts/train.py         --encoder {tds,bilstm,bigru,unilstm,cnn_rnn,transformer} --seed --max_epochs --warmup_epochs --lr --sample_rate_hz --retest --data_root --output_dir --accelerator --smoke
    scripts/analyze.py       error analysis from test_predictions.npz -> report/ (tables, figures, analysis.md)
    scripts/profile_step.py  data loading vs GPU compute vs decode per training step
    tests/check_encoders.py  exact param counts, output lengths, measured past/future context, windowed-decoding checks
    notebooks/colab_run.ipynb  Colab runner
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

## Stage 1 done; retest fix, Stage 2 code, analysis script (2026-11-20)

- Stage 1 results (Alexander's numbers, table with mean ± sd in PLAN.md "Stage 1 results, all seeds"): test windowed TDS 21.14 ± 0.62, BiLSTM 19.84 ± 0.94, UniLSTM 22.64 ± 0.47 (3 seeds each); BiGRU 19.65, CNN+BiLSTM 20.14, Transformer 25.49 (2 seeds). Val CER for all seeds is in PLAN.md. BiLSTM beats UniLSTM by 2.5-3.4 points on every seed. BiLSTM full session 21.18 / 29.63 / 16.90: seed 1 collapses on the full session.
- `xfmr-lr3e-4-e80-s0`: val 62.43, test 64.02, blank until about epoch 26. The lr hypothesis is rejected; the Transformer row stays at lr 1e-3 (val rule). Written up in PLAN.md.
- **--retest fixed.** It used to go through `trainer.fit` from last.ckpt and relied on Lightning seeing the run as complete; it also needed results.json and the exact config. Now `--retest` never builds a fit loop: it finds the best-val checkpoint (file name from the ModelCheckpoint state stored in last.ckpt, looked up in the run's own checkpoints/ folder; fallback: the only non-last checkpoint), loads it with `EMGModule.load_from_checkpoint`, and runs `trainer.validate` + `trainer.test` on a Trainer with no logger and no checkpointing. It works on runs without results.json (crashed in test), keeps the old results.json as results.prev.json and keeps its training fields, takes the sampling rate from the run's config.json, and exits cleanly with "nothing to do (skipped)" if there is no best checkpoint or no folder.
- **summary() 'peak lr' showed 0.0**: `.round(2)` rounded 0.001 to 0.0. Now the column is text (`1e-03` -> `0.001`, `0.0003`); new column 'EMG Hz'.
- **Notebook**: the seed-0 retest cell is replaced by one that lists every run with checkpoints but no test_predictions.npz and retests them. New Stage 2 queue cell and an analysis cell (section 4).
- **Stage 2 = sampling rate, TDS and BiLSTM, seed 0** (Alexander's choice). `--sample_rate_hz {1000,500,250}`, run names `<enc>-sr<Hz>-e80-s0`. Anti-aliased decimation with `scipy.signal.resample_poly` after windowing/rotation/jitter, before the spectrogram; n_fft/hop scaled so frames stay at 125 Hz (622 per window at every rate, checked); SpecAugment frequency mask scaled with the number of bins. Confounds (smaller MLP input 528 -> 272/144/80, fewer parameters, coarser freq masking, 5 x factor ms filter lookahead) are in PLAN.md "Stage 2e".
- **scripts/analyze.py**: S/D/I (deletion = missed target character; the course metric swaps the names), top confusions + QWERTY-neighbour rate vs chance, left vs right hand, paired bootstrap over the 153 test utterances (BiLSTM vs TDS, BiLSTM vs UniLSTM; utterance-only and seeds+utterances intervals), windowed vs full-session gap with a paired bootstrap, error rate by position in the decoding window and by minute into the session. Needs numpy, Levenshtein, PyYAML and the course package; matplotlib optional (figures). Tested on synthetic runs with planted patterns (all recovered). Not yet run on real predictions.
- **CPU smoke tests (2026-11-20, `logs/_smoke/srtest.log`)**: TDS at 250 Hz (4,949,251 params, 344,064 fewer than at 2 kHz, all in the MLP's first layer; train loss 121 -> 3.4) and BiLSTM at 1000 Hz (3,938,723 params; 105 -> 3.3) run end to end, including the full-session test. Every rate gives 622 frames per training window. Retest checks: retest of the 1000 Hz run without `--sample_rate_hz` takes 1000 from config.json, last.ckpt untouched, training time kept; folder without checkpoints and missing folder -> "nothing to do (skipped)", exit 0; old-style 2 kHz run (no sample_rate key) retests fine; run with a best checkpoint but no results.json retests and writes it. `tests/check_encoders.py` not rerun (encoders unchanged).

## Stage 2 and third seeds done; bigru-e80-s0 broken by a retest (2026-11-21)

- All training is done. Sampling rate, seed 0, windowed test: TDS 20.55 / 20.40 / 21.87 / 24.21 at 2000 / 1000 / 500 / 250 Hz (full = windowed); BiLSTM 20.51 / 18.02 / 19.04 / 22.09 (full session 21.18 / 25.42 / 23.23 / 21.96). Third seeds: bigru-e80-s2 20.60, cnn-rnn-e80-s2 20.75, xfmr-e80-s2 25.78. Tables and reading in PLAN.md (Stage 1 table, "Stage 2e"). Val, sampling rate: TDS 18.92 / 18.17 / 18.90 / 22.88, BiLSTM 17.59 / 16.95 / 17.90 / 21.71. Val, s2: bigru 19.10, cnn-rnn 18.25, xfmr 24.57. On val, 500 Hz is flat for both models and 250 Hz costs about 4 points. The test-only changes at 500 Hz (TDS +1.32, BiLSTM -1.47) and the BiLSTM test gain at 1000 Hz (-2.49, val only -0.64) are not claimed.
- **bigru-e80-s0 broke.** It was the run that once restarted training by accident in its own folder, so `checkpoints/` held the original best checkpoint plus the restart's `epoch=1` checkpoint and a `last.ckpt` whose ModelCheckpoint state names `epoch=1` as best. The "runs without test predictions" retest trusted last.ckpt and wrote val/test CER 100 (best epoch 1). The original results (18.61 / 19.65 / 21.76) are in results.prev.json, which also names the original best checkpoint.
- **Repair cell** (notebook, before section 4). It lists checkpoints/ (epoch, step, stored best val CER, mtime) and checks results.prev.json says val 18.61. Then:
  - If the original checkpoint is there and the other files are the restart's (epoch ≤ 1, last.ckpt older than the original best epoch): backs up results.prev.json as results.orig.json, moves the bad results.json/npz aside as `*.bad.*`, restores results.prev.json as results.json (so the retest keeps the original training fields), deletes the epoch=1 checkpoint and last.ckpt, retests, and checks val/test/full against 18.61 / 19.65 / 21.76.
  - If the original checkpoint is gone: restores results.prev.json, moves the bad npz aside and writes `NO_PREDICTIONS.txt`.
  - Either way, the restart's `csv/version_N` is renamed `restart_version_N` so curves() shows the original run.
  - Tested locally on a simulated folder (both branches).
- **Guards so this cannot repeat:**
  - `--retest` refuses when checkpoints/ holds other checkpoints besides last.ckpt and the named best one (save_top_k=1 leaves exactly one per run).
  - It skips runs with `NO_PREDICTIONS.txt`.
  - It never overwrites an earlier backup: results.prev.json, then results.prev1.json, and so on.
  - Tested locally.
- **Left out of summary(), missing_predictions() and analyze.py:** `bilstm-s0` (pre-rename duplicate of bilstm-e80-s0; `IGNORE_RUNS` in the notebook and in analyze.py, `--ignore` for more) and any run with `NO_PREDICTIONS.txt`. analyze.py prints them and lists them at the top of analysis.md. summary() has a new 'predictions' column (yes / missing / no (checkpoint lost)).
- The notebook's analysis cell adds the pairs bilstm-sr1000-e80:bilstm-e80, bilstm-sr250-e80:bilstm-e80 and tds-sr250-e80:tds-e80. These are single-seed groups (checked on synthetic runs: tables work, sd blank).

## First real analysis; symmetric-context decoding (2026-11-22)

- **report/ committed.** It is the first analyze.py run on real predictions, copied from Drive. bigru-e80-s0 went down the "checkpoint gone" branch of the repair cell (best checkpoint epoch=76 lost), so it is marked NO_PREDICTIONS; its original results.json is restored.
- **unilstm-e80-s0 and cnn-rnn-e80-s0 are missing from report/ with no reason given.** The old analyze.py dropped folders without test_predictions.npz silently. Their Drive folders could not be checked from here.
  - Now analyze.py lists every skipped folder with its reason.
  - A notebook cell ("unilstm-e80-s0 and cnn-rnn-e80-s0") shows each folder and the end of train.log. It retests with `--ckpt <best checkpoint named in results.json>`, which also avoids the restart problem, and checks that val CER is unchanged. If that checkpoint is gone, it writes NO_PREDICTIONS.txt with the reason.
- **`--ckpt` for `--retest`:** evaluates a named checkpoint and skips the last.ckpt lookup and the ambiguity guard. results.json records `retest.checkpoint_from`.
- **Symmetric-context test decoding (`test_sym/CER`).**
  - Why: the window-position table shows the window-end spike (last 0.4 s) for the bidirectional models only.
  - What: `forward_windowed(future=124)` decodes the same windows with 1 s of extra right context and keeps the same emissions.
  - It runs in every test pass (`--test_future_frames`, default 124; not in config.json, so resume is unaffected) and is saved as `test_sym` in test_predictions.npz.
  - Checked: `tests/check_encoders.py` gives max diff 0 vs windowed for TDS and UniLSTM, differences for the other four, and correct handling of the last windows. A CPU retest of two smoke runs (BiLSTM with `--ckpt`, TDS) writes test_sym metrics and npz entries.
  - The prediction is in PLAN.md, written before running.
  - In the outputs: summary() has a 'test CER (symmetric)' column. analyze.py adds columns in runs/groups, a `symmetric` bootstrap table, a symmetric row in the window-position table and figure, and a `gap_drift` table.
  - **On val too (Alexander's request):** the same pass decodes the val session like the test session, windowed and symmetric (`val_win/CER`, `val_sym/CER` in results.json `val_metrics`; `val_session_cers()` in train.py, outside Lightning).
    - The val effect is val_sym - val_win. `val/CER` (training-style windows) is a different decoding and stays the selection metric.
    - The val columns show up in summary(), in analyze.py's runs and groups tables and in the symmetric table. The claim needs val and test to agree.
    - CPU smoke retest OK (val session about 8 s for both passes on the Mac).
  - **Latency:** symmetric decoding waits for 1 s of future EMG, so it is an offline-accuracy result, not a free gain for real-time typing; TDS and UniLSTM need no lookahead. This is in PLAN.md and in the analyze.py table note.
- **Level shift, not drift:** the full-session BiLSTM excess is there from minute 0 and does not grow (PLAN.md, the analysis item). The wording in analyze.py and report/analysis.md is fixed. analysis.md has a hand-added level-shift table until the next regeneration. Do not write "state degrades over time" in the report.

## Symmetric results; window-boundary analysis (2026-11-22, later)

- **Second analysis in report/** (23 runs). Left out with reasons: bigru-e80-s0, unilstm-e80-s0 and cnn-rnn-e80-s0 (best checkpoints lost; results.json kept, so their CERs stand), bilstm-s0 (duplicate).
- **Symmetric pass incomplete.** tds-e80 s1/s2, cnn-rnn-e80-s1, xfmr-e80-s1 and the 500/1000 Hz runs (TDS and BiLSTM) were not retested; why the loop stopped is not visible from here (most likely the Colab session ended). The cell now prints a plan (full retest / val predictions only / done / skip, with reasons), shows [k/n] progress, keeps going past a failing run, and can be rerun: finished runs are skipped.
- **Results vs prediction** (PLAN.md): TDS and UniLSTM 0.00 on both splits. BiGRU -1.32 test / -1.04 val; BiLSTM s0 and s2 improve, s1 gets worse (+0.76 / +1.90); Transformer no clear effect. The last 0.4 s is flattened, but the first 0.4 s got worse (BiGRU 26.6 -> 30.8, BiLSTM 23.1 -> 27.8), against the prediction.
- **bilstm-e80-s1 is fragile to inputs longer than its training windows** (worse with symmetric windows and +9.38 on the full session). PLAN.md has a prediction for the pending sr500/sr1000 BiLSTM runs as a test of this link.
- **GPU nondeterminism.** Retests moved some CERs by up to 0.05 (bigru-s2 20.60 -> 20.62, unilstm-s1 22.78 -> 22.82, bilstm-sr250 22.09 -> 22.04, and val by similar amounts). PLAN.md now uses the latest results.json values everywhere (report/tables/runs.csv). The notebook's val check after a retest allows 0.1.
- **Window-boundary analysis** (Alexander's hypothesis: a keystroke near the boundary is emitted at the end of window k and again at the start of window k+1). It is in analyze.py, from the saved argmax, with no GPU:
  - `window_position_sdi`: window position split into sub/del/ins;
  - `boundary_repeats`: the same character on both sides of a boundary, by gap, per 100 boundaries, with full session as the base rate;
  - `boundary_rule`: drop window k+1's copy when it repeats window k's last character within 12 frames (fixed in advance). It is applied to the symmetric decoding, with a paired bootstrap on test and a val sweep of the gap for sensitivity only.
  - Predictions are in PLAN.md, written before running.
  - Tested on fake runs with planted duplicates: they were found (97% with one copy counted as an insertion), the rule removed exactly them, and TDS was unchanged.
- **val_predictions.npz.** Every retest now writes the val session predictions, windowed and symmetric, for the val side of the boundary rule. `--retest --val_predictions_only` (notebook: `run(name, retest=True, val_only=True)`) writes only that file and leaves results.json alone, so already-retested runs do not get their test numbers re-decoded. CPU smoke tests OK for both paths.
- `emg2qwerty_report/` (a copy of the Drive output that landed in the repo) is gitignored. It is identical to report/ and can be deleted.

## Final analysis and report draft (2026-11-22, night)

- **Final report/ committed; the analysis is frozen.** Boundary results against the predictions are in PLAN.md ("Results of the final analysis"). Duplicates are confirmed. The pre-registered 12-frame rule gives -0.31 (BiGRU) and -0.11 (BiLSTM) on test, and costs TDS/UniLSTM nothing. Many duplicates are 13-25 frames apart.
- **Seven runs could not be re-decoded** (best checkpoints deleted, Drive trash empty): bilstm-sr1000, bilstm-sr500, cnn-rnn-s1, tds-e80-s2, tds-sr1000, tds-sr500, xfmr-s1. Their windowed/full CERs and predictions are intact. The listing is in PLAN.md, the paper (Methods, Statistics) and report/paper/CLAIMS.md. The planned fragility test (sr1000/sr500) could not be run.
- **Report draft: report/paper/.**
  - `main.tex` uses the NeurIPS 2024 style with [final]. Build with `tectonic main.tex`; the figures come from `python report/paper/make_figures.py`, run from the repo root (needs matplotlib).
  - `CLAIMS.md` lists every claim with its exact numbers and source; each claim in main.tex has a `% src:` comment.
  - The main text is about 5.7 pages, under the 7-page limit.
  - Contribution and AI Usage are red placeholders for Alexander.
  - The footer notice is changed from "NeurIPS 2024" to the course name (in main.tex; the .sty is unchanged).

## Next steps, in order

**Analysis freeze (Alexander, 2026-11-22):** after the Colab run below, the analysis is frozen: no new experiments, decoding modes or tables. Step 4's report/ is the final analysis; whatever its tables show (including predictions that turn out wrong) goes into the report as it is. Next is the report draft.


1. In Colab: pull, then rerun the setup and run-helper cells.
2. Run the symmetric-context cell. Check its plan: the runs listed above should show "full retest", and the runs already done should show "val predictions only". Rerun the cell after a disconnect.
3. Check that TDS and UniLSTM show 0.00 on both splits for the new runs, and that bilstm-sr500/sr1000 match the fragility prediction in PLAN.md.
4. Rerun the analysis cell, copy the output into `report/`, commit it. Compare `window_position_sdi`, `boundary_repeats` and `boundary_rule` with the predictions in PLAN.md (boundary analysis section).
5. Freeze (done). Report draft in report/paper/: Alexander reviews CLAIMS.md and writes the Contribution and AI Usage statements.

## Open questions / issues

- **Channel-mask order (needs Alexander's OK).** The earlier note said to mask before RandomBandRotation. PLAN.md now recommends AFTER, with the reasoning: the channel index is the hardware electrode, so a missing electrode stays at the same index however the band sits. Not implemented yet.
- **docs/final_project.pdf is left out of the commit.** It is the course handout (with the Box data link); if the GitHub repo is public it probably should not be redistributed. Add it with `git add docs` if Alexander wants it in.
- **Metric naming.** The course `CharacterErrorRates` calls a character that is in the prediction but not in the target a "deletion" (`DER`), and the reverse an "insertion" (`IER`): the opposite of ASR convention (checked: `Levenshtein.editops('abc','ab')` gives `delete`). CER is unaffected. `scripts/analyze.py` uses the ASR convention (its own editops(target, pred)); the logged IER/DER in results.json keep the course naming. Say so in the report. (So the "IER ~57" of xfmr-lr3e-4 is in fact ~57% deletions: missed characters.)
- **Padding inside batches.** Windows at the end of a session are shorter and get zero-padded by the collate function. The BiLSTM backward pass and the Transformer attention see that padding (no mask). It affects very few windows; mention or fix if it shows up.
- **Transformer**: lr 3e-4 was tried and rejected on val (PLAN.md). The 1e-3 row is the reported one.
- **Sampling-rate confound and channel-ablation details**: written into PLAN.md, to carry into the report.
- Run scripts from the repo root (train.py sets sys.path itself).

## Rules carried over

New run name for every config change; never resume across configs (train.py enforces it). Never select anything on test. 3 seeds for Stage 1, 1 seed for ablations with the Stage-1 seed spread as the noise floor. Don't edit third_party/. Explain choices to Alexander so he can defend them.

Commits: authored by Alexander only. Do not add Claude co-author or attribution lines to commit messages (his instruction, 2026-11-16).
