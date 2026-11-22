# emg2qwerty-temporal

Final project for ECE C147A/C247A (UCLA, Fall 2026): decoding QWERTY keystrokes
from wrist sEMG on the emg2qwerty dataset, single subject #89335547.

The question is how the temporal model affects decoding when everything else
is held fixed. All models share the course baseline's front end
(log-spectrogram, per-channel normalisation, rotation-invariant MLP), CTC
loss, optimiser, schedule, augmentation and decoding. Only the temporal
encoder changes: TDS ConvNet (baseline), BiLSTM, BiGRU, unidirectional LSTM,
CNN+BiLSTM hybrid, Transformer. `PLAN.md` has the experiment table.

## Layout

```
src/temporal_encoders.py   RNN, CNN+RNN and Transformer encoders
src/lightning_module.py    EMGModule: shared front end + any encoder + CTC head
src/transforms.py          anti-aliased downsampling for the sampling-rate experiment
scripts/train.py           train, then validate and test with the best-val-CER checkpoint
scripts/analyze.py         error analysis of finished runs (tables and figures in report/)
scripts/profile_step.py    time data loading vs GPU compute vs decoding per training step
tests/check_encoders.py    parameter counts, emission timing, causality, windowed decoding
notebooks/colab_run.ipynb  Colab runner (setup, resumable runs, run queue)
PLAN.md                    experiment plan and compute budget
third_party/emg2qwerty/    course repo, not tracked here (see Setup)
data/89335547/             18 session files, not tracked here (see Setup)
```

## Setup

```bash
git clone https://github.com/alexander-lio/emg2qwerty-temporal.git
cd emg2qwerty-temporal

# Course repo at the commit this project was developed against. It is used
# as a library and is never edited.
git clone https://github.com/Calvin-Pang/emg2qwerty.git third_party/emg2qwerty
git -C third_party/emg2qwerty checkout 376923bcb4892d8cddae0ca7cd3d472ae11d93aa

python -m venv .venv && source .venv/bin/activate
pip install torch torchaudio
pip install -r requirements.txt
pip install https://github.com/kpu/kenlm/archive/master.zip   # see below
```

kenlm: the course decoder imports it at module level, but only its LM
beam-search decoder uses it, and this project decodes greedily. If kenlm
does not build, any module named `kenlm` that imports cleanly will do; the
Colab install cell writes such a stub (it raises if a language model is
ever requested).

Data: download subject #89335547 from the course Box link (in the handout)
and put the 18 `.hdf5` files in `data/89335547/`. The train/val/test split
(16/1/1 sessions) is read from
`third_party/emg2qwerty/config/user/single_user.yaml`.

## Running

Run everything from the repo root.

```bash
# Model checks, 5-10 minutes on CPU
python tests/check_encoders.py

# CPU smoke test: 2 training sessions, 2 epochs, full validation and test
python scripts/train.py --smoke --encoder bilstm

# Full run (GPU)
python scripts/train.py --encoder bilstm --seed 0 --max_epochs 80 \
    --data_root data/89335547 --output_dir logs/bilstm-e80-s0

# Same at 500 Hz EMG instead of 2 kHz (sampling-rate experiment)
python scripts/train.py --encoder bilstm --seed 0 --max_epochs 80 --sample_rate_hz 500 \
    --data_root data/89335547 --output_dir logs/bilstm-sr500-e80-s0

# Validation + test only, from the best checkpoint of an existing run (no training).
# Refuses a folder with more than one candidate checkpoint (a restarted run);
# skips runs marked NO_PREDICTIONS.txt.
python scripts/train.py --encoder bilstm --retest --output_dir logs/bilstm-e80-s0

# Only write val_predictions.npz (val session, windowed and symmetric); results.json untouched
python scripts/train.py --encoder bilstm --retest --val_predictions_only --output_dir logs/bilstm-e80-s0

# Error analysis over all runs in a folder
python scripts/analyze.py --runs_dir logs --data_root data/89335547 --out report
```

`--encoder` is one of `tds`, `bilstm`, `bigru`, `unilstm`, `cnn_rnn`,
`transformer`. The reported runs used `notebooks/colab_run.ipynb` on Google
Colab, which calls the same script.

Each run directory holds:

- `config.json`: the run configuration and the git commit(s) it ran under
- `checkpoints/`: `last.ckpt` and the best-val-CER checkpoint
- `csv/version_N/metrics.csv`: loss, CER, learning rate and seconds per epoch
  (one `version_N` per start; N > 0 means the run was resumed)
- `results.json`: validation and test metrics of the best-val-CER checkpoint:
  `test/CER` (windowed, the headline), `test_sym/CER` (the same windows with
  1 s of extra future context) and `test_full/CER` (whole session at once)
- `test_predictions.npz`: target text, predicted text and per-frame argmax
  for each of those three decodings (input to `scripts/analyze.py`)
- `val_predictions.npz`: the same for the validation session, windowed and
  symmetric (input to the boundary-rule check in `scripts/analyze.py`)

`report/` holds the output of `scripts/analyze.py` on the reported runs
(tables, figures, `analysis.md`).

A retest of the same checkpoint is not bitwise reproducible on GPU (cuDNN RNN
kernels): CERs can move by a few hundredths. The reported values are those in
each run's latest `results.json`.

A run resumes from `last.ckpt` if its directory already exists, but only if
`config.json` matches the requested configuration. A changed configuration
needs a new output directory. A directory with `results.json` is finished
and is skipped.

## Two conventions that differ from the course baseline

Both are explained at the top of `src/lightning_module.py`.

**Emission timing.** The TDS baseline turns T input frames into T - 124
emissions (its convolutions are unpadded), which lines the emissions up with
the labelled part of each training window. RNNs and Transformers keep the
sequence length, so the first 124 emissions of those models are dropped.
Every model then has the same input/output timing as TDS.

**Test decoding.** The baseline decodes the test session in one piece. A
Transformer cannot (attention memory grows with T squared), so the test
score of every model, `test/CER`, comes from sliding-window decoding with
the same window layout as training. For TDS this is identical to
full-session decoding. Full-session decoding is also reported as
`test_full/CER` for the models that can run it.

Note on metric names: the course code's `DER` counts characters that are in
the prediction but not in the target, and `IER` the reverse. That is the
opposite of the usual ASR naming of deletions and insertions. `CER` is
unaffected.
