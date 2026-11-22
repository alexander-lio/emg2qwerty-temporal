"""Training script for emg2qwerty experiments.

Run from the repo root.

Usage (CPU smoke test: 2 train sessions, 2 epochs, 1 warmup epoch):
    python scripts/train.py --smoke --encoder bilstm

Usage (full run, meant for Colab):
    python scripts/train.py --encoder tds --seed 0 --max_epochs 40 \
        --data_root /content/data/89335547 --output_dir <drive>/tds-s0

Encoder types: tds, bilstm, bigru, unilstm, cnn_rnn, transformer

Sampling-rate experiment: --sample_rate_hz 1000/500/250 decimates the 2 kHz
EMG (anti-aliased) and scales the STFT to keep 125 frames/s; see
src/transforms.py.

Resuming: if <output_dir>/checkpoints/last.ckpt exists, training resumes from
it, but only if the saved config.json matches the current config exactly.
A changed config needs a new run name (new output_dir). If results.json
already exists the run is finished and the script exits without doing anything.

--retest: no training at all. Loads the best-val-CER checkpoint of an existing
run directly, reruns validation + test, and writes results.json and
test_predictions.npz (an older results.json is kept as results.prev.json, or
results.prev1.json, ... if that name is taken).
The data front end (sampling rate) is taken from the run's config.json.
Exits cleanly, doing nothing, if the run has no best checkpoint or a
NO_PREDICTIONS.txt marker (its original best checkpoint is lost). Refuses if
checkpoints/ holds other checkpoints besides last.ckpt and the best one: that
happens when a run was restarted in the same folder, and then last.ckpt (which
names the best checkpoint) may belong to the restart, not the original run.
`--ckpt <file name>` picks the checkpoint explicitly (no lookup, no check).

Test passes: windowed (`test/CER`, the headline), symmetric-context windowed
(`test_sym/CER`: the same windows with --test_future_frames extra future
frames, default 124; 0 turns it off; see src/lightning_module.py), and full
session (`test_full/CER`). The validation session is also decoded the way the
test session is, windowed (`val_win/CER`) and symmetric (`val_sym/CER`), so
the symmetric-context effect can be read on val (val_sym - val_win) and not
on test alone. `val/CER` (training-style windows) stays the selection metric.
--test_future_frames is a test-time setting, not part of the run config, so
it can change on --retest.

val_predictions.npz holds the val session's predictions for both modes (same
keys as test_predictions.npz), so post-hoc decoding rules can be checked on
val with scripts/analyze.py. `--retest --val_predictions_only` writes just
that file for a finished run and leaves results.json alone.

GPU nondeterminism: a retest of the same checkpoint can move CERs by a few
hundredths (cuDNN RNN kernels are not bitwise deterministic). The values in
the latest results.json are the reported ones.
"""

import argparse
import faulthandler
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# Ensure project root and third-party package are on sys.path
_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _SCRIPT_DIR.parent
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / "third_party" / "emg2qwerty"))

# PL 1.8 + torch>=2.6: torch.load defaults to weights_only=True, which
# rejects OmegaConf objects stored in PL checkpoints. Patch it.
import torch
_orig_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)
torch.load = _patched_torch_load

import numpy as np
if not hasattr(np, "Inf"):
    # pytorch-lightning 1.8.6 (pinned by the course repo) uses np.Inf, which
    # NumPy 2 removed. Colab ships NumPy 2.
    np.Inf = np.inf

import pytorch_lightning as pl
import yaml
from omegaconf import OmegaConf
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import ConcatDataset, DataLoader

from emg2qwerty.data import WindowedEMGDataset
from emg2qwerty.transforms import (
    Compose,
    ForEach,
    LogSpectrogram,
    RandomBandRotation,
    SpecAugment,
    TemporalAlignmentJitter,
    ToTensor,
)

from src.lightning_module import EMGModule
from src.transforms import SAMPLE_RATES_HZ, Downsample, front_end


# --- Encoder configs (PLAN.md lists these with exact parameter counts) ---

ENCODER_CONFIGS = {
    "tds": {
        "encoder_type": "tds",
        "encoder_kwargs": {
            "block_channels": [24, 24, 24, 24],
            "kernel_width": 32,
        },
    },
    "bilstm": {
        "encoder_type": "rnn",
        "encoder_kwargs": {
            "hidden_size": 256,
            "num_layers": 2,
            "rnn_type": "LSTM",
            "bidirectional": True,
            "dropout": 0.1,
        },
    },
    "bigru": {
        "encoder_type": "rnn",
        "encoder_kwargs": {
            "hidden_size": 256,
            "num_layers": 2,
            "rnn_type": "GRU",
            "bidirectional": True,
            "dropout": 0.1,
        },
    },
    "unilstm": {
        "encoder_type": "rnn",
        "encoder_kwargs": {
            "hidden_size": 512,
            "num_layers": 2,
            "rnn_type": "LSTM",
            "bidirectional": False,
            "dropout": 0.1,
        },
    },
    "cnn_rnn": {
        "encoder_type": "cnn_rnn",
        "encoder_kwargs": {
            "tds_channels": 24,
            "tds_kernel_width": 16,
            "num_tds_blocks": 2,
            "rnn_hidden_size": 192,
            "rnn_num_layers": 1,
            "dropout": 0.1,
        },
    },
    "transformer": {
        "encoder_type": "transformer",
        "encoder_kwargs": {
            "d_model": 256,
            "nhead": 4,
            "num_layers": 4,
            "dim_feedforward": 1024,
            "dropout": 0.1,
        },
    },
}


# A segfault or fatal signal in C code (CUDA, cuDNN, h5py) prints a Python
# traceback instead of the process vanishing silently.
faulthandler.enable()


def log(msg: str) -> None:
    """Timestamped line, flushed at once so it reaches a pipe/log file."""
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


class EpochSummary(pl.Callback):
    """One plain line per epoch. Used instead of the progress bar when stdout
    is not a terminal (Colab's run() pipes it into train.log), where a
    progress bar turns into one enormous line per epoch."""

    def on_train_epoch_start(self, trainer, pl_module):
        # lr used during this epoch (the epoch-level scheduler steps before
        # on_train_epoch_end, so reading it there gives the next epoch's lr)
        self._lr = trainer.optimizers[0].param_groups[0]["lr"]

    def on_train_epoch_end(self, trainer, pl_module):
        m = {k: float(v) for k, v in trainer.callback_metrics.items()}
        lr = self._lr
        fmt = lambda k: f"{m[k]:.4g}" if k in m else "n/a"
        log(f"epoch {trainer.current_epoch + 1}/{trainer.max_epochs}  "
            f"train/loss {fmt('train/loss')}  val/loss {fmt('val/loss')}  "
            f"val/CER {fmt('val/CER')}  lr {lr:.3g}  "
            f"epoch_time_s {fmt('epoch_time_s')}")


class EpochTimer(pl.Callback):
    """Logs wall-clock seconds per training epoch (training batches only,
    validation excluded) as `epoch_time_s` in metrics.csv."""

    def on_train_epoch_start(self, trainer, pl_module):
        self._t0 = time.time()

    def on_validation_epoch_start(self, trainer, pl_module):
        # Only during fit: skip the sanity check and the final trainer.validate().
        if trainer.state.fn == "fit" and not trainer.sanity_checking:
            pl_module.log("epoch_time_s", time.time() - self._t0)


def git_commit_hash() -> str:
    """Commit hash of this repo ('+dirty' if there are uncommitted changes)."""
    try:
        run = lambda *cmd: subprocess.run(
            cmd, cwd=_PROJECT_ROOT, capture_output=True, text=True, check=True
        ).stdout.strip()
        commit = run("git", "rev-parse", "HEAD")
        dirty = run("git", "status", "--porcelain", "--untracked-files=no")
        return commit + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def default_num_workers() -> int:
    """DataLoader workers: one per CPU the process may use, at most 8.

    Colab's T4 runtime has 2 CPUs; asking for more workers than CPUs makes
    them compete with the main process (which also runs the per-batch greedy
    decode) and PyTorch warns about it. The main process needs a CPU too, but
    workers spend part of their time waiting on HDF5 reads, so one worker per
    CPU measured best (scripts/profile_step.py)."""
    try:
        n = len(os.sched_getaffinity(0))  # respects container CPU limits (Linux)
    except AttributeError:
        n = os.cpu_count() or 1
    return max(1, min(n, 8))


def load_session_list(config_path: Path) -> dict:
    """Load train/val/test session lists from single_user.yaml."""
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    splits = {}
    for split in ["train", "val", "test"]:
        splits[split] = [entry["session"] for entry in cfg["dataset"][split]]
    return splits


def build_transforms(fe: dict, train: bool = True):
    """Transform pipeline of the baseline config, plus the downsampling step
    of the sampling-rate experiment (a no-op at 2 kHz). fe = front_end(rate)."""
    spectrogram = [
        Downsample(fe["downsample_factor"]),
        LogSpectrogram(n_fft=fe["n_fft"], hop_length=fe["hop_length"]),
    ]
    if train:
        return Compose([
            ToTensor(fields=["emg_left", "emg_right"]),
            ForEach(transform=RandomBandRotation(offsets=[-1, 0, 1])),
            TemporalAlignmentJitter(max_offset=120),  # 2 kHz samples (60 ms)
            *spectrogram,
            SpecAugment(
                n_time_masks=3,
                time_mask_param=25,
                n_freq_masks=2,
                freq_mask_param=fe["freq_mask_param"],
            ),
        ])
    else:
        return Compose([
            ToTensor(fields=["emg_left", "emg_right"]),
            *spectrogram,
        ])


def build_datasets(
    data_root: Path,
    session_splits: dict,
    sample_rate_hz: int = 2000,
    window_length: int = 8000,
    padding: tuple = (1800, 200),
    max_train_sessions: int = -1,
):
    """Build train/val/test datasets. Windows and padding are in 2 kHz
    samples at every sampling rate: the dataset cuts windows from the raw
    2 kHz recording and the transform downsamples them afterwards."""
    fe = front_end(sample_rate_hz)
    train_transform = build_transforms(fe, train=True)
    eval_transform = build_transforms(fe, train=False)

    train_sessions = session_splits["train"]
    if max_train_sessions > 0:
        train_sessions = train_sessions[:max_train_sessions]

    train_dataset = ConcatDataset([
        WindowedEMGDataset(
            data_root / f"{s}.hdf5",
            transform=train_transform,
            window_length=window_length,
            padding=padding,
            jitter=True,
        )
        for s in train_sessions
    ])

    val_dataset = ConcatDataset([
        WindowedEMGDataset(
            data_root / f"{s}.hdf5",
            transform=eval_transform,
            window_length=window_length,
            padding=padding,
            jitter=False,
        )
        for s in session_splits["val"]
    ])

    test_dataset = ConcatDataset([
        WindowedEMGDataset(
            data_root / f"{s}.hdf5",
            transform=eval_transform,
            window_length=None,
            padding=(0, 0),
            jitter=False,
        )
        for s in session_splits["test"]
    ])

    return train_dataset, val_dataset, test_dataset


# A run folder with this file has no valid predictions (e.g. its original best
# checkpoint was lost); the file holds the reason. --retest and analyze.py skip it.
NO_PREDICTIONS_MARKER = "NO_PREDICTIONS.txt"


def checkpoint_best_score(path: str) -> float | None:
    """Best val CER stored in a checkpoint's own ModelCheckpoint state (at save
    time, that is its own score, since it was the best so far)."""
    try:
        state = torch.load(path, map_location="cpu", weights_only=False)
        for key, cb in state.get("callbacks", {}).items():
            if "ModelCheckpoint" in str(key) and cb.get("best_model_score") is not None:
                return float(cb["best_model_score"])
    except Exception as e:
        print(f"could not read the callback state of {path}: {e}")
    return None


def find_best_checkpoint(output_dir: Path) -> tuple[str | None, float | None]:
    """Best-val-CER checkpoint of a run and its val CER, or (None, None).

    ModelCheckpoint (save_top_k=1) keeps the best checkpoint besides
    last.ckpt, and last.ckpt stores the callback state with its file name and
    score. The file name is looked up in this run's checkpoints/ folder (the
    stored absolute path may come from another machine). Fallback: the only
    checkpoint that is not last.ckpt. last.ckpt itself is never returned: it
    is the final epoch, not the best one."""
    ckpt_dir = output_dir / "checkpoints"
    last = ckpt_dir / "last.ckpt"
    if last.exists():
        try:
            state = torch.load(last, map_location="cpu")
            for key, cb in state.get("callbacks", {}).items():
                if "ModelCheckpoint" in str(key) and cb.get("best_model_path"):
                    path = ckpt_dir / Path(cb["best_model_path"]).name
                    if path.exists() and path.name != "last.ckpt":
                        score = cb.get("best_model_score")
                        return str(path), (float(score) if score is not None else None)
        except Exception as e:  # unreadable last.ckpt: fall back to the folder
            print(f"could not read the callback state of {last}: {e}")
    cands = [p for p in ckpt_dir.glob("*.ckpt") if p.name != "last.ckpt"] if ckpt_dir.exists() else []
    if len(cands) == 1:
        return str(cands[0]), None
    if len(cands) > 1:
        raise SystemExit(f"cannot identify the best checkpoint among {cands}")
    return None, None


def make_loaders(args, train_ds, val_ds, test_ds):
    common = dict(num_workers=args.num_workers, collate_fn=WindowedEMGDataset.collate,
                  pin_memory=(args.accelerator != "cpu"),
                  persistent_workers=(args.num_workers > 0))
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, **common)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, **common)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, **common)
    return train_loader, val_loader, test_loader


@torch.no_grad()
def val_session_cers(module, args) -> dict:
    """The validation session decoded the way the test session is: as one
    sequence through forward_windowed, without (val_win) and with (val_sym)
    --test_future_frames of extra right context. val/CER itself comes from the
    training-style windows of the val dataset and is not the same decoding, so
    the symmetric-context effect on val is val_sym - val_win (same checkpoint,
    only the right context differs). Runs outside Lightning: the module is
    in eval mode and nothing is logged or trained.

    Returns (cers, predictions): cers has val_win/CER, val_sym/CER and
    val_session_time_s; predictions has, per mode, the target text, the
    predicted text and the per-frame argmax, the same keys as
    test_predictions.npz (written to val_predictions.npz)."""
    from emg2qwerty.data import LabelData
    from emg2qwerty.metrics import CharacterErrorRates

    session_splits = load_session_list(Path(args.config_path))
    fe = front_end(args.sample_rate_hz)
    ds = ConcatDataset([
        WindowedEMGDataset(Path(args.data_root) / f"{s}.hdf5", transform=build_transforms(fe, train=False),
                           window_length=None, padding=(0, 0), jitter=False)
        for s in session_splits["val"]
    ])
    loader = DataLoader(ds, batch_size=1, shuffle=False, collate_fn=WindowedEMGDataset.collate)
    device = torch.device("cuda" if args.accelerator != "cpu" and torch.cuda.is_available() else "cpu")
    module = module.to(device).eval()
    out, preds_out, t0 = {}, {}, time.time()
    modes = [("val_win", 0)] + ([("val_sym", args.test_future_frames)] if args.test_future_frames > 0 else [])
    for name, future in modes:
        metric = CharacterErrorRates()
        for batch in loader:
            inputs = batch["inputs"].to(device)
            emissions = module.forward_windowed(inputs, future=future)
            lengths = batch["input_lengths"] - (inputs.shape[0] - emissions.shape[0])
            preds = module.decoder.decode_batch(emissions=emissions.cpu().numpy(),
                                                emission_lengths=lengths.numpy())
            targets, tlens = batch["targets"].numpy(), batch["target_lengths"].numpy()
            assert len(preds) == 1 and len(loader) == 1, "expected one val session"
            target = LabelData.from_labels(targets[: tlens[0], 0])
            metric.update(prediction=preds[0], target=target)
            preds_out[name] = {
                "target_text": target.text, "pred_text": preds[0].text,
                "frame_argmax": emissions[: lengths[0], 0].argmax(-1).to(torch.uint8).cpu().numpy(),
            }
        out[f"{name}/CER"] = metric.compute()["CER"]
    out["val_session_time_s"] = round(time.time() - t0, 1)
    return out, preds_out


def save_predictions(path: Path, outputs: dict) -> None:
    """{phase: {key: value}} -> npz with keys '<phase>__<key>'."""
    np.savez_compressed(path, **{f"{phase}__{key}": np.asarray(val)
                                 for phase, out in outputs.items() for key, val in out.items()})


def evaluate_and_save(trainer, best_path, args, output_dir, val_loader, test_loader, results):
    """Validate + test the best checkpoint, write results.json and
    test_predictions.npz. `results` holds the run-level fields to save."""
    print(f"Best checkpoint: {best_path}")
    module = EMGModule.load_from_checkpoint(best_path)
    module.test_full_budget_s = args.test_full_budget_s
    module.test_future_frames = args.test_future_frames

    log("validate best checkpoint")
    val_results = trainer.validate(module, val_loader)
    log("test: windowed, then full session if feasible")
    t0 = time.time()
    test_results = trainer.test(module, test_loader)
    test_time = time.time() - t0
    log(f"test done in {test_time:.0f} s (windowed pass {module.test_windowed_time_s} s); "
        f"full session: {module.test_full_info}")
    log("val session decoded like the test session: windowed and symmetric context")
    val_session, val_preds = val_session_cers(module, args)
    log(f"val session: {val_session}")

    results.update({
        "test_decode_time_s": test_time,
        "test_windowed_time_s": module.test_windowed_time_s,
        "test_full": module.test_full_info,
        "test_sym": ({"future_frames": args.test_future_frames, "time_s": module.test_sym_time_s}
                     if args.test_future_frames > 0 else {"status": "off"}),
        "best_checkpoint": best_path,
        "val_metrics": {**(val_results[0] if val_results else {}),
                        **{k: v for k, v in val_session.items() if k.endswith("/CER")}},
        "val_session_time_s": val_session["val_session_time_s"],
        "test_metrics": test_results[0] if test_results else {},
    })
    save_predictions(output_dir / "test_predictions.npz", module.test_outputs)
    save_predictions(output_dir / "val_predictions.npz", val_preds)
    with open(output_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_dir / 'results.json'}")
    print(f"Val CER: {results['val_metrics'].get('val/CER', 'N/A')}  (val session decoded like test: "
          f"windowed {results['val_metrics'].get('val_win/CER', 'N/A')}, "
          f"symmetric {results['val_metrics'].get('val_sym/CER', 'N/A')})")
    print(f"Test CER (windowed, headline): {results['test_metrics'].get('test/CER', 'N/A')}")
    print(f"Test CER (windowed, symmetric context +{args.test_future_frames} future frames): "
          f"{results['test_metrics'].get('test_sym/CER', 'N/A')}")
    print(f"Test CER (full session): {results['test_metrics'].get('test_full/CER', 'N/A')} "
          f"[{module.test_full_info.get('status')}]")


def val_predictions_only(args, output_dir: Path, best_path: str) -> None:
    """--retest --val_predictions_only: decode the val session (windowed and
    symmetric) with the best checkpoint and write val_predictions.npz.
    results.json and test_predictions.npz are not touched, so the test
    numbers of a finished run stay as they are (a full retest re-decodes the
    test session, and GPU nondeterminism can move CERs by a few hundredths).
    The CERs are printed next to the ones in results.json as a check."""
    print(f"--retest --val_predictions_only: {output_dir}: loading {Path(best_path).name}; "
          f"val session only, results.json unchanged.")
    pl.seed_everything(0, workers=True)
    module = EMGModule.load_from_checkpoint(best_path)
    cers, preds = val_session_cers(module, args)
    save_predictions(output_dir / "val_predictions.npz", preds)
    old = (json.load(open(output_dir / "results.json")).get("val_metrics", {})
           if (output_dir / "results.json").exists() else {})
    for k in ("val_win/CER", "val_sym/CER"):
        print(f"{k}: {cers.get(k)} now, {old.get(k)} in results.json")
    print(f"Saved {output_dir / 'val_predictions.npz'} ({cers['val_session_time_s']} s)")


def retest(args, output_dir: Path) -> None:
    """--retest: validation + test of the best checkpoint of an existing run.
    Never builds an optimizer or calls trainer.fit, so it cannot train."""
    marker = output_dir / NO_PREDICTIONS_MARKER
    if marker.exists():
        print(f"--retest: {output_dir} is marked as having no predictions "
              f"({marker.read_text().strip()}); nothing to do (skipped).")
        return
    if args.ckpt:   # explicit choice: no lookup, no ambiguity check
        best_path = Path(args.ckpt)
        if not best_path.is_absolute():
            best_path = output_dir / "checkpoints" / best_path.name
        if not best_path.exists() or best_path.name == "last.ckpt":
            raise SystemExit(f"--retest --ckpt: {best_path} does not exist or is last.ckpt")
        best_path, best_score = str(best_path), checkpoint_best_score(best_path)
        others = []
    else:
        best_path, best_score = find_best_checkpoint(output_dir)
        if best_path is None:
            print(f"--retest: {output_dir} has no best checkpoint; nothing to do (skipped).")
            return
        others = sorted(p.name for p in (output_dir / "checkpoints").glob("*.ckpt")
                        if p.name not in ("last.ckpt", Path(best_path).name))
    if others:
        raise SystemExit(
            f"--retest: {output_dir}: last.ckpt names {Path(best_path).name} as the best checkpoint, "
            f"but the folder also holds {others}. With save_top_k=1 a single run leaves one; "
            f"this folder probably holds a restarted run, and last.ckpt may belong to the restart. "
            f"Remove the wrong checkpoints (and last.ckpt if it is the restart's) first.")
    config_file = output_dir / "config.json"
    saved = json.load(open(config_file)) if config_file.exists() else {}
    if saved.get("encoder", args.encoder) != args.encoder:
        raise SystemExit(f"--retest: {output_dir} holds a {saved['encoder']} run, not {args.encoder}")
    # The data front end must match what the checkpoint was trained on, so it
    # comes from the run's own config, not from the command line.
    args.sample_rate_hz = saved.get("sample_rate_hz", 2000)
    if args.val_predictions_only:
        val_predictions_only(args, output_dir, best_path)
        return
    old_file = output_dir / "results.json"
    old = json.load(open(old_file)) if old_file.exists() else {}
    prev_file, i = output_dir / "results.prev.json", 1
    while prev_file.exists():   # never overwrite an earlier backup
        prev_file, i = output_dir / f"results.prev{i}.json", i + 1
    print(f"--retest: {output_dir}: loading {Path(best_path).name} "
          f"(val CER at save time: {best_score if best_score is None else round(best_score, 2)}); "
          f"no training. {f'Old results.json kept as {prev_file.name}.' if old else 'No results.json yet.'}")

    pl.seed_everything(saved.get("seed", args.seed), workers=True)
    session_splits = load_session_list(Path(args.config_path))
    if saved.get("smoke", args.smoke):
        session_splits["train"] = session_splits["train"][:2]
    _, val_ds, test_ds = build_datasets(Path(args.data_root), session_splits,
                                        sample_rate_hz=args.sample_rate_hz)
    args.batch_size = saved.get("batch_size", args.batch_size)
    _, val_loader, test_loader = make_loaders(args, val_ds, val_ds, test_ds)

    trainer = pl.Trainer(
        accelerator=args.accelerator, devices=1,
        logger=False, enable_checkpointing=False,
        enable_progress_bar=sys.stdout.isatty(),
    )
    # Keep the run-level fields of the original results (training time etc.).
    results = {k: v for k, v in old.items()
               if k not in ("val_metrics", "test_metrics", "test_full", "test_sym", "best_checkpoint")}
    results.setdefault("encoder", saved.get("encoder", args.encoder))
    results.setdefault("seed", saved.get("seed", args.seed))
    results.setdefault("max_epochs", saved.get("max_epochs"))
    results.setdefault("total_params", saved.get("total_params"))
    results["front_end"] = front_end(args.sample_rate_hz)
    results["retest"] = {"time": time.strftime("%Y-%m-%d %H:%M:%S"),
                         "git_commit": git_commit_hash(),
                         "best_val_CER_at_save": best_score,
                         "checkpoint_from": "--ckpt" if args.ckpt else "last.ckpt callback state"}
    if old:
        old_file.replace(prev_file)
    evaluate_and_save(trainer, best_path, args, output_dir, val_loader, test_loader, results)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", type=str, default="tds",
                        choices=list(ENCODER_CONFIGS.keys()))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_epochs", type=int, default=40)
    parser.add_argument("--warmup_epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="peak learning rate of the warmup + cosine schedule")
    parser.add_argument("--sample_rate_hz", type=int, default=2000, choices=SAMPLE_RATES_HZ,
                        help="downsample the 2 kHz EMG to this rate (anti-aliased); "
                             "the STFT is scaled to keep 125 frames/s")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_workers", type=int, default=None,
                        help="DataLoader workers (default: one per CPU, max 8)")
    parser.add_argument("--data_root", type=str, default="data/89335547")
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--config_path", type=str,
                        default="third_party/emg2qwerty/config/user/single_user.yaml")
    parser.add_argument("--accelerator", type=str, default="auto")
    parser.add_argument("--test_full_budget_s", type=float, default=300.0,
                        help="skip the full-session test pass of an RNN if its "
                             "estimated time exceeds this (windowed test always runs)")
    parser.add_argument("--retest", action="store_true",
                        help="no training: load the best checkpoint of an existing run, "
                             "rerun validation + test, write results.json and "
                             "test_predictions.npz (old results.json -> results.prev.json)")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="--retest only: evaluate this checkpoint (file name in the run's "
                             "checkpoints/ folder) instead of the one last.ckpt names as best")
    parser.add_argument("--test_future_frames", type=int, default=124,
                        help="symmetric-context test pass (test_sym/CER): windowed decoding with "
                             "this many extra future frames per window; 0 turns it off")
    parser.add_argument("--val_predictions_only", action="store_true",
                        help="--retest only: decode just the val session (windowed and symmetric) "
                             "and write val_predictions.npz; results.json is left as it is")
    parser.add_argument("--smoke", action="store_true",
                        help="CPU smoke test: 2 train sessions, 2 epochs "
                             "(1 warmup), batch_size=4")
    args = parser.parse_args()
    if args.num_workers is None:
        args.num_workers = default_num_workers()

    # Smoke test overrides. Epoch 0 is warmup (lr starts at 1e-8, so nothing
    # is learned); epoch 1 runs at a real lr so the loss should visibly drop.
    if args.smoke:
        args.max_epochs = 2
        args.warmup_epochs = 1
        args.batch_size = 4
        args.num_workers = 0
        args.accelerator = "cpu"

    # Output directory
    if args.output_dir is None:
        args.output_dir = f"logs/{args.encoder}-s{args.seed}"
    output_dir = Path(args.output_dir)

    if args.val_predictions_only and not args.retest:
        parser.error("--val_predictions_only needs --retest")
    if args.retest:
        if not output_dir.exists():
            print(f"--retest: {output_dir} does not exist; nothing to do (skipped).")
            return
        retest(args, output_dir)
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "results.json").exists():
        print(f"{output_dir} already has results.json: run is finished, nothing to do.")
        return

    # Seed
    pl.seed_everything(args.seed, workers=True)

    # Load session lists
    session_splits = load_session_list(Path(args.config_path))
    if args.smoke:
        session_splits["train"] = session_splits["train"][:2]

    print(f"Train sessions: {len(session_splits['train'])}")
    print(f"Val sessions: {len(session_splits['val'])}")
    print(f"Test sessions: {len(session_splits['test'])}")

    # Build datasets
    fe = front_end(args.sample_rate_hz)
    data_root = Path(args.data_root)
    train_ds, val_ds, test_ds = build_datasets(data_root, session_splits,
                                               sample_rate_hz=args.sample_rate_hz)
    print(f"Train windows: {len(train_ds)}, Val windows: {len(val_ds)}, Test sessions: {len(test_ds)}")
    if args.sample_rate_hz != 2000:
        print(f"Front end: {fe}")
    train_loader, val_loader, test_loader = make_loaders(args, train_ds, val_ds, test_ds)

    # Build model
    enc_cfg = ENCODER_CONFIGS[args.encoder]
    # Optimizer/scheduler/decoder configs, instantiated by Hydra in the module
    optimizer_cfg = OmegaConf.create({
        "_target_": "torch.optim.Adam",
        "lr": args.lr,
    })
    lr_scheduler_cfg = OmegaConf.create({
        "scheduler": {
            "_target_": "pl_bolts.optimizers.lr_scheduler.LinearWarmupCosineAnnealingLR",
            "warmup_epochs": args.warmup_epochs,
            "max_epochs": args.max_epochs,
            "warmup_start_lr": 1e-8,
            "eta_min": 1e-6,
        },
        "interval": "epoch",
    })
    decoder_cfg = OmegaConf.create({
        "_target_": "emg2qwerty.decoder.CTCGreedyDecoder",
    })

    module = EMGModule(
        in_features=fe["in_features"],  # freq bins * 16 channels (528 at 2 kHz)
        mlp_features=[384],
        encoder_type=enc_cfg["encoder_type"],
        encoder_kwargs=enc_cfg["encoder_kwargs"],
        optimizer=optimizer_cfg,
        lr_scheduler=lr_scheduler_cfg,
        decoder=decoder_cfg,
    )

    n_params = sum(p.numel() for p in module.parameters())
    print(f"\nEncoder: {args.encoder}")
    print(f"Total parameters: {n_params:,}")

    # Run config. Everything that defines the experiment goes in here; a run
    # may only be resumed if this matches what is already in its directory.
    run_config = {
        "encoder": args.encoder,
        "encoder_config": enc_cfg,
        "seed": args.seed,
        "max_epochs": args.max_epochs,
        "warmup_epochs": args.warmup_epochs,
        "batch_size": args.batch_size,
        "total_params": n_params,
        "train_sessions": len(session_splits["train"]),
        "smoke": args.smoke,
    }
    # Settings added after the first runs are only recorded when they differ
    # from their default, so configs of older runs still match and can resume.
    if args.lr != 1e-3:
        run_config["lr"] = args.lr
    if args.sample_rate_hz != 2000:
        run_config["sample_rate_hz"] = args.sample_rate_hz
        run_config["front_end"] = fe
    config_file = output_dir / "config.json"
    last_ckpt = output_dir / "checkpoints" / "last.ckpt"
    resume_from = None
    if last_ckpt.exists():
        with open(config_file) as f:
            saved = json.load(f)
        saved_cfg = {k: v for k, v in saved.items() if k != "git_commits"}
        if saved_cfg != run_config:
            raise SystemExit(
                f"{output_dir} holds a run with a different config. "
                "Use a new run name instead of resuming.\n"
                f"saved:   {saved_cfg}\ncurrent: {run_config}"
            )
        resume_from = str(last_ckpt)
        commits = saved.get("git_commits", [])
        print(f"Resuming from {resume_from}")
    else:
        commits = []
    # One entry per (re)start, so a run resumed under different code is visible.
    commits.append(git_commit_hash())
    with open(config_file, "w") as f:
        json.dump({**run_config, "git_commits": commits}, f, indent=2)

    # Callbacks
    checkpoint_cb = pl.callbacks.ModelCheckpoint(
        dirpath=str(output_dir / "checkpoints"),
        monitor="val/CER",
        mode="min",
        save_last=True,
        verbose=True,
    )
    lr_monitor = pl.callbacks.LearningRateMonitor()

    # Trainer
    interactive = sys.stdout.isatty()
    trainer = pl.Trainer(
        accelerator=args.accelerator,
        devices=1,
        max_epochs=args.max_epochs,
        default_root_dir=str(output_dir),
        callbacks=[checkpoint_cb, lr_monitor, EpochTimer()]
        + ([] if interactive else [EpochSummary()]),
        enable_progress_bar=interactive,
        # One csv/version_N per (re)start: CSVLogger would otherwise overwrite
        # the metrics of the earlier part of a resumed run.
        logger=CSVLogger(save_dir=str(output_dir), name="csv", version=len(commits) - 1),
        log_every_n_steps=10,
    )

    # Train
    log(f"fit start: {args.encoder}, {args.max_epochs} epochs, output {output_dir}")
    t0 = time.time()
    trainer.fit(
        module, train_loader, val_loader,
        ckpt_path=resume_from,
    )
    # Wall time of this process only (a resumed run does not include the
    # earlier part). Use epoch_time_s in csv/version_*/metrics.csv for speed.
    train_time = time.time() - t0
    print(f"\nTraining time: {train_time:.1f}s ({train_time/60:.1f}min)")

    best_path = checkpoint_cb.best_model_path
    if not best_path or not Path(best_path).exists():
        best_path, _ = find_best_checkpoint(output_dir)
    assert best_path, f"no best checkpoint in {output_dir / 'checkpoints'}"

    results = {
        "encoder": args.encoder,
        "seed": args.seed,
        "max_epochs": args.max_epochs,
        "total_params": n_params,
        "front_end": fe,
        "git_commits": commits,
        "train_time_s_this_process": train_time,
        "resumed": resume_from is not None,
    }
    evaluate_and_save(trainer, best_path, args, output_dir, val_loader, test_loader, results)


if __name__ == "__main__":
    main()
