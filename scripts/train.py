"""Training script for emg2qwerty experiments.

Run from the repo root.

Usage (CPU smoke test: 2 train sessions, 2 epochs, 1 warmup epoch):
    python scripts/train.py --smoke --encoder bilstm

Usage (full run, meant for Colab):
    python scripts/train.py --encoder tds --seed 0 --max_epochs 40 \
        --data_root /content/data/89335547 --output_dir <drive>/tds-s0

Encoder types: tds, bilstm, bigru, unilstm, cnn_rnn, transformer

Resuming: if <output_dir>/checkpoints/last.ckpt exists, training resumes from
it, but only if the saved config.json matches the current config exactly.
A changed config needs a new run name (new output_dir). If results.json
already exists the run is finished and the script exits without doing anything.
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


def build_transforms(n_fft: int = 64, hop_length: int = 16, train: bool = True):
    """Build the transform pipeline matching the baseline config."""
    if train:
        return Compose([
            ToTensor(fields=["emg_left", "emg_right"]),
            ForEach(transform=RandomBandRotation(offsets=[-1, 0, 1])),
            TemporalAlignmentJitter(max_offset=120),
            LogSpectrogram(n_fft=n_fft, hop_length=hop_length),
            SpecAugment(
                n_time_masks=3,
                time_mask_param=25,
                n_freq_masks=2,
                freq_mask_param=4,
            ),
        ])
    else:
        return Compose([
            ToTensor(fields=["emg_left", "emg_right"]),
            LogSpectrogram(n_fft=n_fft, hop_length=hop_length),
        ])


def build_datasets(
    data_root: Path,
    session_splits: dict,
    n_fft: int = 64,
    hop_length: int = 16,
    window_length: int = 8000,
    padding: tuple = (1800, 200),
    max_train_sessions: int = -1,
):
    """Build train/val/test datasets."""
    train_transform = build_transforms(n_fft, hop_length, train=True)
    eval_transform = build_transforms(n_fft, hop_length, train=False)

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", type=str, default="tds",
                        choices=list(ENCODER_CONFIGS.keys()))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max_epochs", type=int, default=40)
    parser.add_argument("--warmup_epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3,
                        help="peak learning rate of the warmup + cosine schedule")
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
                        help="rerun validation and test of a finished run (e.g. to "
                             "write test_predictions.npz); no training. The old "
                             "results.json is kept as results.prev.json")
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
    output_dir.mkdir(parents=True, exist_ok=True)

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
    data_root = Path(args.data_root)
    train_ds, val_ds, test_ds = build_datasets(data_root, session_splits)
    print(f"Train windows: {len(train_ds)}, Val windows: {len(val_ds)}, Test sessions: {len(test_ds)}")

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, collate_fn=WindowedEMGDataset.collate,
        pin_memory=(args.accelerator != "cpu"),
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, collate_fn=WindowedEMGDataset.collate,
        pin_memory=(args.accelerator != "cpu"),
        persistent_workers=(args.num_workers > 0),
    )
    test_loader = DataLoader(
        test_ds, batch_size=1, shuffle=False,
        num_workers=args.num_workers, collate_fn=WindowedEMGDataset.collate,
        pin_memory=(args.accelerator != "cpu"),
        persistent_workers=(args.num_workers > 0),
    )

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
        in_features=528,  # 33 freq bins * 16 channels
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
    # The peak lr is only recorded when it differs from the default 1e-3, so
    # configs of runs made before --lr existed still match and can resume.
    if args.lr != 1e-3:
        run_config["lr"] = args.lr
    config_file = output_dir / "config.json"
    last_ckpt = output_dir / "checkpoints" / "last.ckpt"
    resume_from = None
    if (output_dir / "results.json").exists():
        if not args.retest:
            print(f"{output_dir} already has results.json: run is finished, nothing to do.")
            return
        print(f"--retest: {output_dir} is finished; validation and test only.")
    elif args.retest:
        raise SystemExit(f"--retest needs a finished run, but {output_dir} has no results.json")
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

    # Load best checkpoint. ModelCheckpoint keeps only the best one besides
    # last.ckpt (save_top_k=1); fall back to finding it on disk if the
    # callback state did not carry the path (e.g. the run folder moved).
    best_path = checkpoint_cb.best_model_path
    if not best_path or not Path(best_path).exists():
        cands = [p for p in (output_dir / "checkpoints").glob("*.ckpt") if p.name != "last.ckpt"]
        assert len(cands) == 1, f"cannot identify the best checkpoint among {cands}"
        best_path = str(cands[0])
    print(f"Best checkpoint: {best_path}")
    module = EMGModule.load_from_checkpoint(best_path)
    module.test_full_budget_s = args.test_full_budget_s

    # Validate and test with the best-val-CER checkpoint
    log("validate best checkpoint")
    val_results = trainer.validate(module, val_loader)
    log("test: windowed, then full session if feasible")
    t0 = time.time()
    test_results = trainer.test(module, test_loader)
    test_time = time.time() - t0
    log(f"test done in {test_time:.0f} s (windowed pass {module.test_windowed_time_s} s); "
        f"full session: {module.test_full_info}")

    # Save results
    results = {
        "encoder": args.encoder,
        "seed": args.seed,
        "max_epochs": args.max_epochs,
        "total_params": n_params,
        "git_commits": commits,
        "train_time_s_this_process": train_time,
        "resumed": resume_from is not None,
        "test_decode_time_s": test_time,
        "test_windowed_time_s": module.test_windowed_time_s,
        "test_full": module.test_full_info,
        "best_checkpoint": best_path,
        "val_metrics": val_results[0] if val_results else {},
        "test_metrics": test_results[0] if test_results else {},
    }
    if args.retest:
        (output_dir / "results.json").replace(output_dir / "results.prev.json")
    np.savez_compressed(
        output_dir / "test_predictions.npz",
        **{f"{phase}__{key}": np.asarray(val)
           for phase, out in module.test_outputs.items() for key, val in out.items()},
    )
    with open(output_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {output_dir / 'results.json'}")
    print(f"Val CER: {results['val_metrics'].get('val/CER', 'N/A')}")
    print(f"Test CER (windowed, headline): {results['test_metrics'].get('test/CER', 'N/A')}")
    print(f"Test CER (full session): {results['test_metrics'].get('test_full/CER', 'N/A')} "
          f"[{module.test_full_info.get('status')}]")


if __name__ == "__main__":
    main()
