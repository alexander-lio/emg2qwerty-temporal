"""Where does a training step spend its time? Run from the repo root.

    python scripts/profile_step.py --encoder tds --data_root /content/data/89335547

Measures, for the real training data and batch size:
  A. data loading alone: seconds per batch from the DataLoader, for several
     num_workers values (HDF5 read + band rotation + jitter + STFT +
     SpecAugment, all on CPU);
  B. GPU compute alone: forward + CTC loss + backward + optimizer step on
     batches already on the device;
  C. CPU decode alone: the greedy CTC decode + Levenshtein CER update that
     EMGModule._step runs on every training batch.

A training step costs roughly max(A, B + C) when loading runs in worker
processes in parallel with the main process, so if A is the largest term,
data loading is the bottleneck. Nothing is trained or saved.
"""

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "emg2qwerty"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

import train  # noqa: E402  (scripts/train.py: configs, datasets, worker default)
from emg2qwerty.data import LabelData, WindowedEMGDataset  # noqa: E402
from src.lightning_module import EMGModule  # noqa: E402


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def time_loader(make_dataset, batch_size, workers, n_batches):
    # A fresh dataset per measurement: once a dataset has opened its HDF5 file
    # in this process it cannot be pickled to spawned workers (macOS).
    dataset = make_dataset()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        num_workers=workers, collate_fn=WindowedEMGDataset.collate,
                        persistent_workers=False)
    it = iter(loader)
    next(it)  # worker start-up and first batch are not counted
    t0 = time.time()
    for _ in range(n_batches):
        next(it)
    return (time.time() - t0) / n_batches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", default="tds", choices=list(train.ENCODER_CONFIGS))
    ap.add_argument("--data_root", default="data/89335547")
    ap.add_argument("--config_path", default="third_party/emg2qwerty/config/user/single_user.yaml")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--n_batches", type=int, default=20)
    ap.add_argument("--workers", type=int, nargs="+", default=None,
                    help="num_workers values to try (default: 0, 1, ..., cpu count)")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cpus = os.cpu_count()
    workers = args.workers if args.workers is not None else sorted({0, 1, 2, cpus})
    print(f"device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}), "
          f"os.cpu_count() = {cpus}, train.py default num_workers = {train.default_num_workers()}")

    splits = train.load_session_list(Path(args.config_path))
    make_train = lambda: train.build_datasets(Path(args.data_root), splits)[0]
    train_ds = make_train()
    steps_per_epoch = int(np.ceil(len(train_ds) / args.batch_size))
    print(f"train windows: {len(train_ds)}, steps per epoch at batch {args.batch_size}: {steps_per_epoch}")

    # A. data loading
    load_s = {}
    for w in workers:
        load_s[w] = time_loader(make_train, args.batch_size, w, args.n_batches)
        print(f"A. loading, num_workers={w}: {load_s[w]:.3f} s/batch")

    # Batches for B and C (loaded once, moved to the device).
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                        num_workers=0, collate_fn=WindowedEMGDataset.collate)
    it = iter(loader)
    batches = [next(it) for _ in range(min(args.n_batches, 10))]

    cfg = train.ENCODER_CONFIGS[args.encoder]
    module = EMGModule(
        528, [384], cfg["encoder_type"], cfg["encoder_kwargs"],
        OmegaConf.create({}), OmegaConf.create({}),
        OmegaConf.create({"_target_": "emg2qwerty.decoder.CTCGreedyDecoder"}),
    ).to(device).train()
    opt = torch.optim.Adam(module.parameters(), lr=1e-4)

    # B. GPU compute: forward + loss + backward + step
    def compute(b):
        inputs = b["inputs"].to(device, non_blocking=True)
        emissions = module(inputs)
        lengths = b["input_lengths"].to(device) - (inputs.shape[0] - emissions.shape[0])
        loss = module.ctc_loss(emissions, b["targets"].to(device).transpose(0, 1),
                               lengths, b["target_lengths"].to(device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        return emissions.detach(), lengths

    gpu_batches = [{k: v.to(device) for k, v in b.items()} for b in batches]
    compute(gpu_batches[0])  # warm-up (cuDNN autotune, allocator)
    sync(device)
    t0 = time.time()
    outs = [compute(b) for b in gpu_batches]
    sync(device)
    compute_s = (time.time() - t0) / len(gpu_batches)
    print(f"B. compute (fwd+loss+bwd+step, {args.encoder}): {compute_s:.3f} s/batch")

    # C. CPU decode + metric update, as in EMGModule._step
    metric = module.metrics["train_metrics"]
    t0 = time.time()
    for (emissions, lengths), b in zip(outs, batches):
        preds = module.decoder.decode_batch(emissions=emissions.cpu().numpy(),
                                            emission_lengths=lengths.cpu().numpy())
        t_np, tl_np = b["targets"].numpy(), b["target_lengths"].numpy()
        for i in range(len(preds)):
            metric.update(prediction=preds[i], target=LabelData.from_labels(t_np[: tl_np[i], i]))
    decode_s = (time.time() - t0) / len(outs)
    print(f"C. greedy decode + CER update: {decode_s:.3f} s/batch")

    print("\nEstimated seconds per epoch (training only, validation excluded):")
    for w in workers:
        step = max(load_s[w], compute_s + decode_s) if w > 0 else load_s[w] + compute_s + decode_s
        print(f"  num_workers={w}: {step * steps_per_epoch:6.1f} s  "
              f"(loading {load_s[w] * steps_per_epoch:.0f}, compute {compute_s * steps_per_epoch:.0f}, "
              f"decode {decode_s * steps_per_epoch:.0f})")
    w = workers[-1]
    bottleneck = "data loading" if load_s[w] > compute_s + decode_s else "the main process (compute + decode)"
    print(f"Bottleneck at num_workers={w}: {bottleneck}.")


if __name__ == "__main__":
    main()
