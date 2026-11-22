"""Generic CTC LightningModule that accepts any temporal encoder.

The architecture is:
  SpectrogramNorm -> MultiBandRotationInvariantMLP -> Flatten
  -> [temporal encoder] -> Linear -> LogSoftmax -> CTC loss

The temporal encoder is swappable: TDS (baseline), RNN, CNN+RNN, Transformer.

Emission timing (same for every encoder)
----------------------------------------
The baseline TDS encoder uses unpadded convolutions: 4 blocks with kernel 32
remove 4 * 31 = 124 frames, so T input frames give T - 124 emissions, and
emission j is computed from input frames j .. j+124 (its residual connection
is right-aligned, i.e. the emission is stamped at the newest frame it sees).
A training window is 900 ms of left context + 4 s labelled core + 100 ms of
right context = 622 frames, which gives 498 emissions that line up with the
labelled core (shifted by the ~100 ms of lookahead).

RNNs and Transformers keep the sequence length, so without care they would
also emit over the 900 ms of left context, where keystrokes are visible in
the EMG but are NOT in the labels. To give every model the same task, we
drop the first CONTEXT_FRAMES = 124 emissions of any encoder that has not
already consumed them. Every model is then "T frames in, T - 124 emissions
out", with emission j stamped at input frame j + 124, exactly like TDS.

Test decoding (same for every encoder)
--------------------------------------
The test set is one whole session (~140k frames). The baseline feeds it to
the model in one piece. A Transformer cannot do that (attention is O(T^2)),
and RNNs would run on sequences ~225x longer than any they were trained on.
So the headline test score of every model, `test/CER`, uses sliding-window
decoding (forward_windowed): the session is cut into the same 622-frame
windows used in training/validation (124 context + 498 emitting frames,
stride 498), each window is decoded on its own, and the emissions are
concatenated before greedy CTC decoding. For TDS this gives exactly the
same emissions as full-session decoding, because each emission only depends
on its own 125 input frames. Full-session decoding is also reported, as
`test_full/CER`, for every encoder that can run it, to show what the
windowing costs or gains.

Symmetric-context decoding (`test_sym/CER`, test only). A window has 124
frames (1 s) of past context before its first emission but no future after
its last, while in training every labelled key had at least the 100 ms of
right padding after it. With `test_future_frames` = F > 0 (train.py
--test_future_frames, default 124), the same windows get F extra frames on
the right; their emissions are dropped. The emitted frames and the stride
are unchanged, so only the right context differs. For TDS and the
unidirectional LSTM this is identical to `test/CER` by construction (no
emission depends on later frames); a difference can only come from encoders
that look ahead (BiLSTM, BiGRU, CNN+BiLSTM, Transformer).

Full-session decoding of RNNs. cuDNN's LSTM/GRU rejects a 140k-step
sequence (CUDNN_STATUS_NOT_SUPPORTED), so the full-session forward of RNN
encoders runs with cuDNN disabled (PyTorch's native GPU kernels accept any
length, but are slower). Before running it, the time is estimated from a
12,500-frame prefix (RNN cost is linear in T); if the estimate exceeds
`test_full_budget_s`, the full-session pass is skipped. Whatever happens
(done / skipped / failed, with times) is recorded in `self.test_full_info`,
which train.py writes to results.json. The windowed pass always runs first
and its result never depends on the full-session pass.
"""

import time
from collections.abc import Sequence
from typing import Any, ClassVar

import numpy as np
import pytorch_lightning as pl
import torch
from hydra.utils import instantiate
from omegaconf import DictConfig
from torch import nn
from torchmetrics import MetricCollection

from emg2qwerty import utils
from emg2qwerty.charset import charset
from emg2qwerty.data import LabelData
from emg2qwerty.metrics import CharacterErrorRates
from emg2qwerty.modules import (
    MultiBandRotationInvariantMLP,
    SpectrogramNorm,
    TDSConvEncoder,
)

from src.temporal_encoders import RNNEncoder, CNNRNNEncoder, TransformerEncoder


class EMGModule(pl.LightningModule):
    """Generic CTC module for sEMG keystroke decoding."""

    NUM_BANDS: ClassVar[int] = 2
    ELECTRODE_CHANNELS: ClassVar[int] = 16
    # Frames consumed by the baseline TDS encoder: 4 blocks * (kernel 32 - 1).
    CONTEXT_FRAMES: ClassVar[int] = 124
    # Emitting frames per window = frames of a training window (622) - 124.
    WINDOW_EMIT_FRAMES: ClassVar[int] = 498

    def __init__(
        self,
        in_features: int,
        mlp_features: Sequence[int],
        encoder_type: str,
        encoder_kwargs: dict,
        optimizer: DictConfig,
        lr_scheduler: DictConfig,
        decoder: DictConfig,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        num_features = self.NUM_BANDS * mlp_features[-1]

        # Shared front end
        self.spec_norm = SpectrogramNorm(
            channels=self.NUM_BANDS * self.ELECTRODE_CHANNELS
        )
        self.mlp = MultiBandRotationInvariantMLP(
            in_features=in_features,
            mlp_features=list(mlp_features),
            num_bands=self.NUM_BANDS,
        )
        self.flatten = nn.Flatten(start_dim=2)

        # Temporal encoder
        if encoder_type == "tds":
            self.encoder = TDSConvEncoder(
                num_features=num_features, **encoder_kwargs
            )
            encoder_out = num_features
        elif encoder_type == "rnn":
            self.encoder = RNNEncoder(
                num_features=num_features, **encoder_kwargs
            )
            encoder_out = self.encoder.output_size
        elif encoder_type == "cnn_rnn":
            self.encoder = CNNRNNEncoder(
                num_features=num_features, **encoder_kwargs
            )
            encoder_out = self.encoder.output_size
        elif encoder_type == "transformer":
            self.encoder = TransformerEncoder(
                num_features=num_features, **encoder_kwargs
            )
            encoder_out = self.encoder.output_size
        else:
            raise ValueError(f"Unknown encoder_type: {encoder_type}")

        # CTC head
        self.head = nn.Sequential(
            nn.Linear(encoder_out, charset().num_classes),
            nn.LogSoftmax(dim=-1),
        )

        # Loss
        self.ctc_loss = nn.CTCLoss(blank=charset().null_class)

        # Decoder
        self.decoder = instantiate(decoder)

        # Full-session test pass (see module docstring). Set by train.py; not
        # a hyperparameter, so not saved in checkpoints.
        self.test_full_budget_s: float | None = 300.0
        self.test_full_info: dict[str, Any] = {}
        # Symmetric-context test pass ("test_sym"): windowed decoding with
        # this many extra future frames per window (0 = off). Set by train.py.
        self.test_future_frames: int = 0
        self.test_sym_time_s: float | None = None
        # Test predictions for offline error analysis, per phase ("test" =
        # windowed, "test_full"): target text, predicted text, and the
        # per-frame argmax class (uint8; 99 classes), which gives the time of
        # every emitted character. Written by train.py to test_predictions.npz.
        self.test_outputs: dict[str, dict[str, Any]] = {}

        # Metrics
        metrics = MetricCollection([CharacterErrorRates()])
        self.metrics = nn.ModuleDict(
            {
                f"{phase}_metrics": metrics.clone(prefix=f"{phase}/")
                for phase in ["train", "val", "test", "test_sym", "test_full"]
            }
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.spec_norm(inputs)
        x = self.mlp(x)
        x = self.flatten(x)
        T_in = x.shape[0]
        x = self.encoder(x)
        # Drop leading emissions so every encoder returns T_in - CONTEXT_FRAMES
        # frames (see module docstring). TDS and the Transformer already do.
        trim = self.CONTEXT_FRAMES - (T_in - x.shape[0])
        assert trim >= 0, "encoder consumed more frames than CONTEXT_FRAMES"
        if trim > 0:
            x = x[trim:]
        x = self.head(x)
        return x

    def forward_windowed(self, inputs: torch.Tensor, batch_size: int = 64,
                         future: int = 0) -> torch.Tensor:
        """Sliding-window decoding of one long sequence, inputs (T, 1, ...).

        Window k covers input frames [k*498, k*498 + 622 + future) and keeps
        the 498 emissions stamped at frames [k*498 + 124, k*498 + 622); the
        emissions of the extra `future` frames are computed and dropped, so
        they only serve as right context. future=0 is the headline decoding
        (the training window layout); future=124 is the symmetric-context
        mode (1 s of past and 1 s of future around every emitting block).
        Windows near the end of the session get whatever future is left.
        Returns T - 124 emissions, the same as forward(). Windows are stacked
        along the batch dimension only for speed; they do not interact
        (BatchNorm is in eval mode, everything else is per-sequence).
        """
        assert inputs.shape[1] == 1, "windowed decoding expects batch size 1"
        assert future >= 0
        ctx, emit = self.CONTEXT_FRAMES, self.WINDOW_EMIT_FRAMES
        T = inputs.shape[0]
        starts = list(range(0, T - ctx, emit))
        full = [s for s in starts if s + ctx + emit + future <= T]
        outputs = []
        for i in range(0, len(full), batch_size):
            group = full[i : i + batch_size]
            x = torch.cat([inputs[s : s + ctx + emit + future] for s in group], dim=1)
            y = self.forward(x)[:emit]  # (498, len(group), classes)
            outputs.append(y.transpose(0, 1).reshape(-1, 1, y.shape[-1]))
        for s in starts[len(full):]:  # last windows: less (or no) future left
            outputs.append(self.forward(inputs[s : s + ctx + emit + future])[:emit])
        return torch.cat(outputs, dim=0)

    def _is_rnn(self) -> bool:
        return isinstance(self.encoder, (RNNEncoder, CNNRNNEncoder))

    def _forward_full_session(self, inputs: torch.Tensor) -> torch.Tensor:
        """forward() on a whole session; cuDNN off for RNN encoders, because
        cuDNN's RNN kernels reject sequences this long."""
        with torch.backends.cudnn.flags(enabled=not self._is_rnn()):
            return self.forward(inputs)

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _estimate_full_session_s(self, inputs: torch.Tensor, n: int = 12500) -> float:
        """Seconds a full-session forward would take, extrapolated linearly
        from an n-frame prefix (second of two timed runs, after warm-up)."""
        T = inputs.shape[0]
        n = min(n, T)
        for _ in range(2):
            self._sync()
            t0 = time.time()
            self._forward_full_session(inputs[:n])
            self._sync()
            dt = time.time() - t0
        return dt * T / n

    def _test_full_step(self, batch: dict[str, torch.Tensor]) -> None:
        info = self.test_full_info
        T = int(batch["inputs"].shape[0])
        info["frames"] = T
        if not getattr(self.encoder, "full_session", True):
            info.update(status="skipped", reason="encoder cannot take a whole session (attention is O(T^2))")
            return
        if self._is_rnn():
            info["cudnn"] = False
            est = self._estimate_full_session_s(batch["inputs"])
            info["estimated_forward_s"] = round(est, 1)
            budget = self.test_full_budget_s
            if budget is not None and est > budget:
                info.update(status="skipped",
                            reason=f"estimated {est:.0f} s for the full-session forward > budget {budget:.0f} s")
                return
        self._sync()
        t0 = time.time()
        try:
            self._step("test_full", batch)
        except RuntimeError as e:  # recorded, not hidden: see results.json
            info.update(status="failed", error=str(e)[:1000])
            print(f"test_full failed (windowed result unaffected): {e}", flush=True)
            return
        self._sync()
        info.update(status="done", time_s=round(time.time() - t0, 1))

    def _step(
        self, phase: str, batch: dict[str, torch.Tensor], *args, **kwargs
    ) -> torch.Tensor:
        inputs = batch["inputs"]
        targets = batch["targets"]
        input_lengths = batch["input_lengths"]
        target_lengths = batch["target_lengths"]
        N = len(input_lengths)

        if phase == "test":
            emissions = self.forward_windowed(inputs)
        elif phase == "test_sym":
            emissions = self.forward_windowed(inputs, future=self.test_future_frames)
        elif phase == "test_full":
            emissions = self._forward_full_session(inputs)
        else:  # train, val
            emissions = self.forward(inputs)

        T_diff = inputs.shape[0] - emissions.shape[0]
        emission_lengths = input_lengths - T_diff

        loss = self.ctc_loss(
            log_probs=emissions,
            targets=targets.transpose(0, 1),
            input_lengths=emission_lengths,
            target_lengths=target_lengths,
        )

        predictions = self.decoder.decode_batch(
            emissions=emissions.detach().cpu().numpy(),
            emission_lengths=emission_lengths.detach().cpu().numpy(),
        )

        metrics = self.metrics[f"{phase}_metrics"]
        targets_np = targets.detach().cpu().numpy()
        target_lengths_np = target_lengths.detach().cpu().numpy()
        for i in range(N):
            target = LabelData.from_labels(targets_np[: target_lengths_np[i], i])
            metrics.update(prediction=predictions[i], target=target)
            if phase in ("test", "test_sym", "test_full"):  # batch size 1: one session
                self.test_outputs[phase] = {
                    "target_text": target.text,
                    "pred_text": predictions[i].text,
                    "frame_argmax": emissions[: emission_lengths[i], i]
                    .argmax(-1).to(torch.uint8).cpu().numpy(),
                }

        self.log(f"{phase}/loss", loss, batch_size=N, sync_dist=True)
        return loss

    def _epoch_end(self, phase: str) -> None:
        metrics = self.metrics[f"{phase}_metrics"]
        self.log_dict(metrics.compute(), sync_dist=True)
        metrics.reset()

    def training_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("train", *args, **kwargs)

    def validation_step(self, *args, **kwargs) -> torch.Tensor:
        return self._step("val", *args, **kwargs)

    def test_step(self, batch, *args, **kwargs) -> torch.Tensor:
        # Windowed pass first: it is the headline number for every model.
        self._sync()
        t0 = time.time()
        loss = self._step("test", batch)
        self._sync()
        self.test_windowed_time_s = round(time.time() - t0, 1)
        if self.test_future_frames > 0:
            t0 = time.time()
            self._step("test_sym", batch)
            self._sync()
            self.test_sym_time_s = round(time.time() - t0, 1)
        self._test_full_step(batch)
        return loss

    def on_train_epoch_end(self) -> None:
        self._epoch_end("train")

    def on_validation_epoch_end(self) -> None:
        self._epoch_end("val")

    def on_test_epoch_end(self) -> None:
        self._epoch_end("test")
        if self.test_future_frames > 0:
            self._epoch_end("test_sym")
        else:
            self.metrics["test_sym_metrics"].reset()
        if self.test_full_info.get("status") == "done":
            self._epoch_end("test_full")
        else:
            self.metrics["test_full_metrics"].reset()

    def configure_optimizers(self) -> dict[str, Any]:
        return utils.instantiate_optimizer_and_scheduler(
            self.parameters(),
            optimizer_config=self.hparams.optimizer,
            lr_scheduler_config=self.hparams.lr_scheduler,
        )
