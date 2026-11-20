"""Transforms added on top of the course pipeline (emg2qwerty.transforms).

Sampling-rate experiment (PLAN.md, Stage 2)
-------------------------------------------
The recordings are 2 kHz. `Downsample(factor)` low-pass filters and decimates
the raw EMG to 2000/factor Hz before the spectrogram. `front_end(rate)` then
scales the STFT so the frame rate stays at 125 Hz and a window covers the
same 32 ms:

    rate (Hz)  factor  n_fft  hop  freq bins  MLP input (bins x 16)
    2000       1       64     16   33         528   (baseline)
    1000       2       32      8   17         272
     500       4       16      4    9         144
     250       8        8      2    5          80

So every model still sees 125 frames/s and the same window/label layout, and
the encoders are unchanged. What does change, besides the information in the
signal: the per-band MLP gets fewer inputs (528 -> 80; a confound recorded
in PLAN.md), and the SpecAugment frequency-mask width is scaled with the
number of bins (4 of 33 bins -> 1 of 5), so it hides the same share of the
spectrum.

Where the downsampling sits: after the dataset has cut a window at 2 kHz
(label alignment is untouched) and after band rotation and the left/right
alignment jitter (both act on 2 kHz samples, so their size in milliseconds
is the same at every rate), right before LogSpectrogram.
"""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.signal import resample_poly

BASE_RATE_HZ = 2000
SAMPLE_RATES_HZ = (2000, 1000, 500, 250)


@dataclass
class Downsample:
    """Anti-aliased decimation along time (dim 0) by an integer factor.

    scipy.signal.resample_poly with up=1, down=factor: a Kaiser-windowed
    FIR low-pass (cutoff at the new Nyquist frequency, 20*factor+1 taps at
    2 kHz) applied with zero phase, then every factor-th sample is kept.
    Zero phase means no time shift relative to the labels; the price is a
    filter that looks 10*factor samples at 2 kHz (5*factor ms, i.e. 40 ms
    at 250 Hz) into the future. The window edges are zero-padded by the
    filter, which only touches the first/last ~10 output samples (well inside
    the 900 ms / 100 ms context padding of a training window).
    Output length is ceil(T / factor).
    """

    factor: int

    def __post_init__(self) -> None:
        assert self.factor >= 1

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.factor == 1:
            return tensor
        y = resample_poly(tensor.numpy(), up=1, down=self.factor, axis=0)
        return torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))


def front_end(sample_rate_hz: int = BASE_RATE_HZ) -> dict:
    """STFT and MLP sizes for a sampling rate (table in the module docstring)."""
    assert sample_rate_hz in SAMPLE_RATES_HZ, f"sample rate must be one of {SAMPLE_RATES_HZ}"
    factor = BASE_RATE_HZ // sample_rate_hz
    n_fft, hop = 64 // factor, 16 // factor
    bins = n_fft // 2 + 1
    return {
        "sample_rate_hz": sample_rate_hz,
        "downsample_factor": factor,
        "n_fft": n_fft,
        "hop_length": hop,
        "freq_bins": bins,
        "in_features": bins * 16,  # per band: bins x 16 electrodes
        # baseline masks up to 4 of 33 bins (12%); keep that share, at least 1 bin
        "freq_mask_param": max(1, round(4 * bins / 33)),
    }
