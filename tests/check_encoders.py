"""Numerical checks on the models. Run from the repo root:

    python tests/check_encoders.py

For every encoder config in scripts/train.py this prints the exact parameter
count and verifies, on random input (eval mode):
  1. Output length is T - 124 for a training window (622 frames) and for a
     longer input, i.e. all models share the TDS emission timing.
  2. The measured temporal dependence of one emission on the input frames:
     perturb one input frame at a time and see which emissions change. This
     gives the receptive field (past/future frames) empirically, instead of
     trusting a hand calculation or the word "causal".
  3. Sliding-window decoding (EMGModule.forward_windowed) of a long input
     equals decoding each 622-frame window separately, and for TDS equals
     full-session decoding.
"""

import importlib.util
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "third_party" / "emg2qwerty"))

spec = importlib.util.spec_from_file_location("train", ROOT / "scripts" / "train.py")
train = importlib.util.module_from_spec(spec)
spec.loader.exec_module(train)
from src.lightning_module import EMGModule  # noqa: E402

CTX = EMGModule.CONTEXT_FRAMES  # 124
FRAME_MS = 8.0  # 16-sample hop at 2 kHz


def build(name):
    cfg = train.ENCODER_CONFIGS[name]
    empty = OmegaConf.create({})
    greedy = OmegaConf.create({"_target_": "emg2qwerty.decoder.CTCGreedyDecoder"})
    return EMGModule(528, [384], cfg["encoder_type"], cfg["encoder_kwargs"],
                     empty, empty, greedy).eval()


def count(m):
    return sum(p.numel() for p in m.parameters())


@torch.no_grad()
def dependence(model, T, j):
    """Input frames that emission j depends on, as (first, last) offsets
    relative to the emission's own time stamp (input frame j + CTX)."""
    x = torch.randn(T, 1, 2, 16, 33)
    base = model(x)[j]
    touched = []
    for t in range(T):
        x2 = x.clone()
        x2[t] += 1.0
        if not torch.equal(model(x2)[j], base):  # bitwise
            touched.append(t - (j + CTX))
    return min(touched), max(touched)


@torch.no_grad()
def main():
    torch.manual_seed(0)
    print(f"{'encoder':12s} {'total':>10s} {'front end':>10s} {'encoder':>10s} "
          f"{'head':>7s}   past / future context of one emission")
    for name in train.ENCODER_CONFIGS:
        m = build(name)
        for T in (622, 1500):
            out = m(torch.randn(T, 2, 2, 16, 33))
            assert out.shape == (T - CTX, 2, 99), (name, T, out.shape)

        # Emission in the middle of a 622-frame training window.
        lo, hi = dependence(m, 622, 250)
        past = f"{-lo} frames ({-lo * FRAME_MS:.0f} ms)"
        future = f"{hi} frames ({hi * FRAME_MS:.0f} ms)"
        print(f"{name:12s} {count(m):>10,} {count(m.spec_norm) + count(m.mlp):>10,} "
              f"{count(m.encoder):>10,} {count(m.head):>7,}   past {past}, future {future}")

        # Sliding-window decoding: right length for every model; for TDS it
        # must reproduce full-session decoding (each emission only depends on
        # its own 125 frames); for the others it must equal decoding each
        # 622-frame window on its own.
        x = torch.randn(1500, 1, 2, 16, 33)
        win = m.forward_windowed(x, batch_size=2)
        assert win.shape == (1500 - CTX, 1, 99)
        emit = m.WINDOW_EMIT_FRAMES
        for k, s0 in enumerate(range(0, 1500 - CTX, emit)):
            ref = m(x[s0 : s0 + CTX + emit])
            assert torch.allclose(win[k * emit : k * emit + ref.shape[0]], ref, atol=1e-4)
        if name == "tds":
            diff = (win - m(x)).abs().max().item()
            assert diff < 1e-4, diff
            print(f"  tds: windowed decode == full-session decode (max diff {diff:.1e})")

        # Symmetric-context decoding (future=124): same length; must equal the
        # plain windowed decoding for encoders that do not look ahead, and must
        # equal "decode window + 124 future frames, keep the first 498" for all.
        for T in (1500, 2000):   # 2000: the last windows run out of future frames
            x = torch.randn(T, 1, 2, 16, 33)
            win = m.forward_windowed(x, batch_size=2)
            sym = m.forward_windowed(x, batch_size=2, future=CTX)
            assert sym.shape == (T - CTX, 1, 99), (name, sym.shape)
            for k, s0 in enumerate(range(0, T - CTX, emit)):
                ref = m(x[s0 : s0 + CTX + emit + CTX])[:emit]
                assert torch.allclose(sym[k * emit : k * emit + ref.shape[0]], ref, atol=1e-4)
            diff = (sym - win).abs().max().item()
            if name in ("tds", "unilstm"):
                assert diff < 1e-4, (name, diff)
        print(f"  symmetric-context decode (+{CTX} future frames) vs windowed: max diff {diff:.1e}"
              + ("  (no lookahead: identical)" if name in ("tds", "unilstm") else ""))
    print("\nNotes: emission 250 of a 622-frame window sits at input frame 374, so "
          "context limited only by the window shows up as past 374 / future 247.\n"
          "The comparison is bitwise, so any influence counts, however small. "
          "Future 0 = causal (TDS, unidirectional LSTM).")

if __name__ == "__main__":
    main()
