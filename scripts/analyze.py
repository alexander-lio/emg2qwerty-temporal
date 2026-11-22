"""Error analysis of finished runs, from their test_predictions.npz.

Run from the repo root (Colab: after the runs, with the data on local disk):

    python scripts/analyze.py --runs_dir /content/drive/MyDrive/emg2qwerty_runs \
        --data_root /content/data/89335547 --out report

Reads every run folder under --runs_dir that has test_predictions.npz,
results.json and config.json. A run's group is its folder name without the
seed suffix ("bilstm-e80-s1" -> "bilstm-e80"); seeds of a group are pooled
or averaged as stated per table. Only the test session is used, and only for
reporting: nothing here selects a model or a setting.

Skipped runs: the folders in IGNORE_RUNS (duplicates; extend with --ignore)
and any folder with a NO_PREDICTIONS.txt marker (its original best checkpoint
is lost, so its test_predictions.npz, if any, is not from that checkpoint).
Every other folder that is not analysed is also listed, with the reason
(missing test_predictions.npz / results.json / config.json, smoke test, no
windowed predictions): nothing is dropped silently. All of them appear in the
output and under "Left out" in analysis.md.

Writes to --out:
  tables/*.csv and tables/*.md   one table per analysis (below)
  figures/*.png                  if matplotlib is installed
  analysis.md                    all tables in one file, with short notes

Analyses
  1. runs / groups      val, windowed and full-session test CER per run, and
                        mean +- sd over seeds per group, with the S/D/I split.
  2. sdi                substitution / deletion / insertion rates per group.
                        Computed here with Levenshtein.editops(target, pred):
                        a deletion is a target character the model missed, an
                        insertion is an extra predicted character. (The course
                        metric calls editops(pred, target), which swaps the
                        names: its "IER" counts deletions and "DER" insertions.
                        CER is the same either way.)
  3. confusions         top substitution pairs (target -> predicted) per
                        group, and the share of substitutions between
                        physically adjacent QWERTY keys, against the share
                        expected if the wrong key were picked at random.
  4. hands              error rate of target characters typed with the left
                        vs the right hand (standard touch-typing assignment;
                        space, shift and keys off the main block are kept
                        apart). Insertions are counted by the hand of the
                        inserted key.
  5. bootstrap          paired bootstrap of the CER difference between two
                        groups over test utterances (prompts). Two variants:
                        "utterances" resamples utterances with errors averaged
                        over each group's seeds; "seeds+utterances" also
                        resamples seeds within each group, so training-seed
                        noise is in the interval too.
  6. gap                windowed vs full-session decoding: gap per run, its
                        paired bootstrap per group, error rate by position
                        inside the 498-frame decoding window (full-session
                        decoding has no windows, so it is the control), and
                        error rate by minute into the session, and whether the
                        full-session excess is a level shift or a drift
                        (table gap_drift).
  7. symmetric          symmetric-context minus windowed decoding (same
                        windows with 124 extra future frames, test_sym in the
                        npz; runs retested with that mode only), with a paired
                        bootstrap; its curve is added to the window-position
                        table and figure.
  8. boundary           why symmetric decoding raises the error rate at the
                        start of each window. window_position_sdi: the
                        window-position table split into sub / del / ins,
                        same runs in every decoding row. boundary_repeats:
                        the same character emitted on both sides of a window
                        boundary within a few frames (one keystroke emitted by
                        window k and again by window k+1), per 100 boundaries,
                        with full-session decoding as the base rate of genuine
                        double letters there. boundary_rule: the boundary rule
                        (below) applied to the symmetric decoding, on val
                        (val_predictions.npz) and test.

Boundary rule (test-time post-processing, no training): in the greedy output,
if label j equals label j-1, the two were emitted by adjacent windows, and
they are at most BOUNDARY_GAP_FRAMES apart, drop label j (window k keeps its
copy, window k+1's copy is dropped). Each window already emits only its own
498 frames, so "keep window k's emissions up to the boundary" is the current
layout; the rule removes the second emission of a keystroke both windows saw.
It cannot tell a duplicate from a genuine double letter typed within the gap;
the full-session row of boundary_repeats measures how often that happens.
The gap (12 frames = 96 ms) is fixed in advance, not tuned; the val sweep in
boundary_rule shows how much it matters. Computed from the saved argmax, so
it is exact (greedy decoding depends only on the argmax).

Error positions. Every target character gets an emission index from its
key-press time (emission e is stamped at input frame e + 124, frame f covers
2 kHz samples [16f, 16f + 64)). Substitutions and deletions are placed at
their target character, insertions at the frame where the model emitted the
extra character (from the saved per-frame argmax). Error rate of a bin =
errors in the bin / target characters in the bin.
"""

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "third_party" / "emg2qwerty"))

import Levenshtein  # noqa: E402

CONTEXT_FRAMES = 124      # EMGModule.CONTEXT_FRAMES
WINDOW_EMIT_FRAMES = 498  # EMGModule.WINDOW_EMIT_FRAMES
BOUNDARY_GAP_FRAMES = 12  # boundary rule (see docstring), fixed before running
BOUNDARY_GAP_SWEEP = (4, 8, 12, 16, 25)  # val only, sensitivity
HOP, N_FFT, RATE = 16, 64, 2000  # 2 kHz front end; frames are 125 Hz at every sampling rate
FRAME_S = HOP / RATE

# --------------------------------------------------------------------------
# Keyboard: positions (for adjacency) and hands
# --------------------------------------------------------------------------

ROWS = ["`1234567890-=", "qwertyuiop[]\\", "asdfghjkl;'", "zxcvbnm,./"]
ROW_X0 = [0.0, 1.5, 1.75, 2.25]  # x of the first key of each row, in key widths (ANSI stagger)
SHIFTED = dict(zip('~!@#$%^&*()_+{}|:"<>?', "`1234567890-=[]\\;',./"))
LEFT_KEYS = set("`12345qwertasdfgzxcvb")
KEY_POS = {k: (ROW_X0[r] + c, float(r)) for r, row in enumerate(ROWS) for c, k in enumerate(row)}


def base_key(ch: str) -> str:
    """Physical key of a character: 'A' -> 'a', '!' -> '1'."""
    ch = SHIFTED.get(ch, ch)
    return ch.lower() if ch.isalpha() else ch


def hand(ch: str) -> str:
    k = base_key(ch)
    if k == " ":
        return "space"
    if k in ("⌫", "⏎"):
        return "right"  # right pinky in touch typing
    if k in KEY_POS:
        return "left" if k in LEFT_KEYS else "right"
    return "other"  # shift key and anything off the main block


def adjacent(a: str, b: str) -> bool:
    """Neighbouring keys: centres at most 1.3 key widths apart (same row: 1.0;
    adjacent rows with the stagger: 1.03-1.25)."""
    pa, pb = KEY_POS.get(base_key(a)), KEY_POS.get(base_key(b))
    if pa is None or pb is None or base_key(a) == base_key(b):
        return False
    return float(np.hypot(pa[0] - pb[0], pa[1] - pb[1])) <= 1.3


def n_neighbours(k: str) -> int:
    return sum(adjacent(k, other) for other in KEY_POS)


# --------------------------------------------------------------------------
# Test session ground truth: character times and utterances
# --------------------------------------------------------------------------


def load_test_session(data_root: Path, config_path: Path):
    """Target text of the test session, the emission index of every target
    character, and its utterance (prompt) index."""
    import yaml
    from emg2qwerty.data import EMGSessionData

    cfg = yaml.safe_load(open(config_path))
    (entry,) = cfg["dataset"]["test"]
    session = EMGSessionData(data_root / f"{entry['session']}.hdf5")
    ts = session.timestamps
    label = session.ground_truth(ts[0], ts[-1])
    n_emissions = (len(ts) - N_FFT) // HOP + 1 - CONTEXT_FRAMES

    sample = np.searchsorted(ts, label.timestamps)
    frame = np.ceil((sample - (N_FFT - 1)) / HOP).astype(int)  # first frame whose newest sample is at/after the key press
    emission = np.clip(frame - CONTEXT_FRAMES, 0, n_emissions - 1)

    prompts = [p for p in session.prompts if p.get("payload_type") == "text_prompt"]
    starts = np.array([p["start"] for p in prompts])
    utt = np.clip(np.searchsorted(starts, label.timestamps, side="right") - 1, 0, None)
    _, utt = np.unique(utt, return_inverse=True)  # consecutive ids, empty prompts dropped
    return {"text": label.text, "emission": emission, "utterance": utt,
            "n_emissions": n_emissions, "n_prompts": len(prompts)}


# --------------------------------------------------------------------------
# Per-run error bookkeeping
# --------------------------------------------------------------------------


def greedy_frames(frame_argmax: np.ndarray, blank: int):
    """CTC greedy decode of a per-frame argmax: labels and the frame of each."""
    a = frame_argmax.astype(int)
    prev = np.concatenate([[blank], a[:-1]])
    keep = (a != blank) & (a != prev)
    return a[keep], np.flatnonzero(keep)


def phase_errors(target: str, pred: str, pred_frames: np.ndarray):
    """Per target character: substituted / deleted flags and insertions
    attributed to it; plus the frames of insertions and the substitution
    pairs. editops(target, pred): 'delete' = target char missed,
    'insert' = extra predicted char, 'replace' = substitution."""
    n = len(target)
    sub = np.zeros(n, int)
    dele = np.zeros(n, int)
    ins = np.zeros(n, int)
    ins_frames, ins_chars, ins_j, pairs = [], [], [], []
    for op, i, j in Levenshtein.editops(target, pred):
        if op == "replace":
            sub[i] = 1
            pairs.append((target[i], pred[j]))
        elif op == "delete":
            dele[i] = 1
        else:  # insert pred[j] before target[i]
            ins[min(i, n - 1)] += 1
            ins_frames.append(pred_frames[j])
            ins_chars.append(pred[j])
            ins_j.append(j)
    return {"sub": sub, "del": dele, "ins": ins, "ins_frames": np.array(ins_frames, int),
            "ins_chars": ins_chars, "ins_j": np.array(ins_j, int), "pairs": pairs,
            "pred_frames": np.asarray(pred_frames, int)}


def boundary_repeats(labels: np.ndarray, frames: np.ndarray, max_gap: int, emit: int = WINDOW_EMIT_FRAMES):
    """Indices j where labels[j] == labels[j-1], the two come from adjacent
    windows (frames on both sides of a multiple of `emit`) and are at most
    max_gap frames apart. For full-session decoding the same positions are
    used, though nothing is cut there (base rate of genuine double letters)."""
    if len(labels) < 2:
        return np.zeros(0, int)
    j = np.arange(1, len(labels))
    same = labels[1:] == labels[:-1]
    cross = frames[1:] // emit != frames[:-1] // emit
    close = frames[1:] - frames[:-1] <= max_gap
    return j[same & cross & close]


def apply_boundary_rule(labels: np.ndarray, frames: np.ndarray, max_gap: int = BOUNDARY_GAP_FRAMES):
    """The boundary rule: drop the second copy of a cross-boundary repeat."""
    keep = np.ones(len(labels), bool)
    keep[boundary_repeats(labels, frames, max_gap)] = False
    return labels[keep], frames[keep]


# Run folders left out of every table, with the reason.
IGNORE_RUNS = {
    "bilstm-s0": "pre-rename duplicate of bilstm-e80-s0",
}
NO_PREDICTIONS_MARKER = "NO_PREDICTIONS.txt"   # same name as in scripts/train.py
# Decoding modes saved in test_predictions.npz (see src/lightning_module.py)
PHASES = ("test", "test_sym", "test_full")
# test_sym_rule: the boundary rule applied to test_sym (computed here, not saved)
PHASES_ALL = ("test", "test_sym", "test_sym_rule", "test_full")
PHASE_NAME = {"test": "windowed", "test_sym": "symmetric", "test_sym_rule": "symmetric + boundary rule",
              "test_full": "full session", "val_win": "val windowed", "val_sym": "val symmetric",
              "val_sym_rule": "val symmetric + boundary rule"}


def val_phases(path: Path, blank: int, labels_to_str) -> dict:
    """val_predictions.npz -> {mode: {"target", "labels", "frames"}} for
    val_win and val_sym ({} if the file is missing)."""
    if not path.exists():
        return {}
    npz = np.load(path)
    out = {}
    for mode in ("val_win", "val_sym"):
        if f"{mode}__target_text" not in npz.files:
            continue
        labels, frames = greedy_frames(npz[f"{mode}__frame_argmax"], blank)
        assert labels_to_str(labels) == str(npz[f"{mode}__pred_text"]), f"{path}/{mode}: argmax != pred_text"
        out[mode] = {"target": str(npz[f"{mode}__target_text"]), "labels": labels, "frames": frames}
    return out


def cer(target: str, pred: str) -> float:
    return 100 * Levenshtein.distance(target, pred) / len(target)


def load_runs(runs_dir: Path, gt: dict, blank: int, labels_to_str, ignore: dict, skipped: list):
    """Runs with usable predictions. Left-out folders are appended to `skipped`
    as (name, reason)."""
    runs = []
    for d in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
        if d.name in ignore:
            skipped.append((d.name, ignore[d.name]))
            continue
        if (d / NO_PREDICTIONS_MARKER).exists():
            skipped.append((d.name, "no predictions: " + (d / NO_PREDICTIONS_MARKER).read_text().strip()))
            continue
        files = [d / "test_predictions.npz", d / "results.json", d / "config.json"]
        missing = [f.name for f in files if not f.exists()]
        if missing:
            if (d / "checkpoints").is_dir() or (d / "results.json").exists() or (d / "config.json").exists():
                why = f"no {' / '.join(missing)}"
                if missing == ["test_predictions.npz"]:
                    why += " (retest it: notebook cell 'runs without test predictions')"
                skipped.append((d.name, why))
            else:
                skipped.append((d.name, "not a run folder"))
            continue
        npz = np.load(files[0])
        res, cfg = json.load(open(files[1])), json.load(open(files[2]))
        if cfg.get("smoke"):
            skipped.append((d.name, "smoke test"))
            continue
        m = re.fullmatch(r"(.+)-s(\d+)", d.name)
        run = {"name": d.name, "group": m.group(1) if m else d.name,
               "seed": cfg.get("seed"), "encoder": cfg.get("encoder"),
               "val_cer": res.get("val_metrics", {}).get("val/CER"),
               "test_cer": res.get("test_metrics", {}).get("test/CER"),
               "full_cer": res.get("test_metrics", {}).get("test_full/CER"),
               "full_status": res.get("test_full", {}).get("status"),
               "sym_cer": res.get("test_metrics", {}).get("test_sym/CER"),
               "val_win_cer": res.get("val_metrics", {}).get("val_win/CER"),
               "val_sym_cer": res.get("val_metrics", {}).get("val_sym/CER"), "phases": {}}
        for phase in PHASES:
            if f"{phase}__target_text" not in npz.files:
                continue
            target = str(npz[f"{phase}__target_text"])
            pred = str(npz[f"{phase}__pred_text"])
            assert target == gt["text"], f"{d.name}: saved target text differs from the test session"
            labels, frames = greedy_frames(npz[f"{phase}__frame_argmax"], blank)
            assert labels_to_str(labels) == pred, f"{d.name}/{phase}: frame argmax does not decode to pred_text"
            run["phases"][phase] = phase_errors(target, pred, frames)
            run["phases"][phase]["labels"] = labels
            if phase == "test_sym":
                lr, fr = apply_boundary_rule(labels, frames)
                run["phases"]["test_sym_rule"] = phase_errors(target, labels_to_str(lr), fr)
                run["phases"]["test_sym_rule"]["labels"] = lr
        run["val_phases"] = val_phases(d / "val_predictions.npz", blank, labels_to_str)
        run["labels_to_str"] = labels_to_str
        if "test" in run["phases"]:
            runs.append(run)
        else:
            skipped.append((d.name, "test_predictions.npz has no windowed test predictions"))
    return runs


# --------------------------------------------------------------------------
# Tables
# --------------------------------------------------------------------------


def rates(e: dict, n: int) -> dict:
    S, D, I = int(e["sub"].sum()), int(e["del"].sum()), int(e["ins"].sum())
    return {"CER": 100 * (S + D + I) / n, "sub": 100 * S / n, "del": 100 * D / n, "ins": 100 * I / n}


def fmt(x, nd=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return ""
    return f"{x:.{nd}f}" if isinstance(x, (float, np.floating)) else str(x)


def mean_sd(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return ""
    if len(xs) == 1:
        return f"{xs[0]:.2f}"
    return f"{np.mean(xs):.2f} ± {np.std(xs, ddof=1):.2f}"


class Report:
    def __init__(self, out: Path):
        self.out = out
        (out / "tables").mkdir(parents=True, exist_ok=True)
        (out / "figures").mkdir(parents=True, exist_ok=True)
        self.sections = []

    def table(self, name: str, title: str, header: list, rows: list, note: str = ""):
        rows = [[fmt(v) for v in r] for r in rows]
        with open(self.out / "tables" / f"{name}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)
        md = [f"| {' | '.join(header)} |", f"|{'|'.join('---' for _ in header)}|"]
        md += [f"| {' | '.join(r)} |" for r in rows]
        text = f"## {title}\n\n" + (f"{note}\n\n" if note else "") + "\n".join(md) + "\n"
        (self.out / "tables" / f"{name}.md").write_text(text)
        self.sections.append(text)
        print("\n" + text)

    def figure(self, text: str):
        self.sections.append(text)

    def write(self, preamble: str):
        (self.out / "analysis.md").write_text(preamble + "\n\n" + "\n\n".join(self.sections))


def table_runs(rep, runs, n):
    rows = []
    for r in runs:
        w = rates(r["phases"]["test"], n)
        gap = r["full_cer"] - r["test_cer"] if r["full_cer"] is not None and r["test_cer"] is not None else None
        sgap = r["sym_cer"] - r["test_cer"] if r["sym_cer"] is not None and r["test_cer"] is not None else None
        vgap = (r["val_sym_cer"] - r["val_win_cer"]
                if r["val_sym_cer"] is not None and r["val_win_cer"] is not None else None)
        rows.append([r["name"], r["seed"], r["val_cer"], r["val_win_cer"], r["val_sym_cer"], vgap,
                     r["test_cer"], w["CER"], r["sym_cer"], sgap,
                     r["full_cer"], gap, r["full_status"], w["sub"], w["del"], w["ins"]])
    rep.table("runs", "Runs", ["run", "seed", "val CER", "val CER (windowed session)", "val CER (symmetric)",
                               "val: symmetric - windowed", "test CER (windowed)", "recomputed",
                               "test CER (symmetric)", "symmetric - windowed",
                               "test CER (full)", "full - windowed", "full session", "sub", "del", "ins"], rows,
              "Rates in % of target characters; sub/del/ins for windowed decoding. 'recomputed' is the CER from "
              "the saved predictions and must equal the logged test CER. 'symmetric': the same windows with "
              "124 extra future frames (1 s) as right context, emissions unchanged (empty: run not retested "
              "with that mode yet). 'val CER' comes from training-style windows (the selection metric); the "
              "val session is also decoded like the test session, windowed and symmetric, so the symmetric "
              "effect can be read on val (same checkpoint, only the right context differs).")
    for r in rows:
        if r[6] is not None and abs(r[6] - r[7]) > 0.01:
            print(f"WARNING: {r[0]}: logged test CER {r[6]} != recomputed {r[7]:.2f}")


def table_groups(rep, groups, n):
    rows = []
    for g, rs in groups.items():
        sdi = [rates(r["phases"]["test"], n) for r in rs]
        rows.append([g, len(rs), mean_sd([r["val_cer"] for r in rs]), mean_sd([r["test_cer"] for r in rs]),
                     mean_sd([r["sym_cer"] for r in rs]),
                     mean_sd([r["val_sym_cer"] - r["val_win_cer"] for r in rs
                              if r["val_sym_cer"] is not None and r["val_win_cer"] is not None]),
                     mean_sd([r["sym_cer"] - r["test_cer"] for r in rs if r["sym_cer"] is not None]),
                     mean_sd([r["full_cer"] for r in rs if r["full_status"] == "done"]),
                     mean_sd([s["sub"] for s in sdi]), mean_sd([s["del"] for s in sdi]),
                     mean_sd([s["ins"] for s in sdi])])
    rep.table("groups", "Groups (mean ± sd over seeds)",
              ["group", "seeds", "val CER", "test CER (windowed)", "test CER (symmetric)",
               "val: symmetric - windowed", "test: symmetric - windowed", "test CER (full)",
               "sub", "del", "ins"], rows,
              "Substitution / deletion / insertion rates in % of target characters (windowed decoding). "
              "Deletion = target character missed; insertion = extra predicted character. sd uses ddof=1.")


def table_confusions(rep, groups, top=15):
    keyboard_keys = list(KEY_POS)
    summary, rows = [], []
    for g, rs in groups.items():
        pairs = Counter(p for r in rs for p in r["phases"]["test"]["pairs"])
        total = sum(pairs.values())
        on_kb = [(a, b) for (a, b), c in pairs.items() for _ in range(c)
                 if base_key(a) in KEY_POS and base_key(b) in KEY_POS and base_key(a) != base_key(b)]
        adj = np.mean([adjacent(a, b) for a, b in on_kb]) if on_kb else np.nan
        chance = np.mean([n_neighbours(base_key(a)) / (len(keyboard_keys) - 1) for a, _ in on_kb]) if on_kb else np.nan
        case = sum(c for (a, b), c in pairs.items() if a != b and base_key(a) == base_key(b))
        summary.append([g, total, len(on_kb), 100 * adj, 100 * chance, 100 * case / max(total, 1)])
        for (a, b), c in pairs.most_common(top):
            rows.append([g, repr(a), repr(b), c, 100 * c / total, "yes" if adjacent(a, b) else ""])
    rep.table("neighbours", "Substitutions between neighbouring QWERTY keys",
              ["group", "substitutions", "both on main block", "% adjacent", "% adjacent if random", "% same key, other case"],
              summary,
              "Pooled over seeds. '% adjacent if random': expected share if the wrong key were drawn uniformly "
              f"from the other {len(keyboard_keys) - 1} main-block keys, given the observed target keys. "
              "Space, backspace, enter and shift are not on the main block grid.")
    rep.table("confusions", f"Top {top} substitutions per group (target -> predicted)",
              ["group", "target", "predicted", "count", "% of group's substitutions", "adjacent"], rows,
              "Pooled over seeds.")


def table_hands(rep, groups, gt):
    hands_of = np.array([hand(c) for c in gt["text"]])
    order = ["left", "right", "space", "other"]
    rows = []
    for g, rs in groups.items():
        for h in order:
            m = hands_of == h
            if not m.any():
                continue
            sd = [100 * (r["phases"]["test"]["sub"][m].sum() + r["phases"]["test"]["del"][m].sum()) / m.sum() for r in rs]
            ins = [sum(hand(c) == h for c in r["phases"]["test"]["ins_chars"]) / m.sum() * 100 for r in rs]
            rows.append([g, h, int(m.sum()), mean_sd(sd), mean_sd(ins)])
    rep.table("hands", "Left- vs right-hand errors",
              ["group", "hand", "target chars", "sub+del % of target chars", "insertions % of target chars"], rows,
              "Hand from the standard touch-typing assignment (left: `12345 qwert asdfg zxcvb; right: the rest of "
              "the main block, backspace, enter); the typist's actual fingering is not recorded. "
              "Mean ± sd over seeds, windowed decoding. Left wrist = left band, so this is also a per-band comparison.")


def utterance_errors(e: dict, utt: np.ndarray, n_utt: int) -> np.ndarray:
    return np.bincount(utt, weights=e["sub"] + e["del"] + e["ins"], minlength=n_utt)


def paired_bootstrap(Ea: np.ndarray, Eb: np.ndarray, N: np.ndarray, B: int, rng, resample_seeds: bool,
                     same_checkpoints: bool = False):
    """Ea, Eb: (seeds, utterances) error counts; N: target chars per utterance.
    Utterances are always resampled jointly for a and b (paired). With
    resample_seeds, seeds are resampled too: independently for two different
    models, or with the same indices when row k of Ea and Eb comes from the
    same checkpoint (same_checkpoints, e.g. windowed vs full-session decoding).
    Returns the observed CER difference a - b (points), its 95% interval and
    a two-sided bootstrap p-value."""
    assert not same_checkpoints or len(Ea) == len(Eb)
    obs = 100 * (Ea.mean(0).sum() - Eb.mean(0).sum()) / N.sum()
    U = len(N)
    deltas = np.empty(B)
    for b in range(B):
        u = rng.integers(U, size=U)
        a, bb = Ea, Eb
        if resample_seeds:
            ka = rng.integers(len(Ea), size=len(Ea))
            kb = ka if same_checkpoints else rng.integers(len(Eb), size=len(Eb))
            a, bb = Ea[ka], Eb[kb]
        deltas[b] = 100 * (a.mean(0)[u].sum() - bb.mean(0)[u].sum()) / N[u].sum()
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p = min(1.0, 2 * min((deltas <= 0).mean(), (deltas >= 0).mean()))
    return obs, lo, hi, p


def table_bootstrap(rep, groups, gt, pairs, B, seed):
    utt = gt["utterance"]
    n_utt = utt.max() + 1
    N = np.bincount(utt, minlength=n_utt).astype(float)
    rows = []
    for a, b in pairs:
        if a not in groups or b not in groups:
            print(f"bootstrap: skipping {a} vs {b} (missing group)")
            continue
        Ea = np.stack([utterance_errors(r["phases"]["test"], utt, n_utt) for r in groups[a]])
        Eb = np.stack([utterance_errors(r["phases"]["test"], utt, n_utt) for r in groups[b]])
        for variant, rs in (("utterances", False), ("seeds+utterances", True)):
            obs, lo, hi, p = paired_bootstrap(Ea, Eb, N, B, np.random.default_rng(seed), rs)
            rows.append([f"{a} - {b}", variant, f"{len(Ea)} / {len(Eb)}", obs, lo, hi, fmt(p, 4)])
        # same-seed pairs, for reference
        sa = {r["seed"]: r["test_cer"] for r in groups[a]}
        sb = {r["seed"]: r["test_cer"] for r in groups[b]}
        common = sorted(set(sa) & set(sb))
        d = [sa[s] - sb[s] for s in common]
        rows.append([f"{a} - {b}", "same-seed differences: " + ", ".join(f"s{s} {x:+.2f}" for s, x in zip(common, d)),
                     len(common), np.mean(d) if d else None, None, None, ""])
    rep.table("bootstrap", "Paired bootstrap over test utterances",
              ["comparison", "resampling", "seeds a / b", "CER diff (points)", "95% low", "95% high", "p (two-sided)"],
              rows,
              f"{n_utt} utterances (prompts) in the test session, {B} resamples, windowed decoding. Negative = "
              "first group better. 'utterances': errors averaged over each group's seeds, utterances resampled "
              "(test-set noise only). 'seeds+utterances': seeds resampled within each group as well, so the "
              "interval also covers training-seed noise; with 2-3 seeds per group that part is coarse.")


def position_bins(r_phase: dict, gt: dict, positions_of, edges, kinds=("sub", "del", "ins")):
    """Errors (of the given kinds) and target characters per bin of
    positions_of(emission index)."""
    pos_ref = positions_of(gt["emission"])
    errs_ref = sum(r_phase[k] for k in ("sub", "del") if k in kinds) + np.zeros(len(pos_ref))
    nb = len(edges) - 1
    which = np.clip(np.digitize(pos_ref, edges) - 1, 0, nb - 1)
    E = np.bincount(which, weights=errs_ref, minlength=nb)
    if "ins" in kinds and len(r_phase["ins_frames"]):
        wi = np.clip(np.digitize(positions_of(r_phase["ins_frames"]), edges) - 1, 0, nb - 1)
        E += np.bincount(wi, minlength=nb)
    Nn = np.bincount(which, minlength=nb)
    return E, Nn


def decoding_diff_table(rep, groups, gt, B, seed, phase, cer_key, name, title, note):
    """Per group: <phase> minus windowed test CER for the same checkpoints,
    per seed and as a paired bootstrap over utterances and seeds."""
    utt = gt["utterance"]
    n_utt = utt.max() + 1
    N = np.bincount(utt, minlength=n_utt).astype(float)
    rows = []
    for g, rs in groups.items():
        rs = [r for r in rs if phase in r["phases"]]
        if not rs:
            continue
        Ex = np.stack([utterance_errors(r["phases"][phase], utt, n_utt) for r in rs])
        Ew = np.stack([utterance_errors(r["phases"]["test"], utt, n_utt) for r in rs])
        obs, lo, hi, p = paired_bootstrap(Ex, Ew, N, B, np.random.default_rng(seed), True,
                                          same_checkpoints=True)
        per_seed = ", ".join(f"s{r['seed']} {r[cer_key] - r['test_cer']:+.2f}" for r in rs)
        row = [g, len(rs), per_seed, obs, lo, hi, fmt(p, 4)]
        if phase == "test_sym":   # the same comparison on the val session
            vd = [(r["seed"], r["val_sym_cer"] - r["val_win_cer"]) for r in rs
                  if r["val_sym_cer"] is not None and r["val_win_cer"] is not None]
            row += [", ".join(f"s{sd} {x:+.2f}" for sd, x in vd), np.mean([x for _, x in vd]) if vd else None]
        rows.append(row)
    if rows:
        header = ["group", "seeds", "per seed", "mean difference (points)", "95% low", "95% high", "p (two-sided)"]
        if phase == "test_sym":
            header += ["val: per seed", "val: mean difference"]
        rep.table(name, title, header, rows, note)
    else:
        print(f"{name}: no run has {phase} predictions yet; table skipped")


def table_gap(rep, groups, gt, B, seed, plt):
    decoding_diff_table(
        rep, groups, gt, B, seed, "test_full", "full_cer", "gap", "Full-session minus windowed test CER",
        "Positive = full-session decoding is worse. Paired bootstrap over utterances and seeds (same "
        "checkpoint decoded both ways). Runs whose full-session pass was skipped are left out. TDS must "
        "show exactly 0 (each emission sees only its own 125 frames).")
    decoding_diff_table(
        rep, groups, gt, B, seed, "test_sym", "sym_cer", "symmetric",
        "Symmetric-context minus windowed test CER",
        "Negative = 1 s of future context after each window helps. Same windows and emitted frames; the "
        "symmetric mode only adds 124 input frames on the right of each window. Paired bootstrap over "
        "utterances and seeds (same checkpoint decoded both ways). TDS and UniLSTM must show exactly 0: "
        "neither looks ahead. The val columns repeat the comparison on the validation session (decoded like "
        "the test session); the claim needs both splits to agree. Symmetric decoding waits for 1 s of future "
        "input, so it is an offline-accuracy result: it adds 1 s of output latency.")

    # Error rate by position inside the decoding window, for every decoding mode a group has
    edges_w = np.arange(0, WINDOW_EMIT_FRAMES + 50, 50)
    edges_w[-1] = WINDOW_EMIT_FRAMES
    in_window = lambda e: np.asarray(e) % WINDOW_EMIT_FRAMES
    rows, curves = [], {}
    for g, rs in groups.items():
        for phase in PHASES_ALL:
            rp = [r for r in rs if phase in r["phases"]]
            if not rp or (phase == "test" and not any(len(r["phases"]) > 1 for r in rs)):
                continue  # windowed-only groups have no reference row: left out
            E = Nn = 0
            for r in rp:
                e, nn = position_bins(r["phases"][phase], gt, in_window, edges_w)
                E, Nn = E + e, Nn + nn
            rate = 100 * E / np.maximum(Nn, 1)
            curves[(g, phase)] = rate
            rows.append([g, PHASE_NAME[phase], len(rp)] + [f"{x:.1f}" for x in rate])
    centers_s = (edges_w[:-1] + edges_w[1:]) / 2 * FRAME_S
    rep.table("gap_window_position", "Error rate by position inside the 498-frame decoding window",
              ["group", "decoding", "seeds"]
              + [f"{a * FRAME_S:.1f}-{b * FRAME_S:.1f} s" for a, b in zip(edges_w[:-1], edges_w[1:])],
              rows,
              "Errors per 100 target characters, pooled over seeds. Position = emission index mod 498 (window k "
              "emits frames 498k..498k+497 after 124 frames = 1 s of past context). Windowed: no future context "
              "after the last emitted frame. Symmetric: the same windows with 1 s of future context. Symmetric + "
              "boundary rule: see the boundary tables. Full session: no windows, the control. A windowed curve "
              "that rises at the right end and is flattened by the symmetric mode means the model was missing "
              "future context there. Rows of one group can pool different seeds (the 'seeds' column); "
              "window_position_sdi compares the same runs in every row.")

    # Error rate by minute into the session
    edges_t = np.arange(0, gt["n_emissions"] + 60 / FRAME_S, 60 / FRAME_S)
    minute = lambda e: np.asarray(e)
    with_full = {g: [r for r in rs if "test_full" in r["phases"]] for g, rs in groups.items()}
    with_full = {g: rs for g, rs in with_full.items() if rs}
    rows, tcurves, drift_rows = [], {}, []
    for g, rs in with_full.items():
        for phase in ("test", "test_full"):
            E = Nn = 0
            for r in rs:
                e, nn = position_bins(r["phases"][phase], gt, minute, edges_t)
                E, Nn = E + e, Nn + nn
            rate = 100 * E / np.maximum(Nn, 1)
            tcurves[(g, phase)] = (rate, Nn)
            rows.append([g, PHASE_NAME[phase]] + [f"{x:.0f}" for x in rate])
        # Shape of the full-session excess over time: level shift or drift?
        (rf, nf), (rw, _) = tcurves[(g, "test_full")], tcurves[(g, "test")]
        ok = nf > 0
        mins = np.arange(len(rf))[ok]
        excess, w = (rf - rw)[ok], nf[ok]
        slope = np.polyfit(mins, excess, 1, w=np.sqrt(w))[0]
        third = len(mins) // 3
        first = np.average(excess[:third], weights=w[:third])
        last = np.average(excess[-third:], weights=w[-third:])
        drift_rows.append([g, len(rs), np.average(excess, weights=w), first, last, slope, slope * (len(rf) - 1)])
    rep.table("gap_session_time", "Error rate by minute into the test session",
              ["group", "decoding"] + [f"{i}" for i in range(len(edges_t) - 1)], rows,
              "Errors per 100 target characters per minute of the session, pooled over seeds. The full-session "
              "minus windowed excess can have two shapes: a level shift (present from minute 0 and roughly "
              "constant) or a drift (growing over the session). Only a drift would point to the RNN state "
              "degrading over time; a level shift means full-session decoding is worse everywhere, from the "
              "start. The next table measures which.")
    rep.table("gap_drift", "Full-session excess over time: level shift or drift",
              ["group", "seeds", "mean excess", "first third", "last third", "slope (points / minute)",
               "slope x session length"], drift_rows,
              "Excess = full-session minus windowed errors per 100 target characters, per minute bin, pooled over "
              "seeds. Slope: least-squares line through the per-minute excess (weighted by target characters); "
              "'slope x session length' is the change it implies from the first to the last minute. Drift: last "
              "third clearly above the first and a positive slope. Level shift: first and last third about equal "
              "to the mean excess.")

    if plt is None:
        return
    groups_plotted = [g for g in groups if (g, "test_sym") in curves or (g, "test_full") in curves]
    fig, axes = plt.subplots(1, len(groups_plotted), figsize=(3.6 * len(groups_plotted), 3), sharey=True, squeeze=False)
    styles = {"test": dict(marker="o", ls="-"), "test_sym": dict(marker="^", ls="-."),
              "test_full": dict(marker="s", ls="--")}
    for ax, g in zip(axes[0], groups_plotted):
        for phase in PHASES:   # the boundary-rule curve is in the table only
            if (g, phase) in curves:
                ax.plot(centers_s, curves[(g, phase)], ms=3, label=PHASE_NAME[phase], **styles[phase])
        ax.set_title(g, fontsize=9)
        ax.set_xlabel("position in window (s after 1 s context)")
    axes[0][0].set_ylabel("errors / 100 target chars")
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(rep.out / "figures" / "gap_window_position.png", dpi=150)
    plt.close(fig)
    groups_plotted = list(with_full)
    fig, axes = plt.subplots(1, len(groups_plotted), figsize=(3.6 * len(groups_plotted), 3), sharey=True, squeeze=False)
    mins = np.arange(len(edges_t) - 1) + 0.5
    for ax, g in zip(axes[0], groups_plotted):
        for phase, style in (("test", "-"), ("test_full", "--")):
            rate, nn = tcurves[(g, phase)]
            ok = nn > 0
            ax.plot(mins[ok], rate[ok], ls=style, marker="o", ms=2.5, label=PHASE_NAME[phase])
        ax.set_title(g, fontsize=9)
        ax.set_xlabel("minute into session")
    axes[0][0].set_ylabel("errors / 100 target chars")
    axes[0][0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(rep.out / "figures" / "gap_session_time.png", dpi=150)
    plt.close(fig)
    rep.figure("Figures: `figures/gap_window_position.png`, `figures/gap_session_time.png`.")


def table_boundary(rep, groups, gt, B, seed):
    """Analysis 8: is the start-of-window rise under symmetric decoding made of
    duplicated characters at the window boundary, and does the boundary rule
    remove it? Only groups with symmetric predictions; within a group, only
    the runs that have them, so every row compares the same checkpoints."""
    sym_groups = {g: [r for r in rs if "test_sym" in r["phases"]] for g, rs in groups.items()}
    sym_groups = {g: rs for g, rs in sym_groups.items() if rs}
    if not sym_groups:
        print("boundary tables: no run has test_sym predictions yet; skipped")
        return
    edges_w = np.arange(0, WINDOW_EMIT_FRAMES + 50, 50)
    edges_w[-1] = WINDOW_EMIT_FRAMES
    in_window = lambda e: np.asarray(e) % WINDOW_EMIT_FRAMES

    # 1. window position split into sub / del / ins (same runs in every row)
    rows = []
    for g, rs in sym_groups.items():
        phases = [ph for ph in PHASES_ALL if all(ph in r["phases"] for r in rs)]
        for ph in phases:
            for kind in ("sub", "del", "ins"):
                E = Nn = 0
                for r in rs:
                    e, nn = position_bins(r["phases"][ph], gt, in_window, edges_w, kinds=(kind,))
                    E, Nn = E + e, Nn + nn
                rows.append([g, PHASE_NAME[ph], kind, len(rs)] + [f"{x:.1f}" for x in 100 * E / np.maximum(Nn, 1)])
    rep.table("window_position_sdi", "Window position split into substitutions, deletions, insertions",
              ["group", "decoding", "type", "seeds"]
              + [f"{a * FRAME_S:.1f}-{b * FRAME_S:.1f} s" for a, b in zip(edges_w[:-1], edges_w[1:])],
              rows,
              "Errors of one type per 100 target characters in the bin, pooled over the runs that have symmetric "
              "predictions (the same runs in every row of a group; the three types add up to the "
              "window-position rate). Substitutions and deletions sit at their target character, insertions at "
              "the frame of the extra character. Duplicate hypothesis: the symmetric rise in the first 0.4 s is "
              "insertions, and the boundary rule removes it.")

    # 2. cross-boundary repeats, by gap, per 100 boundaries
    gap_edges = [(1, 4), (5, 8), (9, 12), (13, 25), (26, 50)]
    n_bound = gt["n_emissions"] // WINDOW_EMIT_FRAMES
    rows = []
    for g, rs in sym_groups.items():
        for ph in [ph for ph in PHASES_ALL if all(ph in r["phases"] for r in rs)]:
            counts, n_ins, n_rule = np.zeros(len(gap_edges)), 0, 0
            for r in rs:
                e = r["phases"][ph]
                labels, frames = e["labels"], e["pred_frames"]
                j = boundary_repeats(labels, frames, 50)
                gaps = frames[j] - frames[j - 1]
                for k, (lo, hi) in enumerate(gap_edges):
                    counts[k] += ((gaps >= lo) & (gaps <= hi)).sum()
                jr = j[gaps <= BOUNDARY_GAP_FRAMES]
                n_rule += len(jr)
                ins = set(e["ins_j"].tolist())
                n_ins += sum((x in ins) or (x - 1 in ins) for x in jr)
            per = 100 / (n_bound * len(rs))
            rows.append([g, PHASE_NAME[ph], len(rs), n_bound] + [c * per for c in counts]
                        + [n_rule * per, 100 * n_ins / n_rule if n_rule else None])
        # val session, if val_predictions.npz exists for all of the group's runs
        if all(r["val_phases"] for r in rs):
            for mode in ("val_win", "val_sym"):
                counts, n_ins, n_rule, nb = np.zeros(len(gap_edges)), 0, 0, 0
                for r in rs:
                    v = r["val_phases"][mode]
                    j = boundary_repeats(v["labels"], v["frames"], 50)
                    gaps = v["frames"][j] - v["frames"][j - 1]
                    for k, (lo, hi) in enumerate(gap_edges):
                        counts[k] += ((gaps >= lo) & (gaps <= hi)).sum()
                    jr = j[gaps <= BOUNDARY_GAP_FRAMES]
                    n_rule += len(jr)
                    pred = r["labels_to_str"](v["labels"])
                    ins = {jj for op, _, jj in Levenshtein.editops(v["target"], pred) if op == "insert"}
                    n_ins += sum((x in ins) or (x - 1 in ins) for x in jr)
                    nb += max(int(v["frames"].max()) // WINDOW_EMIT_FRAMES if len(v["frames"]) else 0, 1)
                per = 100 / nb
                rows.append([g, PHASE_NAME[mode], len(rs), nb // len(rs)] + [c * per for c in counts]
                            + [n_rule * per, 100 * n_ins / n_rule if n_rule else None])
    rep.table("boundary_repeats", "The same character emitted on both sides of a window boundary",
              ["group", "decoding", "seeds", "boundaries per run"]
              + [f"gap {lo}-{hi} frames" for lo, hi in gap_edges]
              + [f"gap <= {BOUNDARY_GAP_FRAMES} (rule)", "% of those with one copy an insertion"], rows,
              "Per 100 window boundaries, pooled over seeds: consecutive identical characters in the greedy output, "
              "one emitted before a boundary (multiple of 498 emissions) and one after, by the gap between them "
              f"(1 frame = {1000 * FRAME_S:.0f} ms). Full session: the same positions, but nothing is cut there, "
              "so it is the base rate of genuine double letters (and model repeats) at those points. Duplicate "
              "hypothesis: symmetric well above windowed and full session at small gaps, and most of those with "
              "one copy counted as an insertion. Val rows: from val_predictions.npz (boundaries counted up to "
              "the last emission).")

    # 3. the rule: symmetric + rule minus symmetric, test (bootstrap) and val (sweep)
    utt = gt["utterance"]
    n_utt = utt.max() + 1
    N = np.bincount(utt, minlength=n_utt).astype(float)
    n = len(gt["text"])
    rows = []
    for g, rs in sym_groups.items():
        Er = np.stack([utterance_errors(r["phases"]["test_sym_rule"], utt, n_utt) for r in rs])
        Es = np.stack([utterance_errors(r["phases"]["test_sym"], utt, n_utt) for r in rs])
        obs, lo, hi, p = paired_bootstrap(Er, Es, N, B, np.random.default_rng(seed), True, same_checkpoints=True)
        sym_t = [rates(r["phases"]["test_sym"], n)["CER"] for r in rs]
        rule_t = [rates(r["phases"]["test_sym_rule"], n)["CER"] for r in rs]
        row = [g, len(rs), ", ".join(f"s{r['seed']} {b - a:+.2f}" for r, a, b in zip(rs, sym_t, rule_t)),
               np.mean(sym_t), np.mean(rule_t), obs, lo, hi, fmt(p, 4)]
        have_val = all("val_sym" in r["val_phases"] for r in rs)
        if have_val:
            vs, vr = [], {gap: [] for gap in BOUNDARY_GAP_SWEEP}
            for r in rs:
                v = r["val_phases"]["val_sym"]
                vs.append(cer(v["target"], r["labels_to_str"](v["labels"])))
                for gap in BOUNDARY_GAP_SWEEP:
                    lr, _ = apply_boundary_rule(v["labels"], v["frames"], gap)
                    vr[gap].append(cer(v["target"], r["labels_to_str"](lr)))
            row += [", ".join(f"s{r['seed']} {b - a:+.2f}" for r, a, b in zip(rs, vs, vr[BOUNDARY_GAP_FRAMES])),
                    np.mean(vs)] + [np.mean(vr[gap]) - np.mean(vs) for gap in BOUNDARY_GAP_SWEEP]
        else:
            row += ["(no val_predictions.npz)", None] + [None] * len(BOUNDARY_GAP_SWEEP)
        rows.append(row)
    rep.table("boundary_rule", f"Boundary rule (gap <= {BOUNDARY_GAP_FRAMES} frames) on symmetric decoding",
              ["group", "seeds", "test: per seed", "test CER symmetric", "test CER symmetric + rule",
               "test: rule - symmetric", "95% low", "95% high", "p (two-sided)", "val: per seed",
               "val CER symmetric"] + [f"val: rule - symmetric, gap <= {gap}" for gap in BOUNDARY_GAP_SWEEP],
              rows,
              "Negative = the rule helps. Test: paired bootstrap over utterances and seeds (same checkpoints, "
              f"only the rule differs). The gap ({BOUNDARY_GAP_FRAMES} frames) was fixed before running; the val "
              "sweep only shows how sensitive the result is, and nothing is chosen on test. For TDS and UniLSTM "
              "(symmetric = windowed) the rule can only remove genuine repeats, so their rows are its cost. Val "
              "CERs are recomputed from val_predictions.npz (may differ from results.json by a few hundredths if "
              "that file came from a later --val_predictions_only pass).")


def figure_sdi(rep, groups, n, plt):
    if plt is None:
        return
    names = list(groups)
    vals = {k: [np.mean([rates(r["phases"]["test"], n)[k] for r in groups[g]]) for g in names]
            for k in ("sub", "del", "ins")}
    fig, ax = plt.subplots(figsize=(1 + 0.9 * len(names), 3.2))
    bottom = np.zeros(len(names))
    for k, label in (("sub", "substitution"), ("del", "deletion"), ("ins", "insertion")):
        ax.bar(names, vals[k], bottom=bottom, label=label)
        bottom += vals[k]
    ax.set_ylabel("% of target characters")
    ax.set_title("Test errors by type (windowed, mean over seeds)", fontsize=10)
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(rep.out / "figures" / "sdi.png", dpi=150)
    plt.close(fig)
    rep.figure("Figure: `figures/sdi.png` (S/D/I per group).")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", required=True)
    ap.add_argument("--data_root", default="data/89335547")
    ap.add_argument("--config_path", default=str(ROOT / "third_party/emg2qwerty/config/user/single_user.yaml"))
    ap.add_argument("--out", default="report")
    ap.add_argument("--pairs", nargs="+", default=["bilstm-e80:tds-e80", "bilstm-e80:unilstm-e80"],
                    help="group pairs a:b for the paired bootstrap (CER a - b)")
    ap.add_argument("--groups", nargs="+", default=None,
                    help="only these groups (default: all found)")
    ap.add_argument("--bootstrap", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ignore", nargs="+", default=[],
                    help="more run folders to leave out (besides IGNORE_RUNS)")
    args = ap.parse_args()

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        plt = None
        print("matplotlib not installed: tables only, no figures")

    from emg2qwerty.charset import charset
    cs = charset()
    gt = load_test_session(Path(args.data_root), Path(args.config_path))
    n = len(gt["text"])
    print(f"test session: {n} target characters, {gt['utterance'].max() + 1} utterances "
          f"({gt['n_prompts']} prompts), {gt['n_emissions']} emissions")

    ignore = {**IGNORE_RUNS, **{name: "--ignore" for name in args.ignore}}
    skipped = []
    runs = load_runs(Path(args.runs_dir), gt, cs.null_class, cs.labels_to_str, ignore, skipped)
    for name, why in skipped:
        print(f"left out {name}: {why}")
    if args.groups:
        runs = [r for r in runs if r["group"] in args.groups]
    assert runs, f"no runs with test_predictions.npz under {args.runs_dir}"
    groups = defaultdict(list)
    for r in runs:
        groups[r["group"]].append(r)
    groups = dict(groups)
    print("groups: " + ", ".join(f"{g} ({len(rs)})" for g, rs in groups.items()))

    rep = Report(Path(args.out))
    table_runs(rep, runs, n)
    table_groups(rep, groups, n)
    figure_sdi(rep, groups, n, plt)
    table_confusions(rep, groups)
    table_hands(rep, groups, gt)
    table_bootstrap(rep, groups, gt, [tuple(p.split(":")) for p in args.pairs], args.bootstrap, args.seed)
    table_gap(rep, groups, gt, args.bootstrap, args.seed, plt)
    table_boundary(rep, groups, gt, args.bootstrap, args.seed)
    rep.write(
        "# Error analysis (test session)\n\n"
        f"Generated by `scripts/analyze.py` from {len(runs)} runs in {len(groups)} groups. "
        f"Test session: {n} target characters, {gt['utterance'].max() + 1} utterances. "
        "Test data is used for reporting only; no choice in this project was made on it."
        + ("\n\nLeft out: " + "; ".join(f"`{name}` ({why})" for name, why in skipped) + "." if skipped else "")
    )
    print(f"\nwrote {args.out}/analysis.md, {args.out}/tables/, {args.out}/figures/")


if __name__ == "__main__":
    main()
