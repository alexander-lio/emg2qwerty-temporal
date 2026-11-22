## Boundary rule (gap <= 12 frames) on symmetric decoding

Negative = the rule helps. Test: paired bootstrap over utterances and seeds (same checkpoints, only the rule differs). The gap (12 frames) was fixed before running; the val sweep only shows how sensitive the result is, and nothing is chosen on test. For TDS and UniLSTM (symmetric = windowed) the rule can only remove genuine repeats, so their rows are its cost. Val CERs are recomputed from val_predictions.npz (may differ from results.json by a few hundredths if that file came from a later --val_predictions_only pass).

| group | seeds | test: per seed | test CER symmetric | test CER symmetric + rule | test: rule - symmetric | 95% low | 95% high | p (two-sided) | val: per seed | val CER symmetric | val: rule - symmetric, gap <= 4 | val: rule - symmetric, gap <= 8 | val: rule - symmetric, gap <= 12 | val: rule - symmetric, gap <= 16 | val: rule - symmetric, gap <= 25 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bigru-e80 | 2 | s1 -0.37, s2 -0.26 | 18.81 | 18.50 | -0.31 | -0.50 | -0.17 | 0.0000 | s1 -0.31, s2 -0.29 | 17.94 | -0.02 | -0.07 | -0.30 | -0.53 | -0.61 |
| bilstm-e80 | 3 | s0 -0.06, s1 -0.11, s2 -0.15 | 18.80 | 18.69 | -0.11 | -0.20 | -0.04 | 0.0038 | s0 -0.20, s1 -0.24, s2 -0.33 | 17.43 | -0.02 | -0.08 | -0.26 | -0.36 | -0.43 |
| bilstm-sr250-e80 | 1 | s0 -0.09 | 20.68 | 20.60 | -0.09 | -0.18 | -0.02 | 0.0328 | s0 -0.07 | 20.56 | -0.02 | -0.07 | -0.07 | -0.02 | 0.00 |
| cnn-rnn-e80 | 1 | s2 +0.00 | 19.90 | 19.90 | 0.00 | 0.00 | 0.00 | 1.0000 | s2 +0.00 | 17.22 | 0.00 | 0.00 | 0.00 | 0.02 | 0.02 |
| tds-e80 | 2 | s0 +0.00, s1 +0.00 | 21.17 | 21.17 | 0.00 | 0.00 | 0.00 | 1.0000 | s0 +0.00, s1 +0.00 | 18.63 | 0.00 | 0.00 | 0.00 | 0.02 | 0.01 |
| tds-sr250-e80 | 1 | s0 +0.00 | 24.21 | 24.21 | 0.00 | 0.00 | 0.00 | 1.0000 | s0 +0.00 | 22.61 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| unilstm-e80 | 2 | s1 +0.00, s2 +0.00 | 22.47 | 22.47 | 0.00 | 0.00 | 0.00 | 1.0000 | s1 +0.00, s2 +0.00 | 20.28 | 0.00 | 0.00 | 0.00 | 0.02 | 0.02 |
| xfmr-e80 | 2 | s0 +0.00, s2 +0.00 | 25.23 | 25.23 | 0.00 | 0.00 | 0.00 | 1.0000 | s0 +0.00, s2 +0.00 | 23.66 | 0.00 | 0.00 | 0.00 | 0.00 | -0.14 |
| xfmr-lr3e-4-e80 | 1 | s0 +0.00 | 63.84 | 63.84 | 0.00 | 0.00 | 0.00 | 1.0000 | s0 +0.00 | 62.38 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
