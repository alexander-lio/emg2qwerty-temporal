## The same character emitted on both sides of a window boundary

Per 100 window boundaries, pooled over seeds: consecutive identical characters in the greedy output, one emitted before a boundary (multiple of 498 emissions) and one after, by the gap between them (1 frame = 8 ms). Full session: the same positions, but nothing is cut there, so it is the base rate of genuine double letters (and model repeats) at those points. Duplicate hypothesis: symmetric well above windowed and full session at small gaps, and most of those with one copy counted as an insertion. Val rows: from val_predictions.npz (boundaries counted up to the last emission).

| group | decoding | seeds | boundaries per run | gap 1-4 frames | gap 5-8 frames | gap 9-12 frames | gap 13-25 frames | gap 26-50 frames | gap <= 12 (rule) | % of those with one copy an insertion |
|---|---|---|---|---|---|---|---|---|---|---|
| bigru-e80 | windowed | 2 | 282 | 0.00 | 0.00 | 0.00 | 0.18 | 2.13 | 0.00 |  |
| bigru-e80 | symmetric | 2 | 282 | 0.18 | 2.13 | 3.55 | 7.80 | 3.19 | 5.85 | 84.85 |
| bigru-e80 | symmetric + boundary rule | 2 | 282 | 0.00 | 0.00 | 0.00 | 8.51 | 3.19 | 0.00 |  |
| bigru-e80 | full session | 2 | 282 | 0.00 | 0.00 | 0.00 | 0.35 | 2.66 | 0.00 |  |
| bigru-e80 | val windowed | 2 | 212 | 0.00 | 0.24 | 0.24 | 1.42 | 2.12 | 0.47 | 50.00 |
| bigru-e80 | val symmetric | 2 | 212 | 0.47 | 1.42 | 5.66 | 11.79 | 1.89 | 7.55 | 81.25 |
| bilstm-e80 | windowed | 3 | 282 | 0.00 | 0.24 | 0.00 | 0.47 | 1.30 | 0.24 | 50.00 |
| bilstm-e80 | symmetric | 3 | 282 | 0.47 | 0.71 | 1.06 | 4.61 | 2.48 | 2.25 | 78.95 |
| bilstm-e80 | symmetric + boundary rule | 3 | 282 | 0.00 | 0.00 | 0.00 | 4.73 | 2.48 | 0.00 |  |
| bilstm-e80 | full session | 3 | 282 | 0.00 | 0.00 | 0.47 | 1.06 | 2.13 | 0.47 | 75.00 |
| bilstm-e80 | val windowed | 3 | 212 | 0.00 | 0.31 | 0.00 | 0.47 | 1.89 | 0.31 | 100.00 |
| bilstm-e80 | val symmetric | 3 | 212 | 0.63 | 1.42 | 4.25 | 7.39 | 2.36 | 6.29 | 87.50 |
| bilstm-sr250-e80 | windowed | 1 | 282 | 0.35 | 0.71 | 0.00 | 0.00 | 1.77 | 1.06 | 100.00 |
| bilstm-sr250-e80 | symmetric | 1 | 282 | 1.77 | 0.00 | 0.00 | 0.71 | 2.48 | 1.77 | 80.00 |
| bilstm-sr250-e80 | symmetric + boundary rule | 1 | 282 | 0.00 | 0.00 | 0.00 | 0.71 | 2.48 | 0.00 |  |
| bilstm-sr250-e80 | full session | 1 | 282 | 0.00 | 0.00 | 0.00 | 1.42 | 2.13 | 0.00 |  |
| bilstm-sr250-e80 | val windowed | 1 | 212 | 0.00 | 0.00 | 0.00 | 0.47 | 1.89 | 0.00 |  |
| bilstm-sr250-e80 | val symmetric | 1 | 212 | 0.47 | 0.94 | 0.00 | 2.36 | 1.42 | 1.42 | 100.00 |
| cnn-rnn-e80 | windowed | 1 | 282 | 0.00 | 0.00 | 0.00 | 0.00 | 1.77 | 0.00 |  |
| cnn-rnn-e80 | symmetric | 1 | 282 | 0.00 | 0.00 | 0.00 | 0.35 | 2.13 | 0.00 |  |
| cnn-rnn-e80 | symmetric + boundary rule | 1 | 282 | 0.00 | 0.00 | 0.00 | 0.35 | 2.13 | 0.00 |  |
| cnn-rnn-e80 | full session | 1 | 282 | 0.00 | 0.00 | 0.00 | 0.35 | 2.48 | 0.00 |  |
| cnn-rnn-e80 | val windowed | 1 | 212 | 0.47 | 0.47 | 0.00 | 0.94 | 0.94 | 0.94 | 100.00 |
| cnn-rnn-e80 | val symmetric | 1 | 212 | 0.00 | 0.00 | 0.00 | 0.94 | 1.42 | 0.00 |  |
| tds-e80 | windowed | 2 | 282 | 0.00 | 0.00 | 0.00 | 0.89 | 1.24 | 0.00 |  |
| tds-e80 | symmetric | 2 | 282 | 0.00 | 0.00 | 0.00 | 0.89 | 1.24 | 0.00 |  |
| tds-e80 | symmetric + boundary rule | 2 | 282 | 0.00 | 0.00 | 0.00 | 0.89 | 1.24 | 0.00 |  |
| tds-e80 | full session | 2 | 282 | 0.00 | 0.00 | 0.00 | 0.89 | 1.24 | 0.00 |  |
| tds-e80 | val windowed | 2 | 212 | 0.00 | 0.00 | 0.00 | 1.65 | 1.42 | 0.00 |  |
| tds-e80 | val symmetric | 2 | 212 | 0.00 | 0.00 | 0.00 | 1.65 | 1.42 | 0.00 |  |
| tds-sr250-e80 | windowed | 1 | 282 | 0.00 | 0.00 | 0.00 | 1.06 | 1.77 | 0.00 |  |
| tds-sr250-e80 | symmetric | 1 | 282 | 0.00 | 0.00 | 0.00 | 1.06 | 1.77 | 0.00 |  |
| tds-sr250-e80 | symmetric + boundary rule | 1 | 282 | 0.00 | 0.00 | 0.00 | 1.06 | 1.77 | 0.00 |  |
| tds-sr250-e80 | full session | 1 | 282 | 0.00 | 0.00 | 0.00 | 1.06 | 1.77 | 0.00 |  |
| tds-sr250-e80 | val windowed | 1 | 212 | 0.00 | 0.00 | 0.00 | 2.36 | 0.94 | 0.00 |  |
| tds-sr250-e80 | val symmetric | 1 | 212 | 0.00 | 0.00 | 0.00 | 2.36 | 0.94 | 0.00 |  |
| unilstm-e80 | windowed | 2 | 282 | 0.00 | 0.00 | 0.00 | 0.18 | 1.60 | 0.00 |  |
| unilstm-e80 | symmetric | 2 | 282 | 0.00 | 0.00 | 0.00 | 0.18 | 1.60 | 0.00 |  |
| unilstm-e80 | symmetric + boundary rule | 2 | 282 | 0.00 | 0.00 | 0.00 | 0.18 | 1.60 | 0.00 |  |
| unilstm-e80 | full session | 2 | 282 | 0.00 | 0.00 | 0.00 | 0.35 | 1.77 | 0.00 |  |
| unilstm-e80 | val windowed | 2 | 212 | 0.00 | 0.00 | 0.00 | 1.89 | 1.42 | 0.00 |  |
| unilstm-e80 | val symmetric | 2 | 212 | 0.00 | 0.00 | 0.00 | 1.89 | 1.42 | 0.00 |  |
| xfmr-e80 | windowed | 2 | 282 | 0.00 | 0.00 | 0.00 | 5.50 | 1.42 | 0.00 |  |
| xfmr-e80 | symmetric | 2 | 282 | 0.00 | 0.00 | 0.00 | 4.26 | 1.24 | 0.00 |  |
| xfmr-e80 | symmetric + boundary rule | 2 | 282 | 0.00 | 0.00 | 0.00 | 4.26 | 1.24 | 0.00 |  |
| xfmr-e80 | val windowed | 2 | 212 | 0.00 | 0.00 | 0.00 | 5.90 | 2.12 | 0.00 |  |
| xfmr-e80 | val symmetric | 2 | 212 | 0.00 | 0.00 | 0.00 | 5.66 | 2.36 | 0.00 |  |
| xfmr-lr3e-4-e80 | windowed | 1 | 282 | 0.00 | 0.00 | 0.00 | 0.71 | 1.77 | 0.00 |  |
| xfmr-lr3e-4-e80 | symmetric | 1 | 282 | 0.00 | 0.00 | 0.00 | 1.42 | 2.13 | 0.00 |  |
| xfmr-lr3e-4-e80 | symmetric + boundary rule | 1 | 282 | 0.00 | 0.00 | 0.00 | 1.42 | 2.13 | 0.00 |  |
| xfmr-lr3e-4-e80 | val windowed | 1 | 212 | 0.00 | 0.00 | 0.00 | 0.00 | 1.89 | 0.00 |  |
| xfmr-lr3e-4-e80 | val symmetric | 1 | 212 | 0.00 | 0.00 | 0.00 | 0.00 | 2.36 | 0.00 |  |
