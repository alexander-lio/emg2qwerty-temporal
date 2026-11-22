## Runs

Rates in % of target characters; sub/del/ins for windowed decoding. 'recomputed' is the CER from the saved predictions and must equal the logged test CER. 'symmetric': the same windows with 124 extra future frames (1 s) as right context, emissions unchanged (empty: run not retested with that mode yet). 'val CER' comes from training-style windows (the selection metric); the val session is also decoded like the test session, windowed and symmetric, so the symmetric effect can be read on val (same checkpoint, only the right context differs).

| run | seed | val CER | val CER (windowed session) | val CER (symmetric) | val: symmetric - windowed | test CER (windowed) | recomputed | test CER (symmetric) | symmetric - windowed | test CER (full) | full - windowed | full session | sub | del | ins |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bigru-e80-s1 | 1 | 19.03 | 18.83 | 17.77 | -1.06 | 19.65 | 19.65 | 18.46 | -1.19 | 19.71 | 0.06 | done | 11.97 | 5.88 | 1.79 |
| bigru-e80-s2 | 2 | 19.12 | 19.12 | 18.10 | -1.02 | 20.62 | 20.62 | 19.17 | -1.45 | 21.31 | 0.69 | done | 12.54 | 6.22 | 1.86 |
| bilstm-e80-s0 | 0 | 17.59 | 16.89 | 16.60 | -0.29 | 20.51 | 20.51 | 18.35 | -2.16 | 21.18 | 0.67 | done | 12.49 | 6.66 | 1.36 |
| bilstm-e80-s1 | 1 | 18.19 | 17.86 | 19.76 | 1.90 | 20.25 | 20.25 | 21.01 | 0.76 | 29.63 | 9.38 | done | 12.47 | 6.05 | 1.73 |
| bilstm-e80-s2 | 2 | 17.61 | 17.86 | 15.94 | -1.92 | 18.76 | 18.76 | 17.03 | -1.73 | 16.90 | -1.86 | done | 11.30 | 6.03 | 1.43 |
| bilstm-sr1000-e80-s0 | 0 | 16.95 |  |  |  | 18.02 | 18.02 |  |  | 25.42 | 7.39 | done | 10.94 | 5.68 | 1.40 |
| bilstm-sr250-e80-s0 | 0 | 21.75 | 21.33 | 20.56 | -0.77 | 22.04 | 22.04 | 20.68 | -1.36 | 21.96 | -0.09 | done | 14.24 | 5.62 | 2.18 |
| bilstm-sr500-e80-s0 | 0 | 17.90 |  |  |  | 19.04 | 19.04 |  |  | 23.23 | 4.19 | done | 12.51 | 5.04 | 1.49 |
| cnn-rnn-e80-s1 | 1 | 17.21 |  |  |  | 19.88 | 19.88 |  |  | 18.93 | -0.95 | done | 13.25 | 4.93 | 1.71 |
| cnn-rnn-e80-s2 | 2 | 18.25 | 18.19 | 17.22 | -0.97 | 20.75 | 20.75 | 19.90 | -0.84 | 19.41 | -1.34 | done | 13.25 | 5.62 | 1.88 |
| tds-e80-s0 | 0 | 18.92 | 18.90 | 18.90 | 0.00 | 20.55 | 20.55 | 20.55 | 0.00 | 20.55 | 0.00 | done | 14.11 | 4.50 | 1.95 |
| tds-e80-s1 | 1 | 19.41 | 18.37 | 18.37 | 0.00 | 21.79 | 21.79 | 21.79 | 0.00 | 21.79 | 0.00 | done | 14.46 | 5.23 | 2.10 |
| tds-e80-s2 | 2 | 18.83 |  |  |  | 21.09 | 21.09 |  |  | 21.09 | 0.00 | done | 14.55 | 4.78 | 1.77 |
| tds-s0 | 0 | 23.11 |  |  |  | 23.77 | 23.77 |  |  | 23.77 | 0.00 | done | 15.22 | 6.76 | 1.79 |
| tds-sr1000-e80-s0 | 0 | 18.17 |  |  |  | 20.40 | 20.40 |  |  | 20.40 | 0.00 | done | 13.66 | 5.23 | 1.51 |
| tds-sr250-e80-s0 | 0 | 22.88 | 22.61 | 22.61 | 0.00 | 24.21 | 24.21 | 24.21 | 0.00 | 24.21 | 0.00 | done | 16.23 | 5.45 | 2.53 |
| tds-sr500-e80-s0 | 0 | 18.90 |  |  |  | 21.87 | 21.87 |  |  | 21.87 | 0.00 | done | 14.03 | 6.22 | 1.62 |
| unilstm-e80-s1 | 1 | 21.29 | 20.05 | 20.05 | 0.00 | 22.82 | 22.82 | 22.82 | 0.00 | 22.48 | -0.35 | done | 15.54 | 5.04 | 2.25 |
| unilstm-e80-s2 | 2 | 21.49 | 20.51 | 20.51 | 0.00 | 22.11 | 22.11 | 22.11 | 0.00 | 21.81 | -0.30 | done | 15.47 | 4.47 | 2.16 |
| xfmr-e80-s0 | 0 | 23.81 | 23.74 | 23.83 | 0.09 | 25.65 | 25.65 | 24.92 | -0.73 |  |  | skipped | 13.57 | 8.90 | 3.18 |
| xfmr-e80-s1 | 1 | 24.70 |  |  |  | 25.33 | 25.33 |  |  |  |  | skipped | 13.96 | 8.90 | 2.46 |
| xfmr-e80-s2 | 2 | 24.57 | 23.83 | 23.50 | -0.33 | 25.78 | 25.78 | 25.55 | -0.24 |  |  | skipped | 14.72 | 7.82 | 3.24 |
| xfmr-lr3e-4-e80-s0 | 0 | 62.43 | 62.18 | 62.38 | 0.20 | 64.02 | 64.02 | 63.84 | -0.17 |  |  | skipped | 5.84 | 57.99 | 0.19 |
