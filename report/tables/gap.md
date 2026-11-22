## Full-session minus windowed test CER

Positive = full-session decoding is worse. Paired bootstrap over utterances and seeds (same checkpoint decoded both ways). Runs whose full-session pass was skipped are left out. TDS must show exactly 0 (each emission sees only its own 125 frames).

| group | seeds | per seed | mean difference (points) | 95% low | 95% high | p (two-sided) |
|---|---|---|---|---|---|---|
| bigru-e80 | 2 | s1 +0.06, s2 +0.69 | 0.38 | -0.57 | 1.31 | 0.4078 |
| bilstm-e80 | 3 | s0 +0.67, s1 +9.38, s2 -1.86 | 2.73 | -1.68 | 9.00 | 0.4402 |
| bilstm-sr1000-e80 | 1 | s0 +7.39 | 7.39 | 6.23 | 8.55 | 0.0000 |
| bilstm-sr250-e80 | 1 | s0 -0.09 | -0.09 | -1.02 | 0.83 | 0.8598 |
| bilstm-sr500-e80 | 1 | s0 +4.19 | 4.19 | 3.27 | 5.13 | 0.0000 |
| cnn-rnn-e80 | 2 | s1 -0.95, s2 -1.34 | -1.15 | -1.71 | -0.60 | 0.0000 |
| tds-e80 | 3 | s0 +0.00, s1 +0.00, s2 +0.00 | 0.00 | 0.00 | 0.00 | 1.0000 |
| tds | 1 | s0 +0.00 | 0.00 | 0.00 | 0.00 | 1.0000 |
| tds-sr1000-e80 | 1 | s0 +0.00 | 0.00 | 0.00 | 0.00 | 1.0000 |
| tds-sr250-e80 | 1 | s0 +0.00 | 0.00 | 0.00 | 0.00 | 1.0000 |
| tds-sr500-e80 | 1 | s0 +0.00 | 0.00 | 0.00 | 0.00 | 1.0000 |
| unilstm-e80 | 2 | s1 -0.35, s2 -0.30 | -0.32 | -0.84 | 0.19 | 0.2174 |
