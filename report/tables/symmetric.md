## Symmetric-context minus windowed test CER

Negative = 1 s of future context after each window helps. Same windows and emitted frames; the symmetric mode only adds 124 input frames on the right of each window. Paired bootstrap over utterances and seeds (same checkpoint decoded both ways). TDS and UniLSTM must show exactly 0: neither looks ahead. The val columns repeat the comparison on the validation session (decoded like the test session); the claim needs both splits to agree. Symmetric decoding waits for 1 s of future input, so it is an offline-accuracy result: it adds 1 s of output latency.

| group | seeds | per seed | mean difference (points) | 95% low | 95% high | p (two-sided) | val: per seed | val: mean difference |
|---|---|---|---|---|---|---|---|---|
| bigru-e80 | 2 | s1 -1.19, s2 -1.45 | -1.32 | -1.91 | -0.73 | 0.0000 | s1 -1.06, s2 -1.02 | -1.04 |
| bilstm-e80 | 3 | s0 -2.16, s1 +0.76, s2 -1.73 | -1.04 | -2.34 | 0.62 | 0.2312 | s0 -0.29, s1 +1.90, s2 -1.92 | -0.10 |
| bilstm-sr250-e80 | 1 | s0 -1.36 | -1.36 | -2.05 | -0.70 | 0.0000 | s0 -0.77 | -0.77 |
| cnn-rnn-e80 | 1 | s2 -0.84 | -0.84 | -1.26 | -0.44 | 0.0000 | s2 -0.97 | -0.97 |
| tds-e80 | 2 | s0 +0.00, s1 +0.00 | 0.00 | 0.00 | 0.00 | 1.0000 | s0 +0.00, s1 +0.00 | 0.00 |
| tds-sr250-e80 | 1 | s0 +0.00 | 0.00 | 0.00 | 0.00 | 1.0000 | s0 +0.00 | 0.00 |
| unilstm-e80 | 2 | s1 +0.00, s2 +0.00 | 0.00 | 0.00 | 0.00 | 1.0000 | s1 +0.00, s2 +0.00 | 0.00 |
| xfmr-e80 | 2 | s0 -0.73, s2 -0.24 | -0.49 | -1.15 | 0.13 | 0.1316 | s0 +0.09, s2 -0.33 | -0.12 |
| xfmr-lr3e-4-e80 | 1 | s0 -0.17 | -0.17 | -0.78 | 0.43 | 0.5924 | s0 +0.20 | 0.20 |
