## Full-session excess over time: level shift or drift

Excess = full-session minus windowed errors per 100 target characters, per minute bin, pooled over seeds. Slope: least-squares line through the per-minute excess (weighted by target characters); 'slope x session length' is the change it implies from the first to the last minute. Drift: last third clearly above the first and a positive slope. Level shift: first and last third about equal to the mean excess.

| group | seeds | mean excess | first third | last third | slope (points / minute) | slope x session length |
|---|---|---|---|---|---|---|
| bigru-e80 | 2 | 0.38 | 0.85 | -0.23 | -0.08 | -1.37 |
| bilstm-e80 | 3 | 2.73 | 2.71 | 2.71 | -0.01 | -0.13 |
| bilstm-sr1000-e80 | 1 | 7.39 | 8.05 | 6.65 | -0.14 | -2.57 |
| bilstm-sr250-e80 | 1 | -0.09 | 1.48 | -1.94 | -0.28 | -5.08 |
| bilstm-sr500-e80 | 1 | 4.19 | 5.15 | 3.55 | -0.15 | -2.67 |
| cnn-rnn-e80 | 2 | -1.15 | -1.73 | -1.39 | 0.01 | 0.15 |
| tds-e80 | 3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| tds | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| tds-sr1000-e80 | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| tds-sr250-e80 | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| tds-sr500-e80 | 1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| unilstm-e80 | 2 | -0.32 | -0.32 | -0.55 | 0.01 | 0.15 |
