## Paired bootstrap over test utterances

153 utterances (prompts) in the test session, 10000 resamples, windowed decoding. Negative = first group better. 'utterances': errors averaged over each group's seeds, utterances resampled (test-set noise only). 'seeds+utterances': seeds resampled within each group as well, so the interval also covers training-seed noise; with 2-3 seeds per group that part is coarse.

| comparison | resampling | seeds a / b | CER diff (points) | 95% low | 95% high | p (two-sided) |
|---|---|---|---|---|---|---|
| bilstm-e80 - tds-e80 | utterances | 3 / 3 | -1.30 | -2.28 | -0.33 | 0.0090 |
| bilstm-e80 - tds-e80 | seeds+utterances | 3 / 3 | -1.30 | -2.94 | 0.15 | 0.0812 |
| bilstm-e80 - tds-e80 | same-seed differences: s0 -0.04, s1 -1.53, s2 -2.33 | 3 | -1.30 |  |  |  |
| bilstm-e80 - unilstm-e80 | utterances | 3 / 2 | -2.60 | -3.51 | -1.72 | 0.0000 |
| bilstm-e80 - unilstm-e80 | seeds+utterances | 3 / 2 | -2.60 | -4.09 | -1.21 | 0.0000 |
| bilstm-e80 - unilstm-e80 | same-seed differences: s1 -2.53, s2 -3.35 | 2 | -2.94 |  |  |  |
| bilstm-sr1000-e80 - bilstm-e80 | utterances | 1 / 3 | -1.82 | -2.65 | -0.96 | 0.0000 |
| bilstm-sr1000-e80 - bilstm-e80 | seeds+utterances | 1 / 3 | -1.82 | -3.02 | -0.49 | 0.0108 |
| bilstm-sr1000-e80 - bilstm-e80 | same-seed differences: s0 -2.49 | 1 | -2.49 |  |  |  |
| bilstm-sr250-e80 - bilstm-e80 | utterances | 1 / 3 | 2.25 | 1.09 | 3.44 | 0.0000 |
| bilstm-sr250-e80 - bilstm-e80 | seeds+utterances | 1 / 3 | 2.25 | 0.79 | 3.80 | 0.0024 |
| bilstm-sr250-e80 - bilstm-e80 | same-seed differences: s0 +1.58 | 1 | 1.58 |  |  |  |
| tds-sr250-e80 - tds-e80 | utterances | 1 / 3 | 3.06 | 1.73 | 4.36 | 0.0000 |
| tds-sr250-e80 - tds-e80 | seeds+utterances | 1 / 3 | 3.06 | 1.57 | 4.53 | 0.0000 |
| tds-sr250-e80 - tds-e80 | same-seed differences: s0 +3.65 | 1 | 3.65 |  |  |  |
