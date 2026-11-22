## Error rate by minute into the test session

Errors per 100 target characters per minute of the session, pooled over seeds. The full-session minus windowed excess can have two shapes: a level shift (present from minute 0 and roughly constant) or a drift (growing over the session). Only a drift would point to the RNN state degrading over time; a level shift means full-session decoding is worse everywhere, from the start. The next table measures which.

| group | decoding | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bigru-e80 | windowed | 14 | 20 | 21 | 19 | 19 | 16 | 18 | 19 | 16 | 17 | 22 | 25 | 18 | 28 | 19 | 23 | 26 | 19 | 20 |
| bigru-e80 | full session | 17 | 23 | 24 | 16 | 18 | 16 | 17 | 18 | 16 | 19 | 23 | 26 | 19 | 28 | 19 | 22 | 27 | 20 | 18 |
| bilstm-e80 | windowed | 15 | 21 | 22 | 16 | 18 | 16 | 14 | 17 | 17 | 19 | 23 | 26 | 17 | 28 | 21 | 21 | 23 | 20 | 20 |
| bilstm-e80 | full session | 19 | 24 | 24 | 19 | 20 | 19 | 21 | 20 | 19 | 20 | 24 | 27 | 21 | 28 | 22 | 27 | 28 | 23 | 22 |
| bilstm-sr1000-e80 | windowed | 15 | 20 | 22 | 16 | 18 | 12 | 12 | 17 | 13 | 15 | 23 | 22 | 16 | 23 | 20 | 19 | 23 | 19 | 19 |
| bilstm-sr1000-e80 | full session | 27 | 27 | 28 | 22 | 25 | 22 | 28 | 21 | 19 | 21 | 28 | 27 | 24 | 29 | 23 | 31 | 31 | 26 | 21 |
| bilstm-sr250-e80 | windowed | 22 | 23 | 25 | 17 | 25 | 17 | 20 | 21 | 22 | 24 | 27 | 23 | 17 | 27 | 21 | 23 | 24 | 19 | 23 |
| bilstm-sr250-e80 | full session | 23 | 25 | 26 | 20 | 24 | 20 | 25 | 22 | 22 | 22 | 25 | 25 | 16 | 27 | 21 | 21 | 21 | 17 | 18 |
| bilstm-sr500-e80 | windowed | 13 | 19 | 24 | 16 | 18 | 15 | 17 | 17 | 17 | 19 | 23 | 21 | 17 | 22 | 19 | 23 | 23 | 21 | 18 |
| bilstm-sr500-e80 | full session | 22 | 23 | 27 | 23 | 21 | 19 | 24 | 21 | 22 | 25 | 25 | 24 | 19 | 26 | 19 | 26 | 29 | 25 | 21 |
| cnn-rnn-e80 | windowed | 16 | 23 | 21 | 18 | 20 | 16 | 16 | 18 | 16 | 18 | 25 | 26 | 18 | 26 | 18 | 21 | 27 | 18 | 23 |
| cnn-rnn-e80 | full session | 15 | 20 | 19 | 17 | 20 | 14 | 17 | 17 | 15 | 18 | 24 | 27 | 17 | 26 | 17 | 20 | 26 | 17 | 20 |
| tds-e80 | windowed | 16 | 20 | 21 | 18 | 20 | 15 | 18 | 19 | 17 | 17 | 27 | 28 | 22 | 28 | 24 | 20 | 29 | 23 | 19 |
| tds-e80 | full session | 16 | 20 | 21 | 18 | 20 | 15 | 18 | 19 | 17 | 17 | 27 | 28 | 22 | 28 | 24 | 20 | 29 | 23 | 19 |
| tds | windowed | 23 | 23 | 25 | 21 | 21 | 17 | 21 | 19 | 19 | 20 | 29 | 31 | 23 | 32 | 27 | 24 | 30 | 23 | 21 |
| tds | full session | 23 | 23 | 25 | 21 | 21 | 17 | 21 | 19 | 19 | 20 | 29 | 31 | 23 | 32 | 27 | 24 | 30 | 23 | 21 |
| tds-sr1000-e80 | windowed | 14 | 21 | 22 | 19 | 24 | 14 | 18 | 18 | 12 | 18 | 25 | 27 | 20 | 27 | 22 | 18 | 28 | 21 | 18 |
| tds-sr1000-e80 | full session | 14 | 21 | 22 | 19 | 24 | 14 | 18 | 18 | 12 | 18 | 25 | 27 | 20 | 27 | 22 | 18 | 28 | 21 | 18 |
| tds-sr250-e80 | windowed | 23 | 21 | 23 | 18 | 29 | 27 | 26 | 24 | 23 | 24 | 32 | 29 | 22 | 25 | 25 | 21 | 26 | 22 | 23 |
| tds-sr250-e80 | full session | 23 | 21 | 23 | 18 | 29 | 27 | 26 | 24 | 23 | 24 | 32 | 29 | 22 | 25 | 25 | 21 | 26 | 22 | 23 |
| tds-sr500-e80 | windowed | 16 | 21 | 21 | 17 | 25 | 17 | 16 | 22 | 19 | 17 | 31 | 30 | 19 | 24 | 25 | 23 | 30 | 25 | 19 |
| tds-sr500-e80 | full session | 16 | 21 | 21 | 17 | 25 | 17 | 16 | 22 | 19 | 17 | 31 | 30 | 19 | 24 | 25 | 23 | 30 | 25 | 19 |
| unilstm-e80 | windowed | 15 | 23 | 26 | 19 | 23 | 17 | 19 | 19 | 18 | 18 | 24 | 29 | 25 | 28 | 21 | 26 | 31 | 21 | 20 |
| unilstm-e80 | full session | 15 | 23 | 26 | 17 | 23 | 18 | 19 | 17 | 17 | 19 | 24 | 29 | 26 | 27 | 21 | 25 | 31 | 21 | 20 |
