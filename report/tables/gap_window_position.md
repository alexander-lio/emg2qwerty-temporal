## Error rate by position inside the 498-frame decoding window

Errors per 100 target characters, pooled over seeds. Position = emission index mod 498 (window k emits frames 498k..498k+497 after 124 frames = 1 s of past context). Windowed: no future context after the last emitted frame. Symmetric: the same windows with 1 s of future context. Symmetric + boundary rule: see the boundary tables. Full session: no windows, the control. A windowed curve that rises at the right end and is flattened by the symmetric mode means the model was missing future context there. Rows of one group can pool different seeds (the 'seeds' column); window_position_sdi compares the same runs in every row.

| group | decoding | seeds | 0.0-0.4 s | 0.4-0.8 s | 0.8-1.2 s | 1.2-1.6 s | 1.6-2.0 s | 2.0-2.4 s | 2.4-2.8 s | 2.8-3.2 s | 3.2-3.6 s | 3.6-4.0 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bigru-e80 | windowed | 2 | 26.6 | 18.7 | 16.6 | 17.9 | 16.3 | 19.7 | 17.2 | 15.8 | 18.8 | 34.8 |
| bigru-e80 | symmetric | 2 | 30.8 | 18.5 | 16.5 | 18.3 | 16.1 | 19.2 | 17.2 | 15.9 | 18.4 | 17.7 |
| bigru-e80 | symmetric + boundary rule | 2 | 27.7 | 18.5 | 16.5 | 18.3 | 16.1 | 19.2 | 17.2 | 15.9 | 18.4 | 17.6 |
| bigru-e80 | full session | 2 | 20.6 | 21.5 | 18.9 | 20.0 | 19.1 | 21.0 | 21.2 | 21.5 | 20.4 | 20.8 |
| bilstm-e80 | windowed | 3 | 23.1 | 20.1 | 15.0 | 16.7 | 15.1 | 20.0 | 16.8 | 17.2 | 18.9 | 36.4 |
| bilstm-e80 | symmetric | 3 | 27.8 | 23.5 | 16.5 | 15.9 | 15.0 | 20.0 | 17.0 | 16.2 | 18.5 | 17.7 |
| bilstm-e80 | symmetric + boundary rule | 3 | 26.8 | 23.5 | 16.5 | 15.9 | 15.0 | 20.0 | 17.0 | 16.2 | 18.5 | 17.7 |
| bilstm-e80 | full session | 3 | 23.4 | 23.3 | 20.6 | 22.9 | 19.7 | 25.3 | 22.0 | 22.3 | 23.9 | 22.2 |
| bilstm-sr1000-e80 | windowed | 1 | 22.3 | 17.1 | 14.8 | 13.8 | 13.0 | 18.3 | 15.3 | 17.8 | 18.0 | 30.7 |
| bilstm-sr1000-e80 | full session | 1 | 26.1 | 24.6 | 26.9 | 23.2 | 23.9 | 27.5 | 26.1 | 27.7 | 24.6 | 23.4 |
| bilstm-sr250-e80 | windowed | 1 | 24.3 | 21.1 | 19.6 | 19.5 | 20.0 | 21.1 | 22.7 | 21.5 | 20.3 | 31.1 |
| bilstm-sr250-e80 | symmetric | 1 | 22.8 | 21.5 | 20.9 | 19.5 | 18.3 | 22.2 | 21.8 | 21.2 | 19.8 | 18.9 |
| bilstm-sr250-e80 | symmetric + boundary rule | 1 | 21.9 | 21.5 | 20.9 | 19.5 | 18.3 | 22.2 | 21.8 | 21.2 | 19.8 | 18.9 |
| bilstm-sr250-e80 | full session | 1 | 23.2 | 23.2 | 20.0 | 21.0 | 22.3 | 23.2 | 22.2 | 21.7 | 22.5 | 20.0 |
| bilstm-sr500-e80 | windowed | 1 | 21.0 | 18.0 | 18.1 | 16.2 | 17.2 | 19.8 | 17.9 | 17.8 | 17.5 | 27.5 |
| bilstm-sr500-e80 | full session | 1 | 23.0 | 24.2 | 22.2 | 21.0 | 23.1 | 23.2 | 25.7 | 23.2 | 24.4 | 22.0 |
| cnn-rnn-e80 | windowed | 2 | 18.2 | 21.6 | 19.5 | 18.2 | 18.1 | 22.4 | 19.0 | 18.9 | 19.6 | 28.1 |
| cnn-rnn-e80 | symmetric | 1 | 17.2 | 22.1 | 20.7 | 15.8 | 17.9 | 23.7 | 19.2 | 20.4 | 20.5 | 21.6 |
| cnn-rnn-e80 | symmetric + boundary rule | 1 | 17.2 | 22.1 | 20.7 | 15.8 | 17.9 | 23.7 | 19.2 | 20.4 | 20.5 | 21.6 |
| cnn-rnn-e80 | full session | 2 | 17.7 | 21.2 | 19.1 | 17.3 | 18.4 | 21.9 | 18.5 | 18.9 | 19.2 | 19.4 |
| tds-e80 | windowed | 3 | 21.8 | 22.7 | 19.1 | 17.9 | 20.4 | 24.5 | 20.6 | 21.4 | 21.5 | 21.4 |
| tds-e80 | symmetric | 2 | 23.0 | 23.1 | 19.4 | 18.6 | 20.5 | 23.7 | 19.8 | 21.0 | 21.4 | 21.1 |
| tds-e80 | symmetric + boundary rule | 2 | 23.0 | 23.1 | 19.4 | 18.6 | 20.5 | 23.7 | 19.8 | 21.0 | 21.4 | 21.1 |
| tds-e80 | full session | 3 | 21.8 | 22.7 | 19.1 | 17.9 | 20.4 | 24.5 | 20.6 | 21.4 | 21.5 | 21.4 |
| tds | windowed | 1 | 24.8 | 23.6 | 21.1 | 22.1 | 22.9 | 26.9 | 24.6 | 23.2 | 24.8 | 23.6 |
| tds | full session | 1 | 24.8 | 23.6 | 21.1 | 22.1 | 22.9 | 26.9 | 24.6 | 23.2 | 24.8 | 23.6 |
| tds-sr1000-e80 | windowed | 1 | 21.0 | 22.1 | 18.3 | 17.5 | 18.5 | 22.2 | 21.6 | 20.8 | 22.1 | 19.8 |
| tds-sr1000-e80 | full session | 1 | 21.0 | 22.1 | 18.3 | 17.5 | 18.5 | 22.2 | 21.6 | 20.8 | 22.1 | 19.8 |
| tds-sr250-e80 | windowed | 1 | 27.9 | 27.1 | 21.8 | 19.7 | 24.8 | 23.9 | 25.1 | 26.6 | 22.8 | 22.3 |
| tds-sr250-e80 | symmetric | 1 | 27.9 | 27.1 | 21.8 | 19.7 | 24.8 | 23.9 | 25.1 | 26.6 | 22.8 | 22.3 |
| tds-sr250-e80 | symmetric + boundary rule | 1 | 27.9 | 27.1 | 21.8 | 19.7 | 24.8 | 23.9 | 25.1 | 26.6 | 22.8 | 22.3 |
| tds-sr250-e80 | full session | 1 | 27.9 | 27.1 | 21.8 | 19.7 | 24.8 | 23.9 | 25.1 | 26.6 | 22.8 | 22.3 |
| tds-sr500-e80 | windowed | 1 | 22.1 | 23.0 | 19.8 | 21.2 | 21.2 | 25.2 | 22.7 | 21.2 | 20.5 | 21.8 |
| tds-sr500-e80 | full session | 1 | 22.1 | 23.0 | 19.8 | 21.2 | 21.2 | 25.2 | 22.7 | 21.2 | 20.5 | 21.8 |
| unilstm-e80 | windowed | 2 | 22.9 | 22.8 | 23.0 | 19.8 | 22.9 | 22.4 | 22.7 | 23.8 | 22.7 | 21.7 |
| unilstm-e80 | symmetric | 2 | 22.9 | 22.8 | 23.0 | 19.8 | 22.9 | 22.4 | 22.7 | 23.8 | 22.7 | 21.7 |
| unilstm-e80 | symmetric + boundary rule | 2 | 22.9 | 22.8 | 23.0 | 19.8 | 22.9 | 22.4 | 22.7 | 23.8 | 22.7 | 21.7 |
| unilstm-e80 | full session | 2 | 23.8 | 22.8 | 21.4 | 19.7 | 22.5 | 22.8 | 22.8 | 22.5 | 21.9 | 21.2 |
| xfmr-e80 | windowed | 3 | 28.6 | 24.8 | 22.1 | 22.9 | 23.7 | 28.1 | 25.3 | 25.8 | 26.3 | 28.5 |
| xfmr-e80 | symmetric | 2 | 28.6 | 24.0 | 22.1 | 23.5 | 22.5 | 28.0 | 24.4 | 26.4 | 25.8 | 27.2 |
| xfmr-e80 | symmetric + boundary rule | 2 | 28.6 | 24.0 | 22.1 | 23.5 | 22.5 | 28.0 | 24.4 | 26.4 | 25.8 | 27.2 |
| xfmr-lr3e-4-e80 | windowed | 1 | 62.1 | 65.6 | 63.0 | 59.5 | 64.1 | 63.8 | 61.4 | 66.3 | 69.3 | 64.8 |
| xfmr-lr3e-4-e80 | symmetric | 1 | 63.2 | 66.6 | 63.0 | 60.2 | 64.3 | 61.4 | 61.2 | 65.9 | 68.3 | 64.1 |
| xfmr-lr3e-4-e80 | symmetric + boundary rule | 1 | 63.2 | 66.6 | 63.0 | 60.2 | 64.3 | 61.4 | 61.2 | 65.9 | 68.3 | 64.1 |
