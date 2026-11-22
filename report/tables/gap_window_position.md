## Error rate by position inside the 498-frame decoding window

Errors per 100 target characters, pooled over seeds. Position = emission index mod 498 (window k emits frames 498k..498k+497 after 124 frames = 1 s of context). If windowed decoding loses at the start of each window (too little past context) its curve is high on the left; the full-session row has no windows and serves as the control.

| group | decoding | 0.0-0.4 s | 0.4-0.8 s | 0.8-1.2 s | 1.2-1.6 s | 1.6-2.0 s | 2.0-2.4 s | 2.4-2.8 s | 2.8-3.2 s | 3.2-3.6 s | 3.6-4.0 s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bigru-e80 | windowed | 26.5 | 18.7 | 16.6 | 17.9 | 16.3 | 19.7 | 17.2 | 15.8 | 18.8 | 34.8 |
| bigru-e80 | full session | 20.6 | 21.5 | 18.9 | 20.0 | 19.1 | 21.0 | 21.2 | 21.5 | 20.4 | 20.8 |
| bilstm-e80 | windowed | 23.1 | 20.1 | 15.0 | 16.7 | 15.1 | 20.0 | 16.8 | 17.2 | 18.9 | 36.4 |
| bilstm-e80 | full session | 23.4 | 23.3 | 20.6 | 22.9 | 19.7 | 25.3 | 22.0 | 22.3 | 23.9 | 22.2 |
| bilstm-sr1000-e80 | windowed | 22.3 | 17.1 | 14.8 | 13.8 | 13.0 | 18.3 | 15.3 | 17.8 | 18.0 | 30.7 |
| bilstm-sr1000-e80 | full session | 26.1 | 24.6 | 26.9 | 23.2 | 23.9 | 27.5 | 26.1 | 27.7 | 24.6 | 23.4 |
| bilstm-sr250-e80 | windowed | 24.3 | 21.1 | 19.6 | 19.5 | 20.0 | 21.1 | 23.1 | 21.5 | 20.3 | 31.1 |
| bilstm-sr250-e80 | full session | 23.2 | 23.2 | 20.0 | 21.0 | 22.3 | 23.2 | 22.2 | 21.7 | 22.5 | 20.0 |
| bilstm-sr500-e80 | windowed | 21.0 | 18.0 | 18.1 | 16.2 | 17.2 | 19.8 | 17.9 | 17.8 | 17.5 | 27.5 |
| bilstm-sr500-e80 | full session | 23.0 | 24.2 | 22.2 | 21.0 | 23.1 | 23.2 | 25.7 | 23.2 | 24.4 | 22.0 |
| cnn-rnn-e80 | windowed | 18.2 | 21.6 | 19.5 | 18.2 | 18.1 | 22.4 | 19.0 | 18.9 | 19.6 | 28.1 |
| cnn-rnn-e80 | full session | 17.7 | 21.2 | 19.1 | 17.3 | 18.4 | 21.9 | 18.5 | 18.9 | 19.2 | 19.4 |
| tds-e80 | windowed | 21.8 | 22.7 | 19.1 | 17.9 | 20.4 | 24.5 | 20.6 | 21.4 | 21.5 | 21.4 |
| tds-e80 | full session | 21.8 | 22.7 | 19.1 | 17.9 | 20.4 | 24.5 | 20.6 | 21.4 | 21.5 | 21.4 |
| tds | windowed | 24.8 | 23.6 | 21.1 | 22.1 | 22.9 | 26.9 | 24.6 | 23.2 | 24.8 | 23.6 |
| tds | full session | 24.8 | 23.6 | 21.1 | 22.1 | 22.9 | 26.9 | 24.6 | 23.2 | 24.8 | 23.6 |
| tds-sr1000-e80 | windowed | 21.0 | 22.1 | 18.3 | 17.5 | 18.5 | 22.2 | 21.6 | 20.8 | 22.1 | 19.8 |
| tds-sr1000-e80 | full session | 21.0 | 22.1 | 18.3 | 17.5 | 18.5 | 22.2 | 21.6 | 20.8 | 22.1 | 19.8 |
| tds-sr250-e80 | windowed | 27.9 | 27.1 | 21.8 | 19.7 | 24.8 | 23.9 | 25.1 | 26.6 | 22.8 | 22.3 |
| tds-sr250-e80 | full session | 27.9 | 27.1 | 21.8 | 19.7 | 24.8 | 23.9 | 25.1 | 26.6 | 22.8 | 22.3 |
| tds-sr500-e80 | windowed | 22.1 | 23.0 | 19.8 | 21.2 | 21.2 | 25.2 | 22.7 | 21.2 | 20.5 | 21.8 |
| tds-sr500-e80 | full session | 22.1 | 23.0 | 19.8 | 21.2 | 21.2 | 25.2 | 22.7 | 21.2 | 20.5 | 21.8 |
| unilstm-e80 | windowed | 22.9 | 22.8 | 23.0 | 19.8 | 22.8 | 22.4 | 22.7 | 23.7 | 22.7 | 21.7 |
| unilstm-e80 | full session | 23.8 | 22.8 | 21.4 | 19.7 | 22.5 | 22.8 | 22.8 | 22.5 | 21.9 | 21.2 |
