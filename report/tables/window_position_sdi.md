## Window position split into substitutions, deletions, insertions

Errors of one type per 100 target characters in the bin, pooled over the runs that have symmetric predictions (the same runs in every row of a group; the three types add up to the window-position rate). Substitutions and deletions sit at their target character, insertions at the frame of the extra character. Duplicate hypothesis: the symmetric rise in the first 0.4 s is insertions, and the boundary rule removes it.

| group | decoding | type | seeds | 0.0-0.4 s | 0.4-0.8 s | 0.8-1.2 s | 1.2-1.6 s | 1.6-2.0 s | 2.0-2.4 s | 2.4-2.8 s | 2.8-3.2 s | 3.2-3.6 s | 3.6-4.0 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bigru-e80 | windowed | sub | 2 | 14.3 | 12.5 | 9.8 | 11.4 | 12.8 | 11.9 | 11.8 | 12.3 | 13.5 | 12.2 |
| bigru-e80 | windowed | del | 2 | 9.0 | 4.3 | 3.9 | 4.3 | 2.4 | 5.2 | 3.7 | 2.7 | 4.1 | 22.0 |
| bigru-e80 | windowed | ins | 2 | 3.2 | 1.9 | 3.0 | 2.3 | 1.1 | 2.6 | 1.7 | 0.8 | 1.3 | 0.6 |
| bigru-e80 | symmetric | sub | 2 | 15.4 | 13.3 | 10.5 | 11.7 | 12.6 | 11.7 | 11.8 | 12.0 | 13.0 | 11.6 |
| bigru-e80 | symmetric | del | 2 | 3.0 | 2.7 | 3.1 | 4.0 | 2.4 | 4.8 | 3.8 | 2.9 | 4.4 | 3.9 |
| bigru-e80 | symmetric | ins | 2 | 12.4 | 2.5 | 3.0 | 2.5 | 1.1 | 2.7 | 1.6 | 1.0 | 0.9 | 2.3 |
| bigru-e80 | symmetric + boundary rule | sub | 2 | 15.3 | 13.3 | 10.5 | 11.7 | 12.6 | 11.7 | 11.8 | 12.0 | 13.0 | 11.2 |
| bigru-e80 | symmetric + boundary rule | del | 2 | 3.1 | 2.7 | 3.1 | 4.0 | 2.4 | 4.8 | 3.8 | 2.9 | 4.4 | 4.2 |
| bigru-e80 | symmetric + boundary rule | ins | 2 | 9.3 | 2.5 | 3.0 | 2.5 | 1.1 | 2.7 | 1.6 | 1.0 | 0.9 | 2.2 |
| bigru-e80 | full session | sub | 2 | 15.1 | 13.8 | 12.4 | 13.1 | 14.6 | 12.6 | 15.0 | 15.3 | 14.1 | 14.2 |
| bigru-e80 | full session | del | 2 | 3.9 | 5.0 | 4.4 | 5.1 | 3.7 | 6.2 | 5.0 | 4.6 | 4.9 | 5.6 |
| bigru-e80 | full session | ins | 2 | 1.7 | 2.7 | 2.1 | 1.8 | 0.8 | 2.2 | 1.2 | 1.5 | 1.4 | 1.0 |
| bilstm-e80 | windowed | sub | 3 | 11.7 | 13.0 | 9.4 | 11.7 | 11.6 | 13.4 | 11.5 | 13.4 | 12.2 | 12.7 |
| bilstm-e80 | windowed | del | 3 | 9.4 | 4.8 | 3.6 | 3.4 | 2.9 | 4.6 | 3.6 | 2.3 | 5.6 | 23.5 |
| bilstm-e80 | windowed | ins | 3 | 2.1 | 2.3 | 2.0 | 1.6 | 0.6 | 2.0 | 1.7 | 1.4 | 1.1 | 0.2 |
| bilstm-e80 | symmetric | sub | 3 | 15.4 | 13.9 | 8.9 | 10.6 | 11.8 | 13.6 | 11.5 | 12.7 | 12.9 | 12.0 |
| bilstm-e80 | symmetric | del | 3 | 4.4 | 5.5 | 5.4 | 3.6 | 2.5 | 4.3 | 3.8 | 2.1 | 4.3 | 3.7 |
| bilstm-e80 | symmetric | ins | 3 | 8.0 | 4.0 | 2.3 | 1.6 | 0.7 | 2.0 | 1.7 | 1.4 | 1.3 | 2.0 |
| bilstm-e80 | symmetric + boundary rule | sub | 3 | 15.3 | 13.8 | 8.9 | 10.6 | 11.8 | 13.6 | 11.5 | 12.7 | 12.9 | 11.8 |
| bilstm-e80 | symmetric + boundary rule | del | 3 | 4.5 | 5.6 | 5.4 | 3.6 | 2.5 | 4.3 | 3.8 | 2.1 | 4.3 | 3.9 |
| bilstm-e80 | symmetric + boundary rule | ins | 3 | 7.0 | 4.0 | 2.3 | 1.6 | 0.7 | 2.0 | 1.7 | 1.4 | 1.3 | 2.0 |
| bilstm-e80 | full session | sub | 3 | 14.1 | 13.2 | 10.9 | 13.1 | 12.3 | 13.5 | 13.7 | 14.7 | 14.1 | 11.9 |
| bilstm-e80 | full session | del | 3 | 6.5 | 7.0 | 6.2 | 6.8 | 5.5 | 8.5 | 5.9 | 5.2 | 7.4 | 8.0 |
| bilstm-e80 | full session | ins | 3 | 2.8 | 3.2 | 3.5 | 3.1 | 1.8 | 3.3 | 2.5 | 2.4 | 2.4 | 2.3 |
| bilstm-sr250-e80 | windowed | sub | 1 | 14.5 | 14.6 | 13.2 | 14.4 | 14.9 | 14.5 | 14.2 | 15.5 | 12.3 | 14.3 |
| bilstm-sr250-e80 | windowed | del | 1 | 6.9 | 3.5 | 4.0 | 3.1 | 3.6 | 3.8 | 5.7 | 4.3 | 5.8 | 16.1 |
| bilstm-sr250-e80 | windowed | ins | 1 | 2.9 | 2.9 | 2.4 | 2.0 | 1.5 | 2.8 | 2.8 | 1.7 | 2.1 | 0.7 |
| bilstm-sr250-e80 | symmetric | sub | 1 | 17.0 | 14.6 | 11.9 | 13.8 | 13.2 | 15.1 | 13.9 | 15.0 | 14.0 | 12.7 |
| bilstm-sr250-e80 | symmetric | del | 1 | 2.5 | 4.0 | 6.4 | 3.1 | 3.8 | 4.5 | 5.0 | 3.4 | 3.8 | 5.2 |
| bilstm-sr250-e80 | symmetric | ins | 1 | 3.3 | 2.9 | 2.6 | 2.6 | 1.3 | 2.6 | 2.8 | 2.8 | 2.1 | 0.9 |
| bilstm-sr250-e80 | symmetric + boundary rule | sub | 1 | 16.7 | 14.6 | 11.9 | 13.8 | 13.2 | 15.1 | 13.9 | 15.0 | 14.0 | 12.7 |
| bilstm-sr250-e80 | symmetric + boundary rule | del | 1 | 2.7 | 4.0 | 6.4 | 3.1 | 3.8 | 4.5 | 5.0 | 3.4 | 3.8 | 5.2 |
| bilstm-sr250-e80 | symmetric + boundary rule | ins | 1 | 2.5 | 2.9 | 2.6 | 2.6 | 1.3 | 2.6 | 2.8 | 2.8 | 2.1 | 0.9 |
| bilstm-sr250-e80 | full session | sub | 1 | 17.2 | 14.2 | 13.0 | 14.2 | 14.9 | 15.8 | 15.7 | 15.9 | 15.7 | 12.7 |
| bilstm-sr250-e80 | full session | del | 1 | 2.2 | 4.4 | 4.6 | 3.5 | 5.3 | 3.8 | 4.1 | 3.0 | 4.2 | 5.0 |
| bilstm-sr250-e80 | full session | ins | 1 | 3.8 | 4.6 | 2.4 | 3.3 | 2.1 | 3.6 | 2.4 | 2.8 | 2.7 | 2.3 |
| cnn-rnn-e80 | windowed | sub | 1 | 12.3 | 14.8 | 12.6 | 10.9 | 12.6 | 15.1 | 14.4 | 14.8 | 13.6 | 11.1 |
| cnn-rnn-e80 | windowed | del | 1 | 3.6 | 3.8 | 3.7 | 5.0 | 3.6 | 6.6 | 4.1 | 3.6 | 4.6 | 18.2 |
| cnn-rnn-e80 | windowed | ins | 1 | 2.2 | 3.8 | 4.4 | 1.1 | 0.8 | 2.6 | 0.9 | 1.5 | 1.0 | 0.5 |
| cnn-rnn-e80 | symmetric | sub | 1 | 12.9 | 15.0 | 12.3 | 10.9 | 13.0 | 14.9 | 14.4 | 15.0 | 14.0 | 14.8 |
| cnn-rnn-e80 | symmetric | del | 1 | 2.2 | 3.5 | 3.7 | 3.7 | 3.6 | 6.2 | 3.9 | 3.9 | 4.8 | 5.9 |
| cnn-rnn-e80 | symmetric | ins | 1 | 2.0 | 3.5 | 4.6 | 1.1 | 1.3 | 2.6 | 0.9 | 1.5 | 1.7 | 0.9 |
| cnn-rnn-e80 | symmetric + boundary rule | sub | 1 | 12.9 | 15.0 | 12.3 | 10.9 | 13.0 | 14.9 | 14.4 | 15.0 | 14.0 | 14.8 |
| cnn-rnn-e80 | symmetric + boundary rule | del | 1 | 2.2 | 3.5 | 3.7 | 3.7 | 3.6 | 6.2 | 3.9 | 3.9 | 4.8 | 5.9 |
| cnn-rnn-e80 | symmetric + boundary rule | ins | 1 | 2.0 | 3.5 | 4.6 | 1.1 | 1.3 | 2.6 | 0.9 | 1.5 | 1.7 | 0.9 |
| cnn-rnn-e80 | full session | sub | 1 | 13.6 | 14.6 | 11.9 | 10.9 | 12.8 | 15.1 | 14.4 | 15.0 | 14.6 | 14.5 |
| cnn-rnn-e80 | full session | del | 1 | 1.8 | 3.8 | 3.5 | 3.1 | 3.2 | 5.5 | 2.6 | 2.8 | 3.1 | 4.3 |
| cnn-rnn-e80 | full session | ins | 1 | 2.0 | 3.5 | 4.6 | 1.5 | 1.3 | 3.0 | 1.1 | 1.9 | 1.9 | 1.8 |
| tds-e80 | windowed | sub | 2 | 15.2 | 15.4 | 12.9 | 13.0 | 14.0 | 15.4 | 12.5 | 15.7 | 14.4 | 14.3 |
| tds-e80 | windowed | del | 2 | 4.7 | 4.7 | 3.6 | 5.0 | 4.7 | 5.7 | 5.7 | 3.5 | 5.2 | 5.8 |
| tds-e80 | windowed | ins | 2 | 3.1 | 2.9 | 2.9 | 0.5 | 1.8 | 2.7 | 1.6 | 1.8 | 1.8 | 1.0 |
| tds-e80 | symmetric | sub | 2 | 15.2 | 15.4 | 12.9 | 13.0 | 14.0 | 15.4 | 12.5 | 15.7 | 14.4 | 14.3 |
| tds-e80 | symmetric | del | 2 | 4.7 | 4.7 | 3.6 | 5.0 | 4.7 | 5.7 | 5.7 | 3.5 | 5.2 | 5.8 |
| tds-e80 | symmetric | ins | 2 | 3.1 | 2.9 | 2.9 | 0.5 | 1.8 | 2.7 | 1.6 | 1.8 | 1.8 | 1.0 |
| tds-e80 | symmetric + boundary rule | sub | 2 | 15.2 | 15.4 | 12.9 | 13.0 | 14.0 | 15.4 | 12.5 | 15.7 | 14.4 | 14.3 |
| tds-e80 | symmetric + boundary rule | del | 2 | 4.7 | 4.7 | 3.6 | 5.0 | 4.7 | 5.7 | 5.7 | 3.5 | 5.2 | 5.8 |
| tds-e80 | symmetric + boundary rule | ins | 2 | 3.1 | 2.9 | 2.9 | 0.5 | 1.8 | 2.7 | 1.6 | 1.8 | 1.8 | 1.0 |
| tds-e80 | full session | sub | 2 | 15.2 | 15.4 | 12.9 | 13.0 | 14.0 | 15.4 | 12.5 | 15.7 | 14.4 | 14.3 |
| tds-e80 | full session | del | 2 | 4.7 | 4.7 | 3.6 | 5.0 | 4.7 | 5.7 | 5.7 | 3.5 | 5.2 | 5.8 |
| tds-e80 | full session | ins | 2 | 3.1 | 2.9 | 2.9 | 0.5 | 1.8 | 2.7 | 1.6 | 1.8 | 1.8 | 1.0 |
| tds-sr250-e80 | windowed | sub | 1 | 19.6 | 18.8 | 11.2 | 14.0 | 18.5 | 16.4 | 15.7 | 17.6 | 15.9 | 14.3 |
| tds-sr250-e80 | windowed | del | 1 | 4.5 | 5.2 | 6.8 | 3.7 | 4.6 | 5.1 | 6.8 | 6.2 | 4.8 | 6.8 |
| tds-sr250-e80 | windowed | ins | 1 | 3.8 | 3.1 | 3.7 | 2.0 | 1.7 | 2.3 | 2.6 | 2.8 | 2.1 | 1.1 |
| tds-sr250-e80 | symmetric | sub | 1 | 19.6 | 18.8 | 11.2 | 14.0 | 18.5 | 16.4 | 15.7 | 17.6 | 15.9 | 14.3 |
| tds-sr250-e80 | symmetric | del | 1 | 4.5 | 5.2 | 6.8 | 3.7 | 4.6 | 5.1 | 6.8 | 6.2 | 4.8 | 6.8 |
| tds-sr250-e80 | symmetric | ins | 1 | 3.8 | 3.1 | 3.7 | 2.0 | 1.7 | 2.3 | 2.6 | 2.8 | 2.1 | 1.1 |
| tds-sr250-e80 | symmetric + boundary rule | sub | 1 | 19.6 | 18.8 | 11.2 | 14.0 | 18.5 | 16.4 | 15.7 | 17.6 | 15.9 | 14.3 |
| tds-sr250-e80 | symmetric + boundary rule | del | 1 | 4.5 | 5.2 | 6.8 | 3.7 | 4.6 | 5.1 | 6.8 | 6.2 | 4.8 | 6.8 |
| tds-sr250-e80 | symmetric + boundary rule | ins | 1 | 3.8 | 3.1 | 3.7 | 2.0 | 1.7 | 2.3 | 2.6 | 2.8 | 2.1 | 1.1 |
| tds-sr250-e80 | full session | sub | 1 | 19.6 | 18.8 | 11.2 | 14.0 | 18.5 | 16.4 | 15.7 | 17.6 | 15.9 | 14.3 |
| tds-sr250-e80 | full session | del | 1 | 4.5 | 5.2 | 6.8 | 3.7 | 4.6 | 5.1 | 6.8 | 6.2 | 4.8 | 6.8 |
| tds-sr250-e80 | full session | ins | 1 | 3.8 | 3.1 | 3.7 | 2.0 | 1.7 | 2.3 | 2.6 | 2.8 | 2.1 | 1.1 |
| unilstm-e80 | windowed | sub | 2 | 17.2 | 15.3 | 14.6 | 13.2 | 16.5 | 15.5 | 15.3 | 16.7 | 16.5 | 14.1 |
| unilstm-e80 | windowed | del | 2 | 4.4 | 4.2 | 4.3 | 4.6 | 4.5 | 4.7 | 5.2 | 4.9 | 3.7 | 7.3 |
| unilstm-e80 | windowed | ins | 2 | 1.3 | 3.2 | 4.1 | 2.0 | 1.9 | 2.2 | 2.2 | 2.1 | 2.5 | 0.3 |
| unilstm-e80 | symmetric | sub | 2 | 17.2 | 15.3 | 14.6 | 13.2 | 16.5 | 15.5 | 15.3 | 16.7 | 16.5 | 14.1 |
| unilstm-e80 | symmetric | del | 2 | 4.4 | 4.2 | 4.3 | 4.6 | 4.5 | 4.7 | 5.2 | 4.9 | 3.7 | 7.3 |
| unilstm-e80 | symmetric | ins | 2 | 1.3 | 3.2 | 4.1 | 2.0 | 1.9 | 2.2 | 2.2 | 2.1 | 2.5 | 0.3 |
| unilstm-e80 | symmetric + boundary rule | sub | 2 | 17.2 | 15.3 | 14.6 | 13.2 | 16.5 | 15.5 | 15.3 | 16.7 | 16.5 | 14.1 |
| unilstm-e80 | symmetric + boundary rule | del | 2 | 4.4 | 4.2 | 4.3 | 4.6 | 4.5 | 4.7 | 5.2 | 4.9 | 3.7 | 7.3 |
| unilstm-e80 | symmetric + boundary rule | ins | 2 | 1.3 | 3.2 | 4.1 | 2.0 | 1.9 | 2.2 | 2.2 | 2.1 | 2.5 | 0.3 |
| unilstm-e80 | full session | sub | 2 | 16.5 | 15.4 | 13.1 | 12.9 | 16.7 | 15.7 | 15.1 | 16.1 | 15.9 | 14.3 |
| unilstm-e80 | full session | del | 2 | 5.9 | 4.2 | 5.1 | 5.3 | 4.0 | 4.8 | 5.1 | 4.3 | 4.4 | 6.4 |
| unilstm-e80 | full session | ins | 2 | 1.3 | 3.1 | 3.2 | 1.5 | 1.8 | 2.3 | 2.5 | 2.1 | 1.7 | 0.6 |
| xfmr-e80 | windowed | sub | 2 | 15.7 | 13.0 | 11.5 | 11.9 | 13.1 | 16.5 | 15.4 | 16.6 | 14.3 | 13.3 |
| xfmr-e80 | windowed | del | 2 | 8.3 | 8.0 | 7.0 | 7.7 | 6.8 | 9.0 | 6.6 | 7.6 | 9.5 | 13.3 |
| xfmr-e80 | windowed | ins | 2 | 5.8 | 2.6 | 3.9 | 4.3 | 3.0 | 3.5 | 2.7 | 2.1 | 2.9 | 1.2 |
| xfmr-e80 | symmetric | sub | 2 | 15.7 | 13.0 | 11.0 | 12.8 | 13.7 | 16.4 | 14.8 | 17.7 | 12.9 | 12.3 |
| xfmr-e80 | symmetric | del | 2 | 7.7 | 8.4 | 7.6 | 7.4 | 6.3 | 8.7 | 7.1 | 6.4 | 9.9 | 12.7 |
| xfmr-e80 | symmetric | ins | 2 | 5.1 | 2.6 | 3.5 | 3.3 | 2.5 | 2.9 | 2.5 | 2.3 | 2.9 | 2.2 |
| xfmr-e80 | symmetric + boundary rule | sub | 2 | 15.7 | 13.0 | 11.0 | 12.8 | 13.7 | 16.4 | 14.8 | 17.7 | 12.9 | 12.3 |
| xfmr-e80 | symmetric + boundary rule | del | 2 | 7.7 | 8.4 | 7.6 | 7.4 | 6.3 | 8.7 | 7.1 | 6.4 | 9.9 | 12.7 |
| xfmr-e80 | symmetric + boundary rule | ins | 2 | 5.1 | 2.6 | 3.5 | 3.3 | 2.5 | 2.9 | 2.5 | 2.3 | 2.9 | 2.2 |
| xfmr-lr3e-4-e80 | windowed | sub | 1 | 6.5 | 4.8 | 3.5 | 5.5 | 10.3 | 7.2 | 4.6 | 5.2 | 5.4 | 5.2 |
| xfmr-lr3e-4-e80 | windowed | del | 1 | 55.6 | 60.8 | 59.3 | 54.0 | 53.2 | 56.3 | 56.9 | 60.7 | 63.5 | 59.5 |
| xfmr-lr3e-4-e80 | windowed | ins | 1 | 0.0 | 0.0 | 0.2 | 0.0 | 0.6 | 0.2 | 0.0 | 0.4 | 0.4 | 0.0 |
| xfmr-lr3e-4-e80 | symmetric | sub | 1 | 7.1 | 5.0 | 3.5 | 6.6 | 8.8 | 7.0 | 3.9 | 6.7 | 6.7 | 6.4 |
| xfmr-lr3e-4-e80 | symmetric | del | 1 | 56.0 | 61.6 | 59.3 | 53.6 | 54.8 | 54.2 | 57.3 | 58.8 | 61.2 | 57.7 |
| xfmr-lr3e-4-e80 | symmetric | ins | 1 | 0.0 | 0.0 | 0.2 | 0.0 | 0.6 | 0.2 | 0.0 | 0.4 | 0.4 | 0.0 |
| xfmr-lr3e-4-e80 | symmetric + boundary rule | sub | 1 | 7.1 | 5.0 | 3.5 | 6.6 | 8.8 | 7.0 | 3.9 | 6.7 | 6.7 | 6.4 |
| xfmr-lr3e-4-e80 | symmetric + boundary rule | del | 1 | 56.0 | 61.6 | 59.3 | 53.6 | 54.8 | 54.2 | 57.3 | 58.8 | 61.2 | 57.7 |
| xfmr-lr3e-4-e80 | symmetric + boundary rule | ins | 1 | 0.0 | 0.0 | 0.2 | 0.0 | 0.6 | 0.2 | 0.0 | 0.4 | 0.4 | 0.0 |
