## Left- vs right-hand errors

Hand from the standard touch-typing assignment (left: `12345 qwert asdfg zxcvb; right: the rest of the main block, backspace, enter); the typist's actual fingering is not recorded. Mean ± sd over seeds, windowed decoding. Left wrist = left band, so this is also a per-band comparison.

| group | hand | target chars | sub+del % of target chars | insertions % of target chars |
|---|---|---|---|---|
| bigru-e80 | left | 2285 | 19.43 ± 1.24 | 1.79 ± 0.00 |
| bigru-e80 | right | 1849 | 19.93 ± 0.19 | 2.19 ± 0.04 |
| bigru-e80 | space | 493 | 7.00 ± 0.43 | 0.61 ± 0.29 |
| bilstm-e80 | left | 2285 | 19.75 ± 0.63 | 1.46 ± 0.33 |
| bilstm-e80 | right | 1849 | 20.01 ± 1.74 | 1.73 ± 0.20 |
| bilstm-e80 | space | 493 | 5.48 ± 1.66 | 0.88 ± 0.12 |
| bilstm-sr1000-e80 | left | 2285 | 16.89 | 1.40 |
| bilstm-sr1000-e80 | right | 1849 | 19.04 | 1.73 |
| bilstm-sr1000-e80 | space | 493 | 6.29 | 0.20 |
| bilstm-sr250-e80 | left | 2285 | 21.79 | 2.14 |
| bilstm-sr250-e80 | right | 1849 | 20.66 | 2.43 |
| bilstm-sr250-e80 | space | 493 | 7.91 | 1.42 |
| bilstm-sr500-e80 | left | 2285 | 19.47 | 1.44 |
| bilstm-sr500-e80 | right | 1849 | 18.28 | 1.95 |
| bilstm-sr500-e80 | space | 493 | 5.88 | 0.00 |
| cnn-rnn-e80 | left | 2285 | 19.85 ± 0.84 | 1.68 ± 0.09 |
| cnn-rnn-e80 | right | 1849 | 20.47 ± 0.19 | 2.30 ± 0.19 |
| cnn-rnn-e80 | space | 493 | 5.07 ± 0.00 | 0.41 ± 0.00 |
| tds-e80 | left | 2285 | 20.31 ± 0.72 | 1.87 ± 0.30 |
| tds-e80 | right | 1849 | 22.03 ± 0.57 | 2.51 ± 0.14 |
| tds-e80 | space | 493 | 3.52 ± 0.42 | 0.14 ± 0.12 |
| tds | left | 2285 | 23.46 | 1.75 |
| tds | right | 1849 | 24.39 | 2.22 |
| tds | space | 493 | 6.09 | 0.41 |
| tds-sr1000-e80 | left | 2285 | 20.04 | 1.40 |
| tds-sr1000-e80 | right | 1849 | 21.69 | 1.89 |
| tds-sr1000-e80 | space | 493 | 3.04 | 0.61 |
| tds-sr250-e80 | left | 2285 | 23.59 | 2.54 |
| tds-sr250-e80 | right | 1849 | 23.47 | 2.92 |
| tds-sr250-e80 | space | 493 | 6.09 | 1.01 |
| tds-sr500-e80 | left | 2285 | 20.83 | 1.71 |
| tds-sr500-e80 | right | 1849 | 23.63 | 1.95 |
| tds-sr500-e80 | space | 493 | 4.87 | 0.00 |
| unilstm-e80 | left | 2285 | 21.49 ± 0.12 | 2.10 ± 0.19 |
| unilstm-e80 | right | 1849 | 22.15 ± 0.73 | 2.73 ± 0.04 |
| unilstm-e80 | space | 493 | 7.51 ± 0.86 | 0.71 ± 0.14 |
| xfmr-e80 | left | 2285 | 23.40 ± 0.49 | 3.03 ± 0.26 |
| xfmr-e80 | right | 1849 | 25.58 ± 1.25 | 3.06 ± 0.50 |
| xfmr-e80 | space | 493 | 7.98 ± 1.88 | 2.23 ± 1.13 |
| xfmr-lr3e-4-e80 | left | 2285 | 61.01 | 0.26 |
| xfmr-lr3e-4-e80 | right | 1849 | 76.42 | 0.05 |
| xfmr-lr3e-4-e80 | space | 493 | 29.61 | 0.41 |
