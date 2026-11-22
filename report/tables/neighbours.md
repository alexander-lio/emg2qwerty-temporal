## Substitutions between neighbouring QWERTY keys

Pooled over seeds. '% adjacent if random': expected share if the wrong key were drawn uniformly from the other 46 main-block keys, given the observed target keys. Space, backspace, enter and shift are not on the main block grid.

| group | substitutions | both on main block | % adjacent | % adjacent if random | % same key, other case |
|---|---|---|---|---|---|
| bigru-e80 | 1134 | 1085 | 80.09 | 11.98 | 0.00 |
| bilstm-e80 | 1678 | 1616 | 80.38 | 12.06 | 0.00 |
| bilstm-sr1000-e80 | 506 | 488 | 83.81 | 12.04 | 0.00 |
| bilstm-sr250-e80 | 659 | 625 | 77.12 | 11.95 | 0.00 |
| bilstm-sr500-e80 | 579 | 553 | 80.65 | 12.06 | 0.00 |
| cnn-rnn-e80 | 1226 | 1178 | 82.26 | 12.02 | 0.00 |
| tds-e80 | 1995 | 1925 | 81.56 | 12.06 | 0.00 |
| tds | 704 | 679 | 80.56 | 12.18 | 0.00 |
| tds-sr1000-e80 | 632 | 606 | 81.35 | 12.04 | 0.00 |
| tds-sr250-e80 | 751 | 715 | 75.80 | 12.05 | 0.00 |
| tds-sr500-e80 | 649 | 619 | 80.61 | 12.13 | 0.00 |
| unilstm-e80 | 1435 | 1376 | 80.52 | 12.10 | 0.00 |
| xfmr-e80 | 1955 | 1815 | 78.24 | 12.04 | 0.00 |
| xfmr-lr3e-4-e80 | 270 | 216 | 40.74 | 11.97 | 0.00 |
