# Buffered spatial cross-validation

Each number is a mean absolute error in metres. Each tile counts once per geometry.

| Test columns | Gap | Harmonic | Network | Network wins |
|---|---|---:|---:|---:|
| 0–1 | holes | 28.02 | 20.11 | 19/20 |
| 0–1 | strips | 38.90 | 29.59 | 19/20 |
| 2–3 | holes | 30.82 | 23.83 | 19/20 |
| 2–3 | strips | 43.15 | 34.97 | 19/20 |
| 4–5 | holes | 32.45 | 23.77 | 20/20 |
| 4–5 | strips | 43.07 | 34.18 | 20/20 |
| 6–7 | holes | 26.60 | 22.07 | 19/20 |
| 6–7 | strips | 33.04 | 27.25 | 19/20 |
| 8–9 | holes | 20.90 | 18.93 | 14/20 |
| 8–9 | strips | 25.92 | 22.88 | 18/20 |
| 10–11 | holes | 18.06 | 18.87 | 5/20 |
| 10–11 | strips | 23.02 | 20.30 | 14/20 |
| All | holes | 26.14 | 21.26 | 96/120 |
| All | strips | 34.52 | 28.20 | 109/120 |

## Largest regressions

- Holes at row 0, column 11 had harmonic MAE 23.96 m and network MAE 28.26 m.
- Strips at row 9, column 3 had harmonic MAE 33.21 m and network MAE 38.58 m.
