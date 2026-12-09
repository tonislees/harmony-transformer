# Baseline v0 results (Bach chorales, 2026-12-09)

All numbers measured on branch `baseline-v0`, CPU, seed 0.

- Data: 433 chorales bundled with music21 -> 56 not 4/4, 33 with more than 4 parts -> 344 kept
  (76 cut at a bar line to fit 255 notes; 250 start with a pickup bar) -> 312 train / 32 held out.
- Model: SHM scaffold, 877,769 parameters, 120 epochs (about 28 min on 2 CPUs).
  Held-out loss was still falling at epoch 120 (3.75 bits/note) while train loss reached 2.78: overfitting is starting.
- Floors: unigram and Markov counting models with no transformer (`src/shm/floor.py`).
- 100 generated pieces per model; real = the 32 held-out chorales.

| Metric | Floor: unigram | Floor: Markov | SHM v0 | Real (held-out) |
|---|---|---|---|---|
| bits/note (held-out, lower = better) | 15.32 | 8.13 | 3.75 | – |
| opens (written and read back) | 1.00 | 1.00 | 1.00 | 1.00 |
| exact round trip | 0.51 | 0.34 | 0.71 | 1.00 |
| order errors | 0.48 | 0.06 | 0.02 | 0.00 |
| notes/piece | 140 | 148 | 175 | 218 |
| pitch-class entropy | 3.21 | 3.29 | 3.09 | 3.01 |
| scale consistency | 0.80 | 0.79 | 0.89 | 0.93 |
| polyphony | 2.47 | 4.37 | 4.05 | 3.92 |
| empty-beat rate | 0.25 | 0.25 | 0.25 | 0.05 |
| copied 8-grams | 0.00 | 0.00 | 0.00 | 0.07 |

For the musical metrics, closer to Real is better. SHM v0 is closer to Real than both floors on
pitch-class entropy, scale consistency, polyphony and order errors. Not yet improved: empty-beat rate
(0.25 vs 0.05) and exact round trip (overlapping notes inside one part). Held-out chorales share 7%
of their 8-note runs with training chorales because Bach reused melodies across chorales.

Known limits: "opens" uses music21, not MuseScore. Chorales are one style and four voices; PDMX is next.

![piano rolls](baseline_v0_piano_rolls.png)
