# Vibration Trend Classification and Onset Estimation

Entry for make.fun's "Vibration Trend Classification and Onset
Estimation" bounty ($20 in USDC).

`main.py` (Python 3.13, standard library only) reads one JSON line
`{"timestamps": [...], "values": [...]}` from
`MAKEFUN_INPUT_DIR/<id>.in` and writes one JSON line
`{"label": ..., "onset_time": ...}` to `MAKEFUN_OUTPUT_DIR/<id>.out`.

## Method

All analysis is in log10 amplitude, where the series' structure
lives:

1. **Floor split** — inactive-period readings form a tight low
   cluster separated from the active readings by a large gap in the
   sorted log values. A split is accepted only when the gap is wide
   and the low cluster is either interleaved in time with the active
   readings or sits at an extremely low absolute level, so a low
   pre-step baseline is not mistaken for floor readings.
2. **Glitch removal** — isolated readings far from their time
   neighbours are excluded from trend fitting (they still count as
   active readings for the brief's rules A and B).
3. **Insufficient-data rules** — A (fewer than 15 active readings),
   B (active span under 14 days), and the confirmation requirements
   (at least 6 active readings strictly before onset spanning 10
   days, at least 7 at/after onset spanning 14 days).
4. **Spike detection** on a 3-reading rolling median: an elevation
   that later returns at least halfway toward the baseline.
5. **Departure detection** by best-split search over sliding-window
   (10-day) medians, with onset from the sharpest 15-day transition
   walked back to where the series first left the baseline band.
6. **Rise vs step** — the level early in the settled period (15 days
   after onset, when a step's finite ramp is over) versus the level
   at the end: still climbing means `sustained_rise`, flat means
   `step_stable`.

Deterministic: no clock, no randomness, no network, no files
outside the input/output directories. Two runs on the same input
write identical bytes.

## Results

- Public dev examples (the kit's own scorer): **8/8 passed,
  score 100/100**.
- Held-out-style synthetic evaluation (300 fresh series per run,
  60 per label, generated to mimic the observed data: floor
  readings, glitches, daily/weekly cycles, gaps, end bursts):
  **269/300 and 268/300** on two seeds — sustained_rise 51–54/60,
  step_stable 50/60, spike_recovery 49–53/60, no_change 58–59/60,
  insufficient_data 56–57/60. Median onset error ~2–3 days.
- 30,000-reading series classifies in ~0.25 s (cap is 1.2 s).
