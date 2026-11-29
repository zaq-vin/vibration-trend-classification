"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from
MAKEFUN_INPUT_DIR/<id>.in (default /input) and writes one JSON line
{"label": ..., "onset_time": ...} to MAKEFUN_OUTPUT_DIR/<id>.out.

Method (all in log10 amplitude, where the series' structure lives):
  1. Split off the low "floor" cluster (inactive-period readings) when a
     large gap separates it from the active readings.
  2. Drop isolated glitches (single readings far from their neighbours).
  3. Apply the brief's insufficient-data rules A (too few active
     readings), B (active span too short) and C / confirmation
     (a departure with too little post-onset evidence).
  4. Track the active level in sliding windows, find the first
     significant departure from the early baseline, and classify the
     post-departure shape: still rising -> sustained_rise, flat at a
     new level -> step_stable, back toward the baseline -> spike_recovery,
     no departure -> no_change.

Standard library only. Deterministic: no clock, no randomness, no
network, no files outside the input/output directories.
"""

import json
import math
import os
import sys


LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def quantile(xs, q):
    s = sorted(xs)
    if not s:
        return 0.0
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def mad_sigma(xs):
    """Robust sigma from median absolute deviation."""
    if len(xs) < 3:
        return 0.1
    med = median(xs)
    return 1.4826 * median([abs(x - med) for x in xs])


def floor_split(y):
    """Return a boolean mask of active readings.

    The low floor cluster (inactive-period readings) is separated from
    the active readings by a large gap in the sorted log values.  A
    split is accepted only when the gap is wide and the lower cluster
    is either interleaved in time with the upper cluster (it keeps
    appearing after active readings begin) or sits at a very low
    absolute level, so that a low pre-step baseline is not mistaken
    for floor readings.
    """
    n = len(y)
    active = [True] * n
    if n < 6:
        return active
    order = sorted(range(n), key=lambda i: y[i])
    ys = [y[i] for i in order]
    med = median(y)
    best_gap = 0.0
    best_k = -1
    for k in range(len(ys) - 1):
        if ys[k] >= med:
            break
        gap = ys[k + 1] - ys[k]
        if gap > best_gap:
            best_gap = gap
            best_k = k
    if best_k < 0 or best_gap < 0.15:
        return active
    lower = order[:best_k + 1]
    upper = order[best_k + 1:]
    if len(lower) < 3 or len(upper) < 3:
        return active
    if len(lower) > 0.6 * n:
        return active
    if median([y[i] for i in lower]) > median([y[i] for i in upper]) - 0.5:
        return active
    # Interleaving: does any lower reading occur after the first
    # upper reading in time?  (indices are in time order.)
    first_upper_time = min(upper)
    interleaved = any(i > first_upper_time for i in lower)
    # A purely leading low cluster is floor only when it sits at an
    # extremely low absolute level; otherwise it may be a low
    # pre-step baseline.
    very_low = median([y[i] for i in lower]) < -1.3
    if not (interleaved or very_low):
        return active
    low_set = set(lower)
    return [i not in low_set for i in range(n)]


def glitch_mask(t, y, active):
    """Mark isolated readings far from their time neighbours.

    A reading is a glitch when it deviates strongly from the median
    of the nearby active readings while those neighbours agree with
    each other.  Glitches still count as active readings for the
    brief's rules A and B; they are only excluded from trend fitting.
    """
    n = len(t)
    keep = [True] * n
    idx = [i for i in range(n) if active[i]]
    if len(idx) < 5:
        return keep
    # robust noise scale from successive differences of active readings
    diffs = []
    for a, b in zip(idx, idx[1:]):
        if 0.0 < t[b] - t[a] <= 2.0:
            diffs.append(abs(y[b] - y[a]))
    sigma = mad_sigma(diffs) / 1.4142 if diffs else 0.1
    if sigma < 0.02:
        sigma = 0.02
    if sigma > 0.25:
        sigma = 0.25
    thr = max(0.45, 6.0 * sigma)
    for pos, i in enumerate(idx):
        lo = max(0, pos - 4)
        hi = min(len(idx), pos + 5)
        neigh = [y[idx[j]] for j in range(lo, hi) if idx[j] != i]
        if len(neigh) < 3:
            continue
        med = median(neigh)
        spread = mad_sigma(neigh)
        if abs(y[i] - med) > thr and spread < 0.5 * abs(y[i] - med):
            keep[i] = False
    return keep


def window_levels(t, y, use, width=10.0, step=2.0):
    """Sliding-window robust levels.

    Returns (centres, levels, counts): the median of `y` over active,
    non-glitch readings in each window.  Windows with fewer than 3
    readings are skipped.  Uses bisect on the sorted times, so a
    30,000-reading series stays fast.
    """
    import bisect
    if not t:
        return [], [], []
    idx = [i for i in range(len(t)) if use[i]]
    tt = [t[i] for i in idx]
    yy = [y[i] for i in idx]
    t0, t1 = t[0], t[-1]
    centres, levels, counts = [], [], []
    start = t0
    while start < t1:
        end = start + width
        a = bisect.bisect_left(tt, start)
        b = bisect.bisect_left(tt, end)
        if b - a >= 3:
            centres.append(0.5 * (start + end))
            levels.append(median(yy[a:b]))
            counts.append(b - a)
        start += step
    return centres, levels, counts


def _seg_mean(levels, counts, j0, j1):
    """Count-weighted mean of window levels[j0:j1]."""
    wsum = 0.0
    csum = 0
    for j in range(j0, j1):
        wsum += levels[j] * counts[j]
        csum += counts[j]
    if csum == 0:
        return 0.0
    return wsum / csum


def _best_split(levels, counts):
    """Best single split of the window levels by mean difference.

    Returns (split_index, difference, score, se) or None.  A split
    needs at least 3 windows on each side.
    """
    m = len(levels)
    best = None
    for j in range(3, m - 2):
        pre = _seg_mean(levels, counts, 0, j)
        post = _seg_mean(levels, counts, j, m)
        d = post - pre
        var = 0.0
        cnt = 0
        for k in range(m):
            mu = pre if k < j else post
            var += (levels[k] - mu) ** 2
            cnt += 1
        sd = math.sqrt(var / max(1, cnt - 2))
        # Overlapping windows are correlated; use an effective count.
        neff = max(1.0, min(j, m - j) / 5.0)
        se = sd * math.sqrt(2.0 / neff)
        score = abs(d) / max(se, 1e-6)
        if best is None or score > best[2]:
            best = (j, d, score, se)
    return best


def _rolling_median(t, y, use, k=3):
    """Rolling median over k consecutive usable readings.

    Returns (times, values) at the middle reading of each window.
    Smoothing kills daily cycles and single-reading noise while
    keeping genuine multi-day departures.
    """
    idx = [i for i in range(len(t)) if use[i]]
    st, sy = [], []
    for p in range(len(idx) - k + 1):
        grp = idx[p:p + k]
        st.append(t[grp[k // 2]])
        sy.append(median([y[i] for i in grp]))
    return st, sy


def _onset_smoothed(st, sy, base, thr, direction=1.0):
    """First smoothed point that leaves the baseline band and stays
    out for the next two points.  Returns its time, or None."""
    band = base + direction * 0.5 * thr
    for p in range(len(st) - 2):
        if direction > 0:
            out = sy[p] > band and sy[p + 1] > band and sy[p + 2] > band
        else:
            out = sy[p] < band and sy[p + 1] < band and sy[p + 2] < band
        if out:
            return st[p]
    return None


def _onset_from_transition(t, y, use, base, thr, lo_t, hi_t):
    """Locate the sharpest level transition in [lo_t, hi_t], then
    walk back to where the series first left the baseline band.

    Returns an onset time, or None.
    """
    uidx = [i for i in range(len(t)) if use[i]]
    if not uidx:
        return None
    import bisect
    ut = [t[i] for i in uidx]
    uy = [y[i] for i in uidx]
    best_tau = None
    best_d = 0.0
    cands = [t[i] for i in uidx if lo_t <= t[i] <= hi_t]
    if not cands:
        return None
    # Cap the candidate count: a dense series needs only a coarse
    # scan here; the walk-back below refines the onset.
    if len(cands) > 150:
        step_c = len(cands) / 150.0
        cands = [cands[int(k * step_c)] for k in range(150)]
    for tau in cands:
        a0 = bisect.bisect_left(ut, tau - 15.0)
        a1 = bisect.bisect_left(ut, tau)
        b1 = bisect.bisect_left(ut, tau + 15.0)
        pre = uy[a0:a1]
        post = uy[a1:b1]
        if len(pre) < 3 or len(post) < 3:
            continue
        d = median(post) - median(pre)
        if abs(d) > abs(best_d):
            best_d = d
            best_tau = tau
    if best_tau is None:
        return None
    direction = 1.0 if best_d > 0 else -1.0
    band = base + direction * 0.5 * thr
    last_in = None
    first_out = None
    for i in uidx:
        if t[i] > best_tau:
            break
        if direction > 0:
            out = y[i] > band
        else:
            out = y[i] < band
        if out:
            if first_out is None:
                first_out = t[i]
        else:
            last_in = t[i]
            first_out = None
    if last_in is not None and first_out is not None:
        return 0.5 * (last_in + first_out)
    if first_out is not None:
        return first_out
    return best_tau


def _kink_onset(centres, levels, counts, base):
    """Onset as the kink of a flat-then-linear fit to the binned
    levels: the baseline is flat until tau, then rises linearly.
    Scans candidate taus and picks the one minimising the weighted
    squared residuals.  Recovers the start of a slow rise, where a
    band-crossing estimator is always late because the signal is
    below the noise for days after the true onset.
    Returns (tau, post_slope) or (None, 0.0).
    """
    m = len(centres)
    if m < 5:
        return None, 0.0
    best = None
    for j in range(2, m - 2):
        tau = centres[j]
        pre = [(centres[k], levels[k], counts[k]) for k in range(j)]
        post = [(centres[k], levels[k], counts[k])
                for k in range(j, m)]
        if len(pre) < 2 or len(post) < 2:
            continue
        # Pre level: count-weighted mean of pre bins.
        wpre = sum(c for _, _, c in pre)
        pre_level = sum(l * c for _, l, c in pre) / wpre
        # Post line y = a + b (x - tau), weighted least squares.
        wpost = sum(c for _, _, c in post)
        mx = sum(x * c for x, _, c in post) / wpost
        my = sum(l * c for _, l, c in post) / wpost
        sxx = sum(c * (x - mx) ** 2 for x, _, c in post)
        if sxx <= 0:
            continue
        b = sum(c * (x - mx) * (l - my) for x, l, c in post) / sxx
        a = my - b * (mx - tau)
        sse = 0.0
        for x, l, c in pre:
            sse += c * (l - pre_level) ** 2
        for x, l, c in post:
            sse += c * (l - (a + b * (x - tau))) ** 2
        # A step (flat post) fits with b near 0; a rise with b > 0.
        # Prefer the fit with the smallest residuals.
        if best is None or sse < best[0]:
            best = (sse, tau, b)
    if best is None:
        return None, 0.0
    return best[1], best[2]


def classify(t, y):
    n = len(t)
    if n == 0:
        return "insufficient_data", None
    active = floor_split(y)
    act_idx = [i for i in range(n) if active[i]]
    # Rule A: fewer than 15 active readings.
    if len(act_idx) < 15:
        return "insufficient_data", None
    # Rule B: active span under 14 days.
    if t[act_idx[-1]] - t[act_idx[0]] < 14.0:
        return "insufficient_data", None
    keep = glitch_mask(t, y, active)
    use = [active[i] and keep[i] for i in range(n)]
    if sum(use) < 15:
        return "insufficient_data", None

    span = t[-1] - t[0]
    # Keep the window count bounded so very long series stay
    # inside the 1.2 s cap: width grows with the span.
    if span >= 40.0:
        width = max(10.0, span / 60.0)
    else:
        width = max(4.0, span / 4.0)
    step = max(1.0, width / 5.0)
    centres, levels, counts = window_levels(t, y, use, width=width,
                                            step=step)
    if len(levels) < 3:
        return "no_change", None

    # Baseline and noise scale from the window levels themselves:
    # window medians average out daily cycles and single glitches,
    # so their scatter is the right scale for a level departure.
    k0 = max(1, len(levels) // 3)
    base = median(levels[:k0])
    base_sig = mad_sigma(levels[:k0]) if k0 >= 3 else 0.03
    if base_sig < 0.01:
        base_sig = 0.01
    # Cap the threshold: a genuinely noisy early stretch must not
    # make every real departure invisible.
    thr = max(0.06, min(0.15, 3.0 * base_sig))

    st, sy = _rolling_median(t, y, use, k=3)

    def confirm(onset):
        """The brief's confirmation requirements for a change,
        with a day of slack for onset-estimation error (the
        generator excludes ambiguous cases)."""
        pre = [i for i in act_idx if t[i] < onset]
        post = [i for i in act_idx if t[i] >= onset]
        if len(pre) < 6 or len(post) < 7:
            return False
        if t[pre[-1]] - t[pre[0]] < 9.0:
            return False
        if t[post[-1]] - t[post[0]] < 13.0:
            return False
        return True

    # --- Spike first, on the smoothed series: an elevation that
    # later returns at least halfway toward the baseline.  The
    # smoothed series (3-reading rolling median) sees short spikes
    # that 10-day window medians dilute, and the return is measured
    # after the peak, never before it.
    if len(st) >= 5:
        t20 = t[0] + 0.2 * span
        cand = [(s, tt) for s, tt in zip(sy, st) if tt >= t20]
        if cand:
            peak_s, peak_t = max(cand)
            if peak_s - base > max(0.15, 1.5 * thr):
                after = [s for s, tt in zip(sy, st) if tt > peak_t + 3.0]
                if after:
                    end_s = median(after[-max(1, len(after) // 2):])
                    if end_s - base < 0.5 * (peak_s - base):
                        # Elevation duration: the contiguous run of
                        # smoothed points above half the peak height
                        # that contains the peak.
                        hi = base + 0.5 * (peak_s - base)
                        pk = st.index(peak_t)
                        lo = pk
                        while lo > 0 and sy[lo - 1] > hi:
                            lo -= 1
                        hi_i = pk
                        while hi_i < len(sy) - 1 and sy[hi_i + 1] > hi:
                            hi_i += 1
                        dur = st[hi_i] - st[lo]
                        if dur >= 2.5 and hi_i - lo + 1 >= 3:
                            onset = _onset_from_transition(
                                t, y, use, base, thr,
                                peak_t - 15.0, peak_t + 5.0)
                            if onset is None:
                                onset = _onset_smoothed(st, sy, base, thr, 1.0)
                            if onset is not None:
                                if confirm(onset):
                                    return "spike_recovery", onset
                                return "insufficient_data", None

    # --- General departure: best split of the window levels.
    split = _best_split(levels, counts)
    if split is None:
        return "no_change", None
    j, d, score, se = split
    if abs(d) <= max(0.06, 3.0 * se) or d < 0:
        # No significant upward departure.
        return "no_change", None

    onset = _onset_from_transition(
        t, y, use, base, thr,
        centres[max(0, j - 8)] - width,
        centres[min(len(levels) - 1, j + 8)] + width)
    if onset is None:
        onset, _slope = _kink_onset(centres, levels, counts, base)
    if onset is None:
        onset = centres[j]
    if not confirm(onset):
        return "insufficient_data", None

    # --- Rise vs step: compare the level early in the settled
    # period (15 days after onset, when a step's finite ramp is
    # over) with the level at the end.  A rise is still climbing
    # then; a step is flat.  (A slope over the last days alone is
    # fooled by the dense end burst, whose windows all sit at the
    # final level, and by a gap before it.)
    end_level = median(levels[-5:])
    if abs(end_level - base) <= thr:
        # The level is back at the baseline by the end: a transient
        # or a spike too weak for the spike check, not a step.
        return "no_change", None
    settled = [(c, lv) for c, lv in zip(centres, levels)
               if c >= onset + 15.0]
    if len(settled) >= 4:
        first = median([lv for _, lv in settled[:3]])
        last = median([lv for _, lv in settled[-3:]])
        if last - first > max(0.08, 2.0 * base_sig):
            return "sustained_rise", onset
    elif len(settled) >= 2:
        first = settled[0][1]
        last = settled[-1][1]
        if last - first > max(0.08, 2.0 * base_sig):
            return "sustained_rise", onset
    return "step_stable", onset


def solve_one(inp_path, out_path):
    with open(inp_path, "r", encoding="utf-8") as f:
        data = json.loads(f.read())
    t = [float(x) for x in data["timestamps"]]
    v = [float(x) for x in data["values"]]
    pairs = sorted(zip(t, v))
    t = [p[0] for p in pairs]
    v = [p[1] for p in pairs]
    y = [math.log10(x) if x > 0 else -9.0 for x in v]
    label, onset = classify(t, y)
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None:
            onset = t[len(t) // 2]
        onset = min(max(onset, t[0]), t[-1])
        onset = round(float(onset), 4)
    else:
        onset = None
    out = {"label": label, "onset_time": onset}
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        solve_one(os.path.join(in_dir, name),
                  os.path.join(out_dir, stem + ".out"))


if __name__ == "__main__":
    main()
