#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one irregularly sampled vibration series (timestamps in elapsed days,
values positive amplitudes) and writes one JSON line: {"label": ..., "onset_time": ...}.

How it works, in the order the rules ask for:
  1. Split the low "floor" readings logged during inactive periods from the
     active readings (the largest gap in log values, accepted only when the
     low side is interleaved with the active readings or is very low in
     absolute terms, so a genuine low plateau is never mistaken for floor).
  2. Rules A and B: fewer than 15 active readings, or an active span under
     14 days, is insufficient_data, whatever the shape.
  3. Drop isolated transient glitches: a reading far from the medians of
     both its neighbours while those medians agree with each other.
  4. Look for a spike: a multi-reading, multi-day elevation in the rolling
     median that then recovers to the earlier baseline for a sustained
     stretch. Onset is where the elevation first departs the baseline.
  5. Otherwise fit two straight lines (one breakpoint) to the log values
     by least squares, with prefix sums so the scan is linear in the number
     of readings. The breakpoint needs at least 6 readings spanning 10 days
     before it and 7 spanning 14 days after it. From the two segments'
     levels: a level that stays up is a step, a level that keeps climbing
     to the end is a sustained rise.
  6. Failing all of that, look for rule C: a clear upward departure only at
     the very end, 2 to 5 elevated readings, too short to confirm.
  7. Otherwise the baseline is unchanged.

Everything is deterministic: no randomness, no wall-clock use, and the
output is written as one JSON line.
"""

import json
import math
import os

LOG = math.log


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return s[n // 2]
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def split_floor(ts, vs):
    """Indices of the active readings, floor readings removed.

    The floor is a tight cluster of very low readings logged while the
    sensor is inactive. In log space it sits far below the active values,
    so the largest gap between consecutive sorted log values marks it --
    but a genuine step, spike or glitch also leaves a large gap, so the
    split is accepted only when the low side really looks like a floor:
    very low in absolute terms (below 0.2, where no baseline in the
    examples sits), or a small minority interleaved with the active
    readings at less than a tenth of their level. A low side that holds
    most of the readings is the baseline itself, not a floor.
    """
    n = len(vs)
    order = sorted(range(n), key=lambda i: LOG(vs[i]))
    logs = [LOG(vs[i]) for i in order]
    best_gap = 0.0
    best_k = -1
    for k in range(n - 1):
        gap = logs[k + 1] - logs[k]
        if gap > best_gap:
            best_gap = gap
            best_k = k
    if best_k < 0 or best_gap < 0.30:
        return list(range(n))
    low_idx = order[: best_k + 1]
    high_idx = order[best_k + 1:]
    if len(low_idx) > 0.7 * n:
        return list(range(n))
    low_max = max(vs[i] for i in low_idx)
    high_med = median([vs[i] for i in high_idx])
    if low_max >= 0.5 * high_med:
        return list(range(n))
    low_times = [ts[i] for i in low_idx]
    high_times = [ts[i] for i in high_idx]
    span = ts[-1] - ts[0]
    interleaved = max(low_times) > min(high_times) + 0.25 * span
    very_low = low_max < 0.2 and best_gap > 0.35
    tiny_relative = interleaved and low_max < 0.1 * high_med and best_gap > 0.7
    if not (very_low or tiny_relative):
        return list(range(n))
    keep = set(high_idx)
    return [i for i in range(n) if i in keep]


def drop_glitches(ts, ys):
    """Drop isolated transient readings, keep genuine level shifts.

    A reading is a glitch when it sits far from the median of the readings
    before it and far from the median of the readings after it, while those
    two medians agree: the value jumps away and comes straight back. The
    first reading of a genuine step fails the last test, because the median
    after it is the new level, so steps survive.
    """
    n = len(ys)
    if n < 7:
        return list(range(n))
    keep = []
    for i in range(n):
        before = ys[max(0, i - 3):i]
        after = ys[i + 1:i + 4]
        if len(before) >= 2 and len(after) >= 2:
            mb = median(before)
            ma = median(after)
            if abs(ys[i] - mb) > 0.7 and abs(ys[i] - ma) > 0.7 and abs(ma - mb) < 0.35:
                continue
        keep.append(i)
    return keep


def rolling_median(ys, w=5):
    half = w // 2
    out = []
    n = len(ys)
    for i in range(n):
        out.append(median(ys[max(0, i - half):min(n, i + half + 1)]))
    return out


def find_spike(ts, ys):
    """A spike: elevation then recovery. Returns (onset, ok).

    The rolling median smooths daily cycles and single glitches. The
    baseline is the lower fifth of the smoothed values; the peak must sit
    at least 0.3 log units above it, the elevation must cover at least 4
    readings over at least 2 days, and afterwards the smoothed series must
    come back most of the way toward the baseline -- within 45% of the
    elevation -- for at least 7 readings spanning at least 5 days. Onset
    is the midpoint between the last reading at baseline and the first
    elevated reading.
    """
    n = len(ys)
    if n < 15:
        return None
    s = rolling_median(ys)
    ordered = sorted(s)
    base = ordered[int(0.2 * (n - 1))]
    peak = max(s)
    if peak - base < 0.30:
        return None
    peak_i = s.index(peak)
    # The elevation: the stretch around the peak above base + half the rise.
    mid = base + 0.5 * (peak - base)
    lo = peak_i
    while lo > 0 and s[lo - 1] > mid:
        lo -= 1
    hi = peak_i
    while hi < n - 1 and s[hi + 1] > mid:
        hi += 1
    if hi - lo + 1 < 4 or ts[hi] - ts[lo] < 2.0:
        return None
    # Recovery: a sustained stretch back most of the way to the baseline
    # after the peak. The post-onset group as a whole must still span 14
    # days (checked below); the recovered stretch itself only has to show
    # the level came back down and stayed there.
    rec_thr = base + 0.45 * (peak - base)
    rec = None
    i = hi + 1
    while i < n:
        if s[i] < rec_thr:
            j = i
            while j < n and s[j] < rec_thr:
                j += 1
            if j - i >= 7 and ts[j - 1] - ts[i] >= 5.0:
                rec = (i, j)
                break
            i = j
        else:
            i += 1
    if rec is None:
        return None
    # Onset: walk back from the elevation stretch while the raw readings
    # stay clearly above the baseline (above the midpoint between baseline
    # and peak, so ordinary baseline noise cannot extend the walk). The
    # onset is the midpoint between the last baseline reading and the
    # first elevated one.
    thr = mid
    first = lo
    while first > 0 and ys[first - 1] > thr:
        first -= 1
    if first < 6 or ts[first - 1] - ts[0] < 10.0:
        return None
    # The post-onset group (elevation plus recovery) must span 14 days.
    if ts[rec[1] - 1] - ts[first] < 14.0:
        return None
    onset = 0.5 * (ts[first - 1] + ts[first])
    return onset


def two_line_fit(ts, ys):
    """Best single breakpoint, least squares on (t, y), linear scan.

    Times are centred on the first reading for numerical stability.
    Returns (split_index, sse_two, sse_one) or None when no split meets
    the confirmation counts and spans.
    """
    n = len(ys)
    if n < 13:
        return None
    t0 = ts[0]
    t = [x - t0 for x in ts]
    # Prefix sums: count, t, t^2, y, t*y.
    pc = [0.0] * (n + 1)
    pt = [0.0] * (n + 1)
    pt2 = [0.0] * (n + 1)
    py = [0.0] * (n + 1)
    pty = [0.0] * (n + 1)
    for i in range(n):
        pc[i + 1] = pc[i] + 1.0
        pt[i + 1] = pt[i] + t[i]
        pt2[i + 1] = pt2[i] + t[i] * t[i]
        py[i + 1] = py[i] + ys[i]
        pty[i + 1] = pty[i] + t[i] * ys[i]

    # y^2 prefix sums for the closed-form SSE.
    py2 = [0.0] * (n + 1)
    for i in range(n):
        py2[i + 1] = py2[i] + ys[i] * ys[i]

    def seg_sse2(a, b):
        cnt = pc[b] - pc[a]
        if cnt < 2:
            return 0.0
        st = pt[b] - pt[a]
        st2 = pt2[b] - pt2[a]
        sy = py[b] - py[a]
        sty = pty[b] - pty[a]
        syy = py2[b] - py2[a]
        det = cnt * st2 - st * st
        if abs(det) < 1e-12:
            mean = sy / cnt
            return syy - cnt * mean * mean
        beta = (cnt * sty - st * sy) / det
        alpha = (sy - beta * st) / cnt
        sse = syy - alpha * sy - beta * sty
        return sse if sse > 0.0 else 0.0

    sse_one = seg_sse2(0, n)
    best = None
    for k in range(6, n - 6):
        if ts[k - 1] - ts[0] < 10.0:
            continue
        if ts[n - 1] - ts[k] < 14.0:
            continue
        total = seg_sse2(0, k) + seg_sse2(k, n)
        if best is None or total < best[1]:
            best = (k, total)
    if best is None:
        return None
    return (best[0], best[1], sse_one)


def step_onset(ts, ys, k0):
    """Onset of a step: where the level jumps sharpest.

    The least-squares breakpoint can sit days before a step when the
    baseline drifts, because a rising post line absorbs the drift and the
    step together. The sharpest local jump -- the biggest difference
    between the medians of the 12 readings after and the 12 before a
    split -- marks the step itself. Searched within 25 readings of the
    fitted breakpoint, which is already in the right neighbourhood.
    """
    n = len(ys)
    scored = []
    for k in range(max(6, k0 - 25), min(n - 6, k0 + 25) + 1):
        if ts[k - 1] - ts[0] < 10.0 or ts[n - 1] - ts[k] < 14.0:
            continue
        pre = median(ys[max(0, k - 12):k])
        post = median(ys[k:min(n, k + 12)])
        scored.append((k, post - pre))
    if not scored:
        return 0.5 * (ts[k0 - 1] + ts[k0])
    best_lc = max(lc for _, lc in scored)
    # Every split with (nearly) the sharpest jump is the same step -- across
    # an inactive gap they all are -- so take the one nearest the fitted
    # breakpoint, which sits inside the gap, not the earliest tie.
    tied = [k for k, lc in scored if lc >= best_lc - 0.02]
    best_k = min(tied, key=lambda k: abs(k - k0))
    return 0.5 * (ts[best_k - 1] + ts[best_k])


def refine_onset(ts, ys, k):
    """Pull a fitted breakpoint back to where the departure begins.

    The least-squares breakpoint lands where the two lines fit best, which
    for a slow or slowing rise is well after the change really started,
    because the readings before the breakpoint already contain risen
    values. So the baseline is re-estimated from the readings before the
    current onset estimate, and the smoothed series is walked back again
    to where it last sat within 0.15 log units of that baseline; the walk
    repeats until the onset stops moving. The walk never passes the first
    6 readings, so the confirmation counts still hold. Returns the split
    index (the first reading of the new regime).
    """
    s = rolling_median(ys)
    j = k
    for _ in range(4):
        pre_level = median(ys[:j])
        thr = pre_level + 0.15
        moved = j
        while moved > 6 and s[moved - 1] > thr:
            moved -= 1
        if moved == j:
            break
        j = moved
    return j


def rule_c_tail(ts, ys):
    """Rule C: a short elevated tail, too short to confirm.

    The baseline is the median of the first 70% of readings. The tail is
    the run of consecutive elevated readings at the very end; it counts
    when it holds 2 to 5 readings and the last reading sits less than 7
    days after the midpoint between the last pre-departure reading and the
    first elevated one. A return to an earlier high regime does not count.
    """
    n = len(ys)
    if n < 15:
        return False
    cut = max(1, int(0.7 * n))
    base = median(ys[:cut])
    thr = base + 0.25
    k = 0
    while k < n and ys[n - 1 - k] > thr:
        k += 1
    if k < 2 or k > 5:
        return False
    first_tail = n - k
    if first_tail == 0:
        return False
    mid = 0.5 * (ts[first_tail - 1] + ts[first_tail])
    if ts[-1] - mid >= 7.0:
        return False
    tail_med = median(ys[first_tail:])
    early_med = median(ys[: max(1, n // 3)])
    if abs(early_med - tail_med) < 0.15:
        return False  # a return to an earlier high regime, not a departure
    return True


def classify(ts, vs):
    active = split_floor(ts, vs)
    at = [ts[i] for i in active]
    av = [vs[i] for i in active]
    # Rule A: fewer than 15 active readings.
    if len(at) < 15:
        return ("insufficient_data", None)
    # Rule B: active span under 14 days. Glitches count as timestamps,
    # so this uses the full active set, before glitch removal.
    if at[-1] - at[0] < 14.0:
        return ("insufficient_data", None)

    ys = [LOG(v) for v in av]
    keep = drop_glitches(at, ys)
    gt = [at[i] for i in keep]
    gy = [ys[i] for i in keep]
    if len(gt) < 15 or gt[-1] - gt[0] < 14.0:
        return ("insufficient_data", None)

    onset = find_spike(gt, gy)
    if onset is not None:
        return ("spike_recovery", onset)

    fit = two_line_fit(gt, gy)
    if fit is not None:
        k, sse_two, sse_one = fit
        if sse_one > 0 and sse_two < 0.85 * sse_one:
            # Classify at the refined split: the fitted breakpoint can sit
            # mid-rise, and the levels before and after it then describe
            # the wrong change. The refined split still has to meet the
            # confirmation counts and spans.
            j = refine_onset(gt, gy, k)
            if j >= 6 and gt[j - 1] - gt[0] >= 10.0 and gt[-1] - gt[j] >= 14.0:
                k = j
            pre_med = median(gy[:k])
            post_med = median(gy[k:])
            first_post_med = median(gy[k:min(len(gy), k + 7)])
            end_med = median(gy[max(k, len(gy) - 7):])
            jump = post_med - pre_med
            # How much the level climbed after the change began: the end
            # against the first post-change readings, not against the whole
            # post median, so a rise that slows and flattens still counts
            # as a rise rather than a step.
            rise = end_med - first_post_med
            end_above_pre = end_med - pre_med
            if end_above_pre > 0.35 and rise > 0.30:
                return ("sustained_rise", 0.5 * (gt[k - 1] + gt[k]))
            if jump > 0.12 and abs(rise) < 0.30:
                return ("step_stable", step_onset(gt, gy, k))
            if jump > 0.12 and rise < -0.30 and end_above_pre < 0.12:
                return ("spike_recovery", 0.5 * (gt[k - 1] + gt[k]))

    if rule_c_tail(gt, gy):
        return ("insufficient_data", None)
    return ("no_change", None)


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    if not names:
        return
    name = sorted(names)[0]
    stem = name[:-3]
    with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
        data = json.loads(f.read())
    ts = [float(x) for x in data["timestamps"]]
    vs = [float(x) for x in data["values"]]
    label, onset = classify(ts, vs)
    if onset is not None:
        onset = min(max(onset, ts[0]), ts[-1])
        onset = round(onset, 4)
    out = {"label": label, "onset_time": onset}
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, stem + ".out"), "w", encoding="utf-8") as f:
        f.write(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
