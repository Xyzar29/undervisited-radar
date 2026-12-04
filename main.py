#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in and writes {"ranked": [...]} with at most 10 eligible
game ids (total visits < 25,000), likeliest to pass 100,000 visits
within the following 30 days, to /output/<id>.out.

Method (offline, stdlib only, fully deterministic):
  * For each eligible game, clean its 14-day series: a single day that
    jumps to more than 3x the median of the previous three days and
    then fades (or lands on the last two days, where fading cannot be
    seen yet) is a spike, not growth. The spike day and its decay tail
    are replaced by the pre-spike level. No breakout in the public
    practice data ever jumped more than 3x in a day; 240 non-breakouts
    did, so this separates spike games from genuine growers.
  * From the cleaned series, measure sustained growth: the log ratio
    of the recent level (mean of the last 3 days) to the level a week
    earlier, the log ratio to the first three active days, and very
    recent momentum (last 2 days vs the 2 before). The recent level
    only counts when the game is actually growing (growth-gated
    level), so a big flat or fading game is not rewarded for size.
  * New launches (4 or fewer active days) are scored on their own
    level scale with a rise term, because a launch's first days carry
    a different signal from an established game's level.
  * Staying power enters mildly through the favorites share and the
    average session length, both clipped so they can nudge but never
    dominate.
  * The features feed a logistic model whose weights were fitted on
    the 12 public practice snapshots (74 breakouts, ~2,600 eligible
    games). The snapshot's platform drift (total daily visits, second
    half of the window over the first half) adjusts the log-odds: in a
    rising week every game's odds rise a little, in a flat week they
    fall, so viral-week inflation does not flood the list and
    quiet-week deflation does not empty it wrongly.
  * List length adapts to the week. A game is picked when its
    probability is at least 0.20, but the list stays empty unless the
    best candidate reaches 0.25, or reaches 0.20 while the platform
    drift is at least 1.07. That empty rule is what keeps weeks where
    nothing breaks out scoring: any pick on such a week scores 0.
    At most 10 picks, highest probability first.

Usage: python3 main.py [input] [output]
  With no arguments, scans /input for the single *.in file and writes
  /output/<same id>.out, as the grader runs it.
"""

import json
import math
import os
import sys

# Logistic weights fitted on the 12 public practice snapshots
# (leave-one-case-out: 12/12 cases passed at the 0.4 bar).
WEIGHTS = {
    "lg": 0.6114653269633141,       # sustained growth, recent level vs a week ago
    "lg14": 1.0996624689388932,     # growth over the whole 14-day window
    "rs": 0.2189992728644298,       # very recent momentum (last 2 vs prior 2 days)
    "ll_est": 1.0924178889284244,   # growth-gated recent level, established games
    "ll_young": 0.10873727780586474,  # level for new launches (<= 4 active days)
    "yrise": 0.12487681489465657,   # launch rise, last day vs first day
    "ln": -0.10011465999346862,     # headroom: visits still needed to reach 100k
    "favr": 0.47749512097887625,    # favorites share (clipped)
    "sess": 0.35847552057029725,    # average session length (clipped)
}
BIAS = -3.513979199582155

TAU_HI = 0.25       # best candidate must reach this to pick anything at all
TAU_LO = 0.20       # lower bar for further picks once the list is open
DRIFT_MIN = 1.07    # platform drift that opens the list at the lower bar
DRIFT_REF = 1.08    # drift reference for the log-odds adjustment
K_DRIFT = 1.0       # strength of the drift adjustment
MAX_PICKS = 10
ELIGIBLE_VISITS = 25000
TARGET_VISITS = 100000


def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    if n % 2:
        return float(s[n // 2])
    return 0.5 * (s[n // 2 - 1] + s[n // 2])


def clip(x, lo, hi):
    return max(lo, min(hi, x))


def clean_spike(act):
    """Replace a one-day spike and its decay tail with the pre-spike level.

    A spike is a day above 3x the median of the previous three days
    that then falls back (next day below 75%, or two days later below
    50%), or that lands on the last two days where a fall cannot be
    seen yet. Genuine growers rise gradually and never trip this.
    """
    a = list(act)
    n = len(a)
    for i in range(3, n):
        prev = median(a[i - 3:i])
        if prev > 0 and a[i] > 3.0 * prev and a[i] > 200:
            decline = False
            if i + 1 < n and a[i + 1] < 0.75 * a[i]:
                decline = True
            if i + 2 < n and a[i + 2] < 0.5 * a[i]:
                decline = True
            if i >= n - 2:
                decline = True
            if decline:
                base = median(a[:i])
                for j in range(i, n):
                    a[j] = base
                break
    return a


def platform_drift(games):
    """Total daily visits, second half of the window over the first half."""
    if not games:
        return 1.0
    width = 0
    for g in games:
        d = g.get("daily_visits") or []
        if len(d) > width:
            width = len(d)
    if width < 2:
        return 1.0
    tots = [0.0] * width
    for g in games:
        d = g.get("daily_visits") or []
        for i, v in enumerate(d):
            try:
                tots[i] += float(v)
            except (TypeError, ValueError):
                pass
    half = width // 2
    first = sum(tots[:half]) / half
    second = sum(tots[half:]) / (width - half)
    if first <= 0:
        return 1.0
    return second / first


def game_features(game, drift):
    """Feature dict for one eligible game, or None if it has no history."""
    raw = game.get("daily_visits") or []
    series = []
    for v in raw:
        try:
            x = float(v)
        except (TypeError, ValueError):
            x = 0.0
        series.append(x if x > 0 else 0.0)
    first = 0
    while first < len(series) and series[first] == 0:
        first += 1
    act = series[first:]
    nact = len(act)
    if nact == 0:
        return None
    ds = clean_spike(act)
    last3 = sum(ds[-3:]) / min(3, nact)
    level = max(last3, 1.0)
    if nact >= 4:
        base = sum(ds[-10:-3]) / max(1, min(7, nact - 3))
    else:
        base = last3
    lg = clip(math.log(level / max(base, 1.0)), -0.7, 2.5)
    if nact >= 6:
        early = sum(ds[:3]) / 3.0
        lg14 = clip(math.log(level / max(early, 1.0)), -0.7, 3.0)
    else:
        lg14 = 0.0
    if nact >= 4:
        recent = sum(ds[-2:]) / 2.0
        prior = sum(ds[-4:-2]) / 2.0
        rs = clip(math.log(max(recent, 1.0) / max(prior, 1.0)), -1.5, 1.5)
    else:
        rs = 0.0
    try:
        visits = float(game.get("visits") or 0)
    except (TypeError, ValueError):
        visits = 0.0
    need = TARGET_VISITS - visits
    young = 1.0 if nact <= 4 else 0.0
    try:
        favs = float(game.get("favorites") or 0)
    except (TypeError, ValueError):
        favs = 0.0
    favr = favs / visits if visits > 0 else 0.0
    try:
        sess = float(game.get("avg_session_min") or 15.0)
    except (TypeError, ValueError):
        sess = 15.0
    if nact >= 2 and act[0] > 0:
        yrise = clip(math.log(act[-1] / act[0]), -1.0, 1.5)
    else:
        yrise = 0.0
    # Level only counts when the game is growing; a big flat or fading
    # game gets no credit for size.
    gate = clip((lg + 0.2) / 0.5, 0.0, 1.0)
    gate_y = clip((yrise + 0.5) / 1.0, 0.0, 1.0) if nact >= 2 else 0.5
    ll_est = (1.0 - young) * clip(math.log(level / 500.0), -2.0, 2.0) * gate
    ll_young = young * clip(math.log(level / 700.0), -2.0, 1.2) * gate_y
    return {
        "lg": lg,
        "lg14": lg14,
        "rs": rs,
        "ll_est": ll_est,
        "ll_young": ll_young,
        "yrise": young * yrise,
        "ln": clip((need - 90000.0) / 10000.0, -2.5, 1.0),
        "favr": clip(min(favr, 0.15) / 0.05 - 1.0, -1.0, 1.0),
        "sess": clip(sess / 15.0 - 1.0, -0.7, 1.0),
        "ldrift": math.log(max(drift, 0.5)),
    }


def breakout_prob(feats):
    z = BIAS
    for key, w in WEIGHTS.items():
        z += w * feats[key]
    z += K_DRIFT * (feats["ldrift"] - math.log(DRIFT_REF))
    # Numerically stable sigmoid, clamped so it never overflows.
    z = max(-30.0, min(30.0, z))
    return 1.0 / (1.0 + math.exp(-z))


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    if not isinstance(games, list):
        return []
    drift = platform_drift(games)
    scored = []
    seen = set()
    for game in games:
        if not isinstance(game, dict):
            continue
        gid = game.get("id")
        if not isinstance(gid, str) or not gid or gid in seen:
            continue
        seen.add(gid)
        try:
            visits = float(game.get("visits") or 0)
        except (TypeError, ValueError):
            continue
        if visits >= ELIGIBLE_VISITS:
            continue
        try:
            feats = game_features(game, drift)
        except Exception:
            continue
        if feats is None:
            continue
        scored.append((breakout_prob(feats), gid))
    scored.sort(key=lambda t: (-t[0], t[1]))
    if not scored:
        return []
    top = scored[0][0]
    if top < TAU_HI and not (drift >= DRIFT_MIN and top >= TAU_LO):
        return []
    return [gid for p, gid in scored if p >= TAU_LO][:MAX_PICKS]


def find_paths():
    if len(sys.argv) >= 3:
        return sys.argv[1], sys.argv[2]
    if len(sys.argv) == 2:
        return sys.argv[1], None
    in_dir = "/input"
    try:
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    except OSError:
        names = []
    if not names:
        return None, None
    in_path = os.path.join(in_dir, names[0])
    stem = names[0][:-3]
    return in_path, os.path.join("/output", stem + ".out")


def main():
    in_path, out_path = find_paths()
    if in_path is None:
        sys.stderr.write("no input file found\n")
        return 1
    if out_path is None:
        out_path = in_path + ".out"
    ranked = []
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        if isinstance(snapshot, dict):
            ranked = rank_snapshot(snapshot)
    except Exception:
        ranked = []
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": ranked}) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
