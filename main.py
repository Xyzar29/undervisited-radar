#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) from
/input/<id>.in and writes {"ranked": [...]} to /output/<id>.out
(argv[1]/argv[2] may name the paths instead, for local testing).

Method
------
For every eligible game (visits < 25,000) we estimate the chance it reaches
100,000 visits within 30 days, from its 14-day history only:

* Spike cleaning: a day jumping above 3x the median of the prior three days
  that then fades is treated as a one-day spike, not growth, and is capped.
* Trends are measured on the post-launch window only (days before release
  are zeros and would fake a launch jump). We use the log-linear slope and
  its R^2 over that window, a late (last-5-day) slope, recent-vs-a-week-ago
  growth, and momentum.
* A 30-day projection extrapolates the recent daily rate with the window
  slope, shrunk and decayed, capped at 12x the recent rate; the ratio of
  projected visits to the visits still needed (100,000 - visits) is the
  headroom feature.
* Staying power: favorites ratio shrunk toward the snapshot mean (so a
  tiny game cannot look beloved on a handful of favorites), session length,
  age, and how many days actually had visits. New launches (<= 5 days of
  history) get their own favorites interaction, since their trend features
  are nearly uninformative.
* A logistic model (weights fitted offline on the 12 public practice
  snapshots) turns the features into a breakout probability.
* The final order blends two rankings: 80% the logistic probability rank
  and 20% the projection-ratio rank. Either signal alone is worse than the
  blend on the practice set (leave-one-case-out).
* Platform drift: the median across games of recent-3-days over first-3-days
  daily visits. Quiet weeks drift ~0.9, normal ~1.03, viral ~1.38, and
  no-breakout weeks ~0.79. The expected number of breakouts is estimated
  as round(25 * (drift - 0.80)), capped at 10, and only that many games are
  listed -- so a dead week yields an empty list (the only scoring answer
  there) and a quiet week is not diluted by a full list of 10.

Deterministic, stdlib only, no network, no randomness.
"""

import json
import math
import os
import sys

# --------------------------------------------------------------------------
# Logistic model fitted offline on the 12 public practice snapshots
# (unweighted logistic regression, L2 = 8, 800 gradient steps). The feature
# order matches FEATURES below.
# --------------------------------------------------------------------------
_MU = [4.664673, 0.009251, 0.004597, 0.090861, 0.016198, 0.052424, 0.007557,
       0.693998, -3.572775, 2.46681, 0.595039, 0.806029, -2.80486, 0.986692,
       0.143656, 1.028554, 0.424522, 0.106542, 0.196506]
_SD = [1.494061, 0.091135, 0.118024, 0.537553, 0.371893, 0.02418, 0.019803,
       0.383758, 1.581743, 0.510765, 0.777891, 0.131499, 1.204325, 0.192881,
       0.35074, 0.223718, 0.342774, 0.697105, 1.011162]
_BETA = [0.396832, 0.3165, -0.052044, -0.137495, -0.120356, 0.339321, 0.163773,
         0.282044, 0.135527, -0.083077, -0.663967, 0.145376, 0.704505, 0.260675,
         -0.025391, 0.606208, -0.064294, 0.524934, 0.200006]
_B0 = -5.267925

MAX_PICKS = 10
BREAKOUT_AT = 100000
ELIGIBLE_UNDER = 25000
ENSEMBLE_LOGISTIC_WEIGHT = 0.8


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def _clip(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def _med(xs):
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else 0.0


def _mean(xs):
    return sum(xs) / len(xs) if xs else 0.0


def _to_int(v, default=0):
    try:
        return int(v)
    except (TypeError, ValueError):
        try:
            return int(float(v))
        except (TypeError, ValueError):
            return default


def _to_float(v, default=0.0):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


# --------------------------------------------------------------------------
# Spike cleaning: cap a day that jumps > 3x the prior-3-day median and then
# fades to under 60% of itself the next day.
# --------------------------------------------------------------------------
def _clean(daily):
    out = list(daily)
    for i in range(1, len(daily)):
        prev = [x for x in out[max(0, i - 3):i] if x > 0]
        m = _med(prev)
        if m and daily[i] > 3 * m:
            nxt = daily[i + 1] if i + 1 < len(daily) else 0
            if nxt < 0.6 * daily[i]:
                out[i] = m
    return out


def _log_slope(values):
    """Slope and R^2 of a log-linear fit of values against time."""
    n = len(values)
    if n < 2:
        return 0.0, 0.5
    ys = [math.log1p(v) for v in values]
    xs = list(range(n))
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    slope = num / den if den else 0.0
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (my + slope * (x - mx))) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-9 else 0.5
    return slope, r2


# --------------------------------------------------------------------------
# Platform drift: median across all games of recent-3-days / first-3-days.
# --------------------------------------------------------------------------
def _drift(games):
    ratios = []
    for g in games:
        daily = [_to_int(x) for x in (g.get("daily_visits") or [])]
        if not daily:
            continue
        dc = _clean(daily)
        first3 = _mean(dc[:3])
        if first3 > 0:
            ratios.append(_mean(dc[-3:]) / first3)
    return _med(ratios) if ratios else 1.0


# --------------------------------------------------------------------------
# Per-game features (see module docstring). Returns (features, proj_ratio).
# --------------------------------------------------------------------------
def _game_features(game, snap_fav_mean, drift):
    daily = [_to_int(x) for x in (game.get("daily_visits") or [])]
    visits = _to_int(game.get("visits"))
    fav_raw = _to_int(game.get("favorites"))
    sess = _to_float(game.get("avg_session_min"))
    age = max(1, _to_int(game.get("days_since_release"), 1))
    dc = _clean(daily)

    nz_idx = [i for i, v in enumerate(daily) if v > 0]
    nz = len(nz_idx)
    window = dc[nz_idx[0]:] if nz else []
    nw = len(window)

    rate = _mean(window[-3:])
    if nw >= 10:
        week_ago = _mean(window[nw - 10:nw - 7])
        prev3 = _mean(window[nw - 6:nw - 3])
    elif nw >= 6:
        week_ago = _mean(window[:3])
        prev3 = _mean(window[nw - 6:nw - 3])
    else:
        week_ago = _mean(window[:3])
        prev3 = _mean(window[:3])

    slope, r2 = _log_slope(window)
    late_slope, _ = _log_slope(window[-5:])

    spike = 0.0
    for i in range(1, len(daily)):
        prev = [x for x in daily[max(0, i - 3):i] if x > 0]
        m = _med(prev)
        if m:
            spike = max(spike, daily[i] / m)

    # Favorites ratio, shrunk toward the snapshot mean (500 pseudo-visits).
    if visits:
        fav = (fav_raw + 500.0 * snap_fav_mean) / (visits + 500.0)
    else:
        fav = snap_fav_mean

    need = BREAKOUT_AT - visits

    # 30-day projection: recent rate grown by the (shrunk, decaying) slope.
    if nw >= 7:
        growth = _clip(slope * nw / (nw + 3.0), 0.0, 0.30)
    elif nw >= 3:
        growth = _clip(slope * 0.4, 0.0, 0.15)
    else:
        growth = 0.0
    mult = 1.0
    proj = 0.0
    for t in range(1, 31):
        mult *= 1.0 + growth * (0.95 ** t)
        if mult > 12.0:
            mult = 12.0
        proj += rate * mult
    proj_ratio = proj / max(need, 1)

    grow_recent = math.log((rate + 1.0) / (week_ago + 1.0)) if nw >= 7 else 0.0
    grow_window = math.log((rate + 1.0) / (_mean(window[:3]) + 1.0)) if nw >= 3 else 0.0
    mom = math.log((rate + 1.0) / (prev3 + 1.0)) if nw >= 6 else 0.0
    last1r = (window[-1] / rate) if rate > 0 and window else 0.0
    launch = 1.0 if nz <= 5 else 0.0

    feats = [
        math.log1p(rate),
        _clip(slope, -0.3, 0.6),
        _clip(late_slope, -0.3, 0.6),
        _clip(grow_recent, -2.0, 4.0),
        _clip(mom, -2.0, 4.0),
        _clip(fav, 0.0, 0.25),
        _clip(fav, 0.0, 0.25) * launch,
        _clip(sess, 0.0, 40.0) / 20.0,
        -math.log(max(age, 1)),
        math.log1p(nz),
        _clip(math.log(max(spike, 1.0)), 0.0, 3.0),
        math.log1p(visits) / 10.0,
        _clip(math.log(max(proj_ratio, 1e-3)), -4.0, 3.0),
        _clip(last1r, 0.0, 2.0),
        launch,
        _clip(drift, 0.5, 1.6),
        _clip(r2, 0.0, 1.0),
        _clip(grow_window, -2.0, 5.0),
        math.log1p(rate) * _clip(grow_recent, -1.0, 3.0) / 3.0,
    ]
    return feats, proj_ratio


def _logistic_probability(feats):
    z = _B0
    for x, mu, sd, b in zip(feats, _MU, _SD, _BETA):
        z += ((x - mu) / sd) * b
    z = _clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + math.exp(-z))


# --------------------------------------------------------------------------
# Ranking
# --------------------------------------------------------------------------
def rank(snapshot):
    games = snapshot.get("games") or []
    if not isinstance(games, list):
        return []
    drift = _drift(games)

    eligible = []
    seen_ids = set()
    for g in games:
        if not isinstance(g, dict):
            continue
        gid = g.get("id")
        if not isinstance(gid, str) or not gid:
            continue
        if gid in seen_ids:
            continue  # keep the first record; an id may only be picked once
        seen_ids.add(gid)
        if _to_int(g.get("visits")) >= ELIGIBLE_UNDER:
            continue
        eligible.append(g)
    if not eligible:
        return []

    tot_fav = sum(_to_int(g.get("favorites")) for g in eligible)
    tot_vis = sum(_to_int(g.get("visits")) for g in eligible)
    snap_fav_mean = (tot_fav / tot_vis) if tot_vis > 0 else 0.0

    scored = []  # (prob, proj_ratio, id)
    for g in eligible:
        feats, proj_ratio = _game_features(g, snap_fav_mean, drift)
        if proj_ratio <= 0.0:
            continue  # no recent daily visits: nothing to project from
        scored.append((_logistic_probability(feats), proj_ratio, g["id"]))
    if not scored:
        return []

    n = len(scored)
    by_prob = sorted(scored, key=lambda t: (-t[0], t[2]))
    by_proj = sorted(scored, key=lambda t: (-t[1], t[2]))
    rank_prob = {gid: i for i, (_, _, gid) in enumerate(by_prob)}
    rank_proj = {gid: i for i, (_, _, gid) in enumerate(by_proj)}
    w = ENSEMBLE_LOGISTIC_WEIGHT
    ordered = sorted(
        scored,
        key=lambda t: ((w * rank_prob[t[2]] + (1.0 - w) * rank_proj[t[2]]) / n, t[2]),
    )

    expected = int(round(min(16, max(0, 25.0 * (drift - 0.80)))))
    limit = min(MAX_PICKS, expected)
    return [gid for _, _, gid in ordered[:limit]]


# --------------------------------------------------------------------------
# File handling: /input/<id>.in -> /output/<id>.out (or argv paths).
# --------------------------------------------------------------------------
def _resolve_paths(argv):
    if len(argv) >= 3:
        return argv[1], argv[2]
    in_dir = "/input"
    out_dir = "/output"
    if not os.path.isdir(in_dir):
        in_dir = "input"
        out_dir = "output"
    in_path = None
    case_id = None
    try:
        names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    except OSError:
        names = []
    if names:
        case_id = names[0][:-3]
        in_path = os.path.join(in_dir, names[0])
    if len(argv) >= 2:
        in_path = argv[1]
        case_id = os.path.splitext(os.path.basename(in_path))[0]
    if in_path is None:
        return None, None
    return in_path, os.path.join(out_dir, case_id + ".out")


def _load_snapshot(path):
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, dict) else {"games": []}


def main(argv):
    in_path, out_path = _resolve_paths(argv)
    ranked = []
    try:
        if in_path is not None:
            ranked = rank(_load_snapshot(in_path))
    except Exception:
        ranked = []
    if out_path is not None:
        try:
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
        except OSError:
            pass
        payload = json.dumps({"ranked": ranked}, separators=(",", ":")) + "\n"
        with open(out_path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
