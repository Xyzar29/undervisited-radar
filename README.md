# Undervisited Radar: Rank the Next Roblox Breakout

[![Undervisited Radar](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/xyzar29/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/xyzar29/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

An offline program that reads one snapshot of Roblox game records and ranks
the games under 25,000 total visits most likely to pass 100,000 visits
within the following 30 days, likeliest first.

## How it works

For each eligible game the program estimates its breakout chance from its
14-day history only (names, creators, ids and dates carry no signal):

1. **Spike cleaning.** A day that jumps above 3× the median of the prior
   three days and then fades is capped — a one-day spike is not growth.
2. **Post-launch trends.** Slope and R² of a log-linear fit, a late
   (last-5-day) slope, recent-vs-a-week-ago growth and momentum, all measured
   on the window after release so leading zeros cannot fake a launch jump.
3. **30-day projection.** The recent daily rate is extrapolated with the
   window slope, shrunk and decayed and capped at 12×, and compared with the
   visits still needed (100,000 − visits).
4. **Staying power.** Favorites ratio shrunk toward the snapshot mean,
   session length, age, and days with visits. New launches (≤ 5 days of
   history) get their own favorites interaction, since their trend features
   are nearly uninformative.
5. **Scoring.** A logistic model fitted on the 12 public practice snapshots
   turns the features into a breakout probability. The final order blends
   two rankings — 80% the logistic-probability rank, 20% the
   projection-ratio rank — which beat either signal alone on the practice
   set under leave-one-case-out evaluation.
6. **Platform drift.** The median across games of recent-3-days over
   first-3-days visits separates quiet (~0.9), normal (~1.03), viral
   (~1.38) and no-breakout (~0.79) weeks. The expected number of breakouts
   is estimated as `round(25 × (drift − 0.80))`, capped at 10, and only that
   many games are listed — so a dead week yields an empty list (the only
   answer that scores there) and a quiet week is not diluted by a full
   list of 10.

The output is `{"ranked": [...]}` with at most 10 ids, each an eligible
game in the snapshot, or `[]` when nothing is judged likely to break out.

## Practice results

Scored with the kit's own checker on the 12 public practice snapshots plus
the worked example: 12 of 13 pass at the 0.4 bar (ex1 scores 1.0; the three
no-breakout weeks score 1.0 with empty lists). The one miss is p01 at
0.23 — a quiet week whose second breakout is a 3-day-old launch with a
declining daily series, which no signal in the snapshot separates from its
look-alikes.

## How to run

Python 3.13, standard library only, no network, fully deterministic
(two runs write identical bytes).

```sh
python3 main.py            # reads /input/<id>.in, writes /output/<id>.out
python3 main.py in.json out.json   # explicit paths, for local testing
```

Each case runs in well under 0.5 s on the largest practice snapshot.

## Files

- `main.py` — the whole program
- `LICENSE` — MIT
