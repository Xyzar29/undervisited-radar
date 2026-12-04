[![Undervisited Radar](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/xyzar29/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![Reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/xyzar29/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar

An offline program that reads one snapshot of Roblox game records and
ranks the undervisited games (under 25,000 total visits) most likely to
break out — to pass 100,000 visits within the following 30 days.

## What it does

For each eligible game it looks at the last 14 days of daily visits and
asks: is this game genuinely growing, or was it carried by one spike?
A single day that jumps to more than 3× the median of the previous
three days and then fades is treated as a spike, not growth, and the
spike day plus its decay tail are replaced by the pre-spike level. From
the cleaned series it measures sustained growth (recent level versus a
week earlier, growth over the whole window, and very recent momentum),
a growth-gated recent level (size only counts when the game is actually
growing), separate handling for new launches with only a few days of
history, and mild staying-power signals from the favorites share and
the average session length. Those features feed a logistic model fitted
on the competition's 12 public practice snapshots, adjusted by the
snapshot's platform drift so viral-week inflation does not flood the
list and quiet-week deflation does not empty it wrongly.

The list length adapts to the week: a game is picked when its breakout
probability is at least 0.20, but the list stays empty unless the best
candidate reaches 0.25, or reaches 0.20 while the platform drift is at
least 1.07. That empty rule is what keeps weeks where nothing breaks
out scoring — any pick on such a week scores 0. At most 10 picks,
likeliest first.

On the 12 public practice snapshots plus the worked example it passes
all 13 cases at the 0.4 bar (example 1.0; practice scores 0.53–1.0,
including empty lists on all three no-breakout weeks).

## How to run it

Python 3.13, standard library only, no network, fully deterministic
(two runs on the same input write identical bytes).

```sh
python3 main.py
```

With no arguments it scans `/input` for the single `*.in` file and
writes the answer to `/output/<same id>.out`, as the grader runs it.
For local testing, pass the paths explicitly:

```sh
python3 main.py path/to/snapshot.in path/to/answer.out
```

The answer is one line of JSON: `{"ranked": ["g123", "g45", ...]}`,
or `{"ranked": []}` when nothing in the snapshot clears the bar.
