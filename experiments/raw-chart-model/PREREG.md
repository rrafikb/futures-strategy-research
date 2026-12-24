# Learn its own trades from raw charts, written 23 Dec 2026 before any model was run
Ask (Rafik 23 Dec): let a model practise on raw charts of all the futures, on the last 3-4 years only because edges fade, and find its own day trades.
Data: loop/data 1-min bars, free. NQ ES GC CL HG (2010-26), RTY (from Jul 2017). FX futures only start in 2024, so left out.
## What the model sees at each decision (only bars already closed)
Raw chart: last 8 hours of 5-min bars (high, low, close relative to price now in ATR; volume vs normal for that time), last 20 daily bars (H, L, C).
Extras: market, time, weekday, volatility (5d/20d range, VIX last close and change), volume so far vs normal, news flags (NFP CPI GDP ISM FOMC today), the other markets' move today and last 2h.
Prices are joined with contract-roll gaps removed. Trees see the same chart on 15-min bars.
## What it can do
9 decision times a day, ET: 03 05 07 09 10 11 12 13 14:00. Long, short or nothing. Entry next bar open, stop 0.5 x ATR14, out 15:55. Max one trade per market per day (first signal).
Costs: micros, 2 ticks a fill + commission. Before 2023 the 2023-25 median cost in R is used (today's costs).
It learns the directional result, (long R - short R)/2, clipped at +/-3. It trades when |forecast| is in the top 10% of its own unseen forecasts over the previous 12 months, for that model.
## Models, 4 cells only
Trees (LightGBM) and neural net (small convolution net on the chart), averaged after scaling = "the model". Trained on (A) latest 4 years, (B) all past years. Settings fixed in advance, no tuning on results.
Retrained every 6 months, trades the next 6 months unseen, 2015H1 on. First 12 months only set the threshold, so scored 2016H1 to 15 Dec 2026.
PRIMARY = average of trees and net, latest 4 years. Everything else is information.
## Fake charts
Each 5-min bar mirrored up/down at random (same flip across markets at the same minute), period drift added back. Volatility, volume and links between markets stay, direction patterns go. The whole training is rerun on each fake. Aim 40 fakes for the primary.
Power check: fakes with a planted pattern (known size) to show the method can find a real one.
## Pass, all needed
1. Net R per trade > 0 over 2016-26 with t >= 2 on daily totals. 2. Beats at least 95% of fakes. 3. Net > 0 in 2023-26. 4. Beats the same trades taken always long. 5. Still > 0 without its best 10 days.
Era question: A minus B, daily difference with t.
Pass = paper trading only. Fail = no rescue of a sub-slice (single market, hour or model). 2023-26 has been looked at many times, but this model's choices are made only from its past.
Also reported: practice score vs unseen score as the trees train longer (10 to 1,000 rounds).
## Addendum, 23 Dec 21:45 UTC, AFTER seeing the real A and B scores, before any fake was scored
Seen: primary A fails (net -0.006R, t -0.3; 2023-26 -0.041R). B (all past years) scores +0.047R, t 2.2, 2023-26 +0.053R. B was not the primary, so it can only be called a lead.
To judge B fairly the fakes are now run for BOTH A and B on the same seeds (20 fakes, not 40: B costs twice as much to train) and B's t is compared with the better of A and B on each fake.
Planted patterns: 0.1R and 0.2R on A, 0.1R on B. Extra baselines, information only: ridge on the same inputs, trees on the last 12 months only, simple follow-the-move rules, and how often B just follows the recent move.
