# Stress tests

Seven tests on the two strategies closest to use, run on 23 December 2026. The rules were written down first. **All results are simulated.**

**Short version:** the prop firm results are good if the backtested edge holds, fall quickly if it fades, and depend heavily on when you start. The edge is likely but not proven.

| | Gold breakout | Nasdaq trend breakout |
|---|---|---|
| Trades, 2023 to 2026 | 877 | 252 |
| Average per trade | +0.057R | +0.316R |
| Win rate | 53% | 50% |

## Method

- **20,000 one-year runs** (252 trading days) for each setting.
- **Three ways to reshuffle history.** Single days, blocks of five days (which keeps short streaks together), and a market-aware version that moves between rising or falling and calm or volatile markets as often as the real market did.
- **Real account rules.** Each run goes through an evaluation with its profit target, drawdown, sizing and fee, then the funded stage with its payout rules.
- **A no-edge control.** The same trades with the average profit removed. This shows what luck alone achieves.

The figures below use five-day blocks unless stated.

## 1. How often does an attempt pass and pay?

| 2023 to 2026 trades | Pass | Reach a payout | Average net of fees |
|---|---|---|---|
| Nasdaq trend, $50K | 71% | 45% | +$1,979 |
| Gold breakout, $50K | 47% | 25% | +$1,193 |
| Gold breakout, $25K | 44% | 21% | +$240 |

The pass rate also depends on which years are used:

| Pass rate | 2018-22 trades | 2023-26 trades | 2025-26 trades |
|---|---|---|---|
| Nasdaq trend, $50K | 66% | 71% | 71% |
| Gold breakout, $50K | 40% | 47% | 62% |
| Gold breakout, $25K | 41% | 44% | 60% |

Gold looks much better on the last two years alone. That could be a real change or a lucky stretch, so the longer period is the headline.

## 2. What if the edge is smaller than the backtest says?

Backtests usually flatter a strategy, so the edge was cut in steps of 10%, down to nothing.

![Pass rate by edge](../charts/6_pass_rate_by_edge.png)

| | Full edge: pass / net | Half edge: pass / net | No edge: pass / net |
|---|---|---|---|
| Nasdaq trend, $50K | 71% / +$1,979 | 45% / +$458 | 26% / -$5 |
| Gold breakout, $50K | 47% / +$1,193 | 37% / +$289 | 29% / -$52 |
| Gold breakout, $25K | 44% / +$240 | 35% / +$54 | 27% / -$26 |

Two lessons:
- More than one in four attempts passes with **no edge at all**. Passing is weak evidence of skill.
- With no edge, the average result is a small loss. The account rules do not create profit by themselves.

## 3. Does the start date matter?

One evaluation was started on every trading day since 2018, with trades in their real order.

![Start date](../charts/7_start_date.png)

It matters a lot. Gold on a $50K account passed **7%** of the time for 2019 starts and **79%** for 2024 starts. The Nasdaq trend strategy ranged from 30% (2023) to 100% (2020). Starts on nearby days share most of their trades, so each year is closer to a few samples than to 250.

## 4. Can market conditions tell you when to trade?

Pass rate when all trades come from one type of market, using trades since 2018:

| | Rising, calm | Rising, volatile | Falling, calm | Falling, volatile |
|---|---|---|---|---|
| Gold breakout, $50K | 31% | 45% | 57% | 52% |
| Nasdaq trend, $50K | 74% | 64% | 55% | 62% |

The differences in average trade result between market types are small enough to be chance (p = 0.37 for gold, 0.23 for Nasdaq, all years).

Ten conditions per strategy were also tested, including volatility, trend, RSI, VIX and entry time. After correcting for the number of tests, **one per strategy still stood out**: recent volatility for gold, and stop size for Nasdaq. Neither was added as a filter. The gold effect almost vanished in the middle period, and the Nasdaq effect faded in the most recent one.

## 5. How bad can a normal year get?

One year of the gold strategy at a fixed risk per trade, using 2023 to 2026 trades:

| | Typical | Bad case (1 in 20) |
|---|---|---|
| Largest drawdown | 7.3R | 14.2R |
| Longest losing streak | 6 trades | 9 trades |
| Days to recover from the worst drawdown | 90 | 221 |

- The chance of a losing year is **11%**, against 51% with no edge.
- With the market-aware shuffle, the bad-case drawdown rises to 15.4R.
- On 2018 to 2022 trades the chance of a losing year is **43%**. Gold was close to break-even in that period.
- For the Nasdaq trend strategy, the bad-case drawdown is 10.1R and the chance of a losing year is 2.5% on 2023 to 2026 trades.

## 6. Luck

Both strategies beat zero on 2023 to 2026 trades with more than 99% confidence, **if they had been the only ideas tested**. They were not.

| Chance the edge is real, after allowing for 522 tries | Gold breakout | Nasdaq trend |
|---|---|---|
| Strict deflated Sharpe ratio | under 1% | under 1% |
| Softer version, added after seeing the strict result | 25% | 69% |

Neither passes. The strict version is harsh here because the 522 tries include many near-copies of the same idea, but the softer one was added afterwards and should carry less weight. The fair reading is **promising, not proven**.

## 7. Slippage

Extra cost was added to every fill, on top of the costs already assumed.

![Slippage](../charts/8_slippage.png)

| Extra ticks per fill | 0 | 2 | 4 | 8 | 20 |
|---|---|---|---|---|---|
| Gold breakout | +0.057R | +0.042R | +0.027R | -0.003R | -0.093R |
| Nasdaq trend | +0.317R | +0.299R | +0.281R | +0.246R | +0.140R |

Gold's profit is gone at about 8 extra ticks per fill. That makes fill quality the first thing to measure on the practice account.

## What I take from this

- Judge a pass rate against the no-edge rate, not against zero.
- A plan should still make sense with half the edge.
- One pass or one payout is not proof.
- Fill quality on the practice account is the most useful thing to measure next.

## Change from the plan

The softer luck test was not in the original rules. It was added after the strict result was known.
