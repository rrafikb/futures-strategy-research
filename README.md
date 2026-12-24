# Futures strategy research and prop firm stress tests

An AI-assisted research project on one question: **can a simple futures strategy pass a prop firm evaluation and get paid, or does it only look that way in a backtest?**

I found the strategy ideas, directed the tests, made the decisions and set up the bot on a practice account. AI (Claude) wrote the code.

> **Everything here is simulated.** These are backtests, Monte Carlo runs and bot replays, not live trading profit. Nothing here is financial advice.

![Three strategies](charts/1_strategy_backtests.png)

## Main findings

| Question | Answer |
|---|---|
| Did anything survive testing? | Three strategies were kept, out of more than 800 saved result sets. |
| How often does the best one pass an evaluation? | **71%** of simulated attempts on a $50K account, using 2023 to 2026 trades. |
| What if live trading is only half as good? | The pass rate drops to **45%**. |
| What if there is no edge at all? | **26%** still pass, so passing once proves very little. |
| Is the edge proven? | **No.** The recent results beat zero, but neither stress-tested strategy passes a strict test that allows for how many ideas were tried. |
| What was the most useful find? | The best-looking strategy was a bug. Fixing one lookahead error took it from +0.33R to -0.02R a trade. |

**R** is the amount risked on one trade, so +0.10R means an average gain of 10% of the risk per trade.

## The process

### 1. Collect ideas
Ideas came from published papers, trading videos, webinars and my own ideas. They covered breakouts, momentum, trend following, reversals, news events, seasonality and machine learning, mostly on Nasdaq, S&P 500, Russell 2000, gold, copper and crude oil futures.

### 2. Write the rules before running the test
Each main experiment starts with a `PREREG.md` that fixes the rules, data, costs and pass mark **before** the results are seen. The project has 124 of these. This stops the pass mark from moving after a disappointing result. Any later change is recorded as a deviation. Two full examples are in [`experiments/`](experiments).

### 3. Backtest with costs
- One-minute bars from 2010 to 2026 (Russell 2000 from July 2017).
- Commission and slippage on every trade.
- Cautious fills. In the gold test, for example, a bar that touches both the stop and the target counts as a loss.
- Results are split by period, because an average can hide a strategy that has stopped working.

| Strategy | Trades | 2011-17 | 2018-22 | 2023-26 | Total |
|---|---|---|---|---|---|
| Gold breakout | 3,655 | +0.024R (t 1.5) | +0.008R (t 0.4) | +0.057R (t 2.5) | +98R |
| Nasdaq intraday momentum | 2,091 | +0.021R (t 1.0) | +0.091R (t 3.8) | +0.079R (t 3.0) | +115R |
| Nasdaq trend breakout | 1,023 | -0.082R (t -1.3) | +0.241R (t 3.2) | +0.316R (t 3.6) | +122R |

These strategies were chosen and refined with sight of much of this history, so live results should be expected to be worse. The trend strategy lost money in 2011-17.

### 4. Try to break the result
- **Lookahead:** does the test use anything a live trader could not have known?
- **Contract rolls:** is any profit just the price gap between two futures contracts?
- **Rebuild:** does a second copy, built again from raw bars, give the same trades?

15 result sets were thrown out as invalid and 38 more were flagged for possible roll problems.

![Lookahead bug](charts/2_lookahead_bug.png)

[`lookahead-demo/`](lookahead-demo) recreates this type of bug on random prices. An honest test loses 0.03R a trade. The buggy one appears to make **+0.25R** from pure noise.

### 5. Check for luck
Trying hundreds of ideas guarantees that some look good by chance. I scored results with t-statistics, bootstrap ranges and the deflated Sharpe ratio, which raises the bar for every extra idea tried. **The two stress-tested strategies did not clear the strict version.** Details are in the [stress tests](stress-tests/README.md#6-luck).

### 6. Simulate prop firm accounts
A strategy that makes money can still fail an evaluation, because the account closes when it hits its drawdown limit. The [account simulator](account-simulator) models:

- profit targets, trailing drawdowns and daily limits
- consistency rules and minimum trading days
- position sizing before and after passing
- payout limits, profit splits and fees

Over several rounds I compared up to 138 account types at 21 firms.

### 7. Stress test the survivors
The gold and Nasdaq trend strategies then went through seven tests, summarised below and written up in [`stress-tests/`](stress-tests).

### 8. Build and replay the bots
The strategies were turned into C# bots for NinjaTrader. Each bot was replayed bar by bar and its trades compared with the research version.

| Bot | Trades matched |
|---|---|
| Gold breakout | 398 of 398 (8 with small detail differences) |
| Nasdaq intraday momentum | 2,158 of 2,158 |
| Nasdaq trend breakout | 597 of 597 |

Replay found bugs that a backtest cannot show. In one version, orders were armed a minute late, which affected 206 of 3,624 trades. In another, copies of the bot on different accounts interfered with each other. Both were fixed.

The replay ran in a custom simulator, not inside NinjaTrader. The gold bot has been set up on a NinjaTrader practice account. The Nasdaq bots have only run in simulated replay.

## Prop firm results

Each row is 20,000 simulated one-year attempts using 2023 to 2026 trades.

| Strategy and account | Pass | Reach a payout | Average net of fees | Pass with half the edge | Pass with no edge |
|---|---|---|---|---|---|
| Nasdaq trend, $50K | **71%** | 45% | +$1,979 | 45% | 26% |
| Gold breakout, $50K | **47%** | 25% | +$1,193 | 37% | 29% |
| Gold breakout, $25K | **44%** | 21% | +$240 | 35% | 27% |

The averages are lifted by a minority of good runs. **More than half of attempts never reach a payout**, even if the backtested edge holds in full.

![Pass rate by edge](charts/6_pass_rate_by_edge.png)

![Start date](charts/7_start_date.png)

![Slippage](charts/8_slippage.png)

Read the [full stress test write-up](stress-tests/README.md).

## What failed

Most ideas did, and those results are kept.

- **Machine learning on raw charts.** More training lifted the practice score from +0.38R to +1.15R, while the score on unseen data stayed near zero. The planned model lost 0.006R a trade. ([write-up](experiments/raw-chart-model/RESULTS.md))
- **Tennis betting with Elo ratings.** A test of the same method on a different market. It lost 4.7% over 3,941 bets. ([write-up](experiments/tennis-elo/RESULTS.md))
- **Popular online strategies.** Most lost their edge after costs or outside the period they were shown on.

![Overfitting](charts/3_overfitting.png)

## What is in this repo

| Folder | Contents |
|---|---|
| [`stress-tests/`](stress-tests) | Method and results for all seven stress tests |
| [`account-simulator/`](account-simulator) | The prop account simulator, with a demo on made-up trades |
| [`lookahead-demo/`](lookahead-demo) | How a lookahead bug creates fake profit from random prices |
| [`experiments/`](experiments) | Two complete experiments: plan, code and results |
| [`charts/`](charts) | All charts |

Both demos run without market data. The experiments also use the packages listed as optional in `requirements.txt`.

```bash
pip install -r requirements.txt
python lookahead-demo/demo.py
python account-simulator/demo.py
```

**Left out on purpose:** exact rules of the three kept strategies, the bot code, prop firm names and the price data, which is licensed. The code in `experiments/` is there to read, and needs your own data to run.

## Limits

- No live track record yet.
- Strategies were picked partly because their recent results were good.
- Evaluation rules change often, so pass rates apply to the rules at the time of testing.
- Monte Carlo runs reshuffle past trades. They cannot show a market that has never happened.

The natural next step is to compare practice account trades with the backtest.
