# Results: can a model learn its own trades from raw price charts?

**No. The planned model failed the test set out in PREREG.md.** All figures are simulated, after costs, on six futures markets (Nasdaq, S&P 500, Russell 2000, gold, crude oil, copper), 2016 to 15 December 2026. 1R is the amount risked on one trade.

| Trained on | Average per trade | t-statistic | 2016-22 | 2023-26 | Trades |
|---|---|---|---|---|---|
| Last 4 years (the planned model) | -0.006R | -0.3 | +0.015R | -0.041R | 4,069 |
| All past years (comparison only) | +0.047R | 2.2 | +0.043R | +0.053R | 3,963 |

- **Why the second row is not a pass:** it was a comparison, not the planned model. Its 2023-26 total is also negative without its best 10 days.
- **Overfitting:** in the tree model, going from 10 to 1,000 training rounds lifted the score on seen data from +0.38R to +1.15R. On unseen data it stayed between -0.01R and +0.02R.
- **Limits of the test:** the planned model missed a pattern of 0.1R planted in fake data, but found one of 0.2R. A small real edge could have been missed.
- **Change to the plan:** 20 pairs of fake-data runs were planned after the first results. Only 12 pairs finished, because the job hit its time limit.

![Training versus unseen results](../../charts/3_overfitting.png)
