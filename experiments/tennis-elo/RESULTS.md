# Tennis surface-Elo betting test: results (17 Dec 2026)

**Verdict: no edge.** A FiveThirtyEight-style surface Elo model loses money against every price tested on the ATP main tour in 2023 to mid-2025, and it carries no information that Pinnacle's price doesn't already have. WTA is flat to slightly negative and not significant. The "soft small tournaments" angle (Challengers/ITF) could not be tested: there is no free historical odds file for those events.

Pre-registration: PREREG.md (written before results). Code: code/elo_bt.py, code/info_check.py.

## Data
- tennis-data.co.uk yearly files (results + Bet365, Pinnacle, Max, Avg odds) via public GitHub mirrors, because the site itself was blocked from this environment. ATP 2005 to Jul 2025 (53k matches; 2024 and 2025 stop in July). WTA 2020 to Sep 2024 only.
- Sackmann's tennis_atp / tennis_wta repos are not reachable (404), so no Challenger/ITF results either. Ratings are built from main-tour matches only.

## Model accuracy (lower log-loss is better)
| | Elo log-loss | Pinnacle log-loss |
|---|---|---|
| ATP train 2010-22 | 0.603 | 0.575 |
| ATP test 2023-25 | 0.630 | 0.590 |
| WTA test 2023-24 | 0.623 | 0.601 |

Regression of the result on Pinnacle's probability and Elo's probability together: the Elo coefficient is ~0 or negative (ATP test -0.23, t=-3.5). Where Elo disagrees with Pinnacle, Pinnacle is right.

## Betting results, test period (chosen rule: bet when model prob x odds > 1, odds <= 5, both players >= 20 prior matches)
| Price | ATP bets | ATP ROI (95% CI) | ATP CLV vs Pinnacle | WTA bets | WTA ROI (95% CI) |
|---|---|---|---|---|---|
| Max (best of all books) | 3,941 | -4.7% (-8.2, -1.2) | -0.2% | 1,585 | +2.5% (-4.0, +9.0) |
| Average book | 3,265 | -12.0% (-15.7, -8.3) | -5.9% | 1,097 | -4.5% (-11.9, +3.1) |
| Bet365 | 3,310 | -11.4% (-15.1, -7.6) | -5.0% | 1,146 | -1.8% (-9.5, +5.9) |
| Pinnacle | 3,673 | -6.7% (-10.2, -3.0) | -2.6% | 1,378 | -0.8% (-7.7, +6.3) |
| Betfair-style, 2% comm | 4,125 | -4.7% (-8.1, -1.3) | 0 | 1,661 | -0.2% (-6.2, +5.9) |
| Betfair-style, 5% comm | 4,125 | -6.1% (-9.5, -2.8) | 0 | 1,661 | -1.9% (-7.8, +4.0) |

"Betfair-style" = Pinnacle's margin-free price minus commission (no Betfair data in these files; real exchange prices in small matches would be worse).
"Max" odds are an upper bound you can't really get: they pick the single best book per side, often a stale or limited price.
Even on the training years, no threshold made money at average or Pinnacle odds (ATP train ROI -4% to -10%); Max odds were about break-even (-0.2% to -0.8%).

## Small-event proxies (ATP test, Max odds)
- ATP250s: -5.1% (1,460 bets). Masters/Slams: -4.5%.
- Matches with a player ranked outside top 100: -4.9% (939 bets).
- WTA250s looked positive (+9.4%, 453 bets, CI -2.4 to +22) and outside-top-100 +7.3%, but they're two of ~90 cells looked at, the CIs cross zero, and they're at Max odds. Treat it as noise unless it repeats on new data.

## Bankroll (ATP test bets, in date order and 1,000 reshuffles)
- £200/£300/£500, flat £5 stakes or quarter-Kelly capped at 5%: every version goes to ~£0. ~3,000-4,000 bets at -5% to -12% ROI is a guaranteed bust; median max drawdown ~100%.

## Variants counted
Per tour: 15 Elo settings (surface weight x k scale), 4 edge thresholds x 6 price sources x train/test, 6 subgroups. About 90 result cells across ATP+WTA. Nothing passed the pre-registered test (ROI CI above 0 AND positive CLV).
