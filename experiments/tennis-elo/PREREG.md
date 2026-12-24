# Tennis Elo betting test: pre-registration (written 17 Dec 2026, before any betting result was computed)

## Data
- Odds + results: tennis-data.co.uk yearly files, via public GitHub mirrors (DanielSzakacs/atp_data, DanielSzakacs/wta_data, cristiarazvan/tennisML bets2025.csv), because the tennis-data.co.uk host itself could not be reached from this environment. ATP main tour 2005 to Jul 2025 (2024 and 2025 stop in July). WTA 2020 to Sep 2024 only.
- Odds columns: B365 (soft book), PS (Pinnacle, the efficiency benchmark), Max (best price across books), Avg (market average). No Betfair column in these years.
- Jeff Sackmann's repos are not reachable (404), and there is NO free historical odds source for Challengers/ITF, so the "soft small tournament" angle cannot be tested with odds. Main-tour proxies tested instead: ATP250 vs bigger events, and matches with a player ranked outside the top 100.

## Model (fixed)
- Elo per player (name string as in file), start 1500, overall rating and surface rating (Hard/Clay/Grass; Carpet counts as Hard).
- FiveThirtyEight k-factor: k = s * 250 / (n + 5)^0.4, n = matches played before (overall n for overall, surface n for surface). Grand Slams x1.1.
- Win prob = logistic on blended rating R = w*surface + (1-w)*overall.
- Walkovers: no update, no bet. Retirements: rating update as completed; bets settled as the file's winner (most books settle after 1 set; noted as approximation).
- Ratings only use matches before the match date (strictly sequential).

## Tuning (train 2010-2022 ATP; 2005-09 is warm-up only)
- Grid: w in {0, 0.25, 0.5, 0.75, 1} x s in {0.8, 1.0, 1.2} = 15 Elo variants, chosen by log-loss on 2010-2022.
- Betting rule: bet the side with edge = p_model * odds - 1 > threshold. Threshold in {0.00, 0.03, 0.05, 0.10}, odds capped at 5.0 (no long shots), and a players-must-have >= 20 previous matches filter. Chosen on train by ROI at Avg odds.
- Odds sources reported for every rule: B365, PS, Max, Avg, and "Betfair approx" = Pinnacle no-vig fair odds with 2% and 5% commission on net winnings.
- Variant count is logged in results. Each test-period number is reported with the count of variants it came from.

## Test (2023 to Jul 2025 ATP; WTA 2023-2024 as a secondary check with WTA tuned on 2020-2022 only)
- Primary: chosen Elo variant + chosen threshold, betting at Max odds (best available price, the most optimistic realistic case) and at Avg odds.
- Pass condition: ROI > 0 with bootstrap 95% CI above 0 AND positive CLV vs Pinnacle no-vig price. Anything else = no edge.
- Also reported: Brier/log-loss of Elo vs Pinnacle implied probabilities (is the model even as accurate as the market?).
- CLV = odds taken / Pinnacle no-vig fair odds - 1 (Pinnacle file odds are taken as the closing benchmark).
- Bankroll sims on the test bets in date order: £300 start (also £200/£500), flat £5, and quarter-Kelly capped at 5% of bankroll; final bankroll and max drawdown, plus 2000 reshuffles for drawdown distribution.
