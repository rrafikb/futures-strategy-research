"""How often does a trader pass a funded-account evaluation by luck?

Uses made-up trades and an example rule set (not any real firm's terms):
$3,000 profit target, $2,000 drawdown trailing the best closing balance, one trade a day, up to 252 trading days.
"""
import numpy as np
from engine import run_many, to_arrays

ACCOUNTS, HORIZON, STOP_PTS = 50_000, 252, 20.0
RULES = dict(e_T=3000, e_M=2000, f_M=2000, price=100, buffer=2100, min_amt=500, fee=0.0)


def made_up_trades(edge_r, n=20_000, seed=1):
    """1:1 trades: win or lose one stop distance, with an average of edge_r per trade."""
    win = np.random.default_rng(seed).random(n) < (1 + edge_r) / 2
    pts = np.where(win, STOP_PTS, -STOP_PTS)
    worst = np.where(win, STOP_PTS / 2, STOP_PTS)
    best = np.where(win, STOP_PTS, STOP_PTS / 2)
    return np.ones(n, bool), pts, worst, best, np.full(n, STOP_PTS), np.where(win, 1.0, -1.0)


def main():
    idx = np.random.default_rng(2).integers(0, 20_000, (ACCOUNTS, HORIZON))
    print("Average edge   Pass   Any payout")
    for edge in (0.0, 0.05, 0.10, 0.20):
        out = run_many(*to_arrays(RULES), idx, *made_up_trades(edge), 500.0, 300.0)
        print(f"{edge:+.2f}R        {out[:, 0].mean():5.0%}   {(out[:, 3] > 0).mean():5.0%}")


if __name__ == "__main__":
    main()
