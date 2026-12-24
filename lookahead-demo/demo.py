"""How one innocent-looking loop creates a fake trading edge.

Prices here are a pure random walk, so no rule can have a real edge.
Each day has several signals. Each signal places a limit order a little below (long) or above (short) the market.

honest: trade the first signal only. If its order never fills, there is no trade that day.
buggy:  if the first order never fills by the close, go back and take the next signal of the day instead.
        That second order was placed hours earlier, so the rule uses the whole day's prices to pick it.
"""
import numpy as np

DAYS, BARS = 20_000, 390
SIGNALS = (30, 60, 90, 120)          # bar of each signal
PULLBACK, STOP, TARGET = 4.0, 4.0, 4.0   # limit distance, stop distance, target in multiples of the stop


def trade(px, bar):
    """Result in R of the order placed at `bar`, or None if it never fills."""
    side = 1 if px[bar] >= px[bar - 30] else -1
    path = side * (px[bar + 1:] - px[bar]) + PULLBACK     # 0 = limit price
    hit = np.flatnonzero(path <= 0)
    if len(hit) == 0:
        return None
    after = path[hit[0]:] - path[hit[0]]
    stop, target = np.flatnonzero(after <= -STOP), np.flatnonzero(after >= TARGET * STOP)
    s = stop[0] if len(stop) else BARS
    t = target[0] if len(target) else BARS
    if s == t == BARS:
        return after[-1] / STOP
    k = min(s, t)
    return after[k] / STOP


def main():
    rng = np.random.default_rng(1)
    honest, buggy, later = [], [], []
    for _ in range(DAYS):
        px = np.cumsum(rng.normal(size=BARS))
        first = trade(px, SIGNALS[0])
        if first is not None:
            honest.append(first)
            buggy.append(first)
            continue
        for bar in SIGNALS[1:]:
            r = trade(px, bar)
            if r is not None:                 # the bug: we only get here because we know the day's ending
                buggy.append(r)
                later.append(r)
                break
    for name, x in (("honest", honest), ("buggy", buggy), ("buggy, later signals only", later)):
        x = np.array(x)
        print(f"{name:27s} {len(x):6d} trades  {x.mean():+.3f}R a trade  t = {x.mean() / x.std() * len(x) ** .5:+.1f}")


if __name__ == "__main__":
    main()
