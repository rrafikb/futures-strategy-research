"""Generic prop-account simulator (19 Dec 2026).
One account = buy -> evaluation (0, 1 or 2 rounds) -> funded -> payouts, over a 252-trading-day horizon.
Trades, one per day at most: pts (result in points, net of slippage, before fees), worst (largest adverse move, pts),
best (largest favourable move, pts), sdp (stop distance, pts), kind (-1 stop, 1 target, 0 time exit, 9 no trade).
Size = clip(floor(risk / (sdp * $5)), 1, contract cap). Fee per micro round trip is per firm.
Drawdown types: 0 = EOD trailing (touch intraday breaches), 1 = intraday trailing (uses MFE), 2 = static.
Trailing floors stop at `lock` (profit level, e.g. +100 or 0).
DLL (soft): if the day's open loss reaches the DLL the position is flattened at -DLL (day continues next session).
Payout policy: withdraw the maximum allowed as soon as eligible.
"""
import numpy as np
from numba import njit, prange

PV = 5.0
# parameter indices
NAMES = ["e_rounds", "e_T", "e_M", "e_type", "e_lock", "e_dll", "e_cons", "e_mindays", "e_qd_w", "e_cap", "e_life",
         "price", "monthly", "act", "fixed_pay",
         "f_M", "f_type", "f_lock", "f_dll", "after_mode", "first_day", "gap", "nwin", "win_w", "buffer", "pct", "twice",
         "req_min", "after_min", "min_amt", "perp", "split", "pay_fee", "max_pay", "fee", "f_life"]
IX = {n: i for i, n in enumerate(NAMES)}


@njit(cache=True)
def _size(risk, sdp, cap):
    n = np.floor(risk / (sdp * PV))
    if n < 1: n = 1.
    if n > cap: n = cap
    return n


@njit(cache=True)
def _day(n, pts, worst, best, fee, dll):
    pnl = n * (pts * PV - fee)
    mae = -n * (worst * PV + fee)
    if mae > min(pnl, 0.): mae = min(pnl, 0.)
    mfe = n * best * PV
    if mfe < max(pnl, 0.): mfe = max(pnl, 0.)
    if dll > 0 and mae <= -dll:
        pnl = -dll; mae = -dll
    return pnl, mae, mfe


@njit(cache=True)
def life(P, G, C, K, SC, has, pts, worst, best, sdp, kind, risk_e, risk_f, H):
    """returns passed, pass_day, first_pay_day, n_pay, paid, cost"""
    cost = P[11]; t = 0
    rounds = int(P[0])
    pass_day = -1.
    # ---------------- evaluation rounds ----------------
    for r in range(rounds):
        bal = 0.; pk = 0.; hwm = 0.; bestd = 0.; nd = 0; start = t; ok = False
        while t < H:
            if P[12] > 0 and t > 0 and t % 21 == 0: cost += P[11]
            if P[10] > 0 and t - start >= P[10]: break
            if has[t]:
                n = _size(risk_e, sdp[t], P[9])
                pnl, mae, mfe = _day(n, pts[t], worst[t], best[t], P[34], P[5])
                typ = P[3]
                if typ == 2: floor = -P[2]
                elif typ == 0: floor = min(pk - P[2], P[4])
                else:
                    if kind[t] == -1: hwm = max(hwm, bal + mfe)
                    floor = min(hwm - P[2], P[4])
                if bal + mae <= floor:
                    t += 1; break
                if typ == 1: hwm = max(hwm, bal + mfe)
                bal += pnl
                if bal > pk: pk = bal
                if typ == 1 and bal > hwm: hwm = bal
                if pnl > bestd: bestd = pnl
                if pnl >= P[8]: nd += 1
            t += 1
            req = P[1]
            if P[6] > 0 and bestd / P[6] > req: req = bestd / P[6]
            if bal >= req and nd >= P[7]:
                ok = True; break
        if not ok:
            return 0., -1., -1., 0., 0., cost
    if rounds > 0:
        pass_day = t; cost += P[13]
    if P[14] > 0:   # fixed-payout challenge
        return 1., pass_day, t, 1., P[14] * P[31] - P[32], cost
    # ---------------- funded ----------------
    bal = 0.; pk = 0.; hwm = 0.; after = False; paid = 0.; npay = 0; first = -1.; fday = 0; last_pay = -1000
    cyc = 0.; bestc = 0.; beste = 0.; wins = 0; fstart = t
    while t < H:
        if P[35] > 0 and t - fstart >= P[35]: break
        fday += 1
        if has[t]:
            # scaling plan: SC = thr1, thr2, thr3, c0, c1, c2, c3
            cap = SC[3]
            if bal >= SC[0]: cap = SC[4]
            if bal >= SC[1]: cap = SC[5]
            if bal >= SC[2]: cap = SC[6]
            n = _size(risk_f, sdp[t], cap)
            pnl, mae, mfe = _day(n, pts[t], worst[t], best[t], P[34], P[18])
            typ = P[16]
            if after and P[19] == 0: floor = P[17]
            elif after and P[19] == 1: floor = 0.
            elif typ == 2: floor = -P[15]
            elif typ == 0: floor = min(pk - P[15], P[17])
            else:
                if kind[t] == -1: hwm = max(hwm, bal + mfe)
                floor = min(hwm - P[15], P[17])
            if bal + mae <= floor: break
            if typ == 1: hwm = max(hwm, bal + mfe)
            bal += pnl; cyc += pnl
            if bal > pk: pk = bal
            if typ == 1 and bal > hwm: hwm = bal
            if pnl > bestc: bestc = pnl
            if pnl > beste: beste = pnl
            if pnl >= P[23]: wins += 1
        t += 1
        # ---- payout check (end of day) ----
        k = min(npay, 5)
        if fday < P[20] or (t - last_pay) < P[21] or wins < P[22]: continue
        if cyc < G[k]: continue
        if K[k] > 0 and (cyc <= 0 or bestc > K[k] * cyc): continue
        if P[30] > 0 and (cyc <= 0 or beste > P[30] * cyc): continue
        if P[27] > 0 and bal < P[27]: continue
        avail = C[k]
        if P[24] > 0: avail = min(avail, bal - P[24])
        if P[25] > 0: avail = min(avail, P[25] * bal)
        if P[26] > 0: avail = min(avail, 2 * cyc)
        if P[28] > 0: avail = min(avail, bal - P[28])
        # never withdraw into the floor that applies after the payout
        if P[19] == 0: nf = P[17]
        elif P[19] == 1: nf = 0.
        elif P[16] == 2: nf = -P[15]
        elif P[16] == 0: nf = min(pk - P[15], P[17])
        else: nf = min(hwm - P[15], P[17])
        avail = min(avail, bal - nf - 50., bal)
        if avail < P[29]: continue
        paid += avail * P[31] - P[32]; bal -= avail; npay += 1; last_pay = t
        if first < 0: first = t
        cyc = 0.; bestc = 0.; wins = 0
        if P[19] <= 1: after = True
        if P[33] > 0 and npay >= P[33]: break
    return 1. if rounds > 0 else 1., pass_day, first, float(npay), paid, cost


@njit(cache=True, parallel=True)
def run_many(P, G, C, K, SC, IDX, has, pts, worst, best, sdp, kind, risk_e, risk_f):
    N, H = IDX.shape
    out = np.empty((N, 6))
    for i in prange(N):
        ii = IDX[i]
        r = life(P, G, C, K, SC, has[ii], pts[ii], worst[ii], best[ii], sdp[ii], kind[ii], risk_e, risk_f, H)
        for j in range(6): out[i, j] = r[j]
    return out


def to_arrays(acc):
    P = np.zeros(len(NAMES))
    d = dict(e_rounds=1, e_type=0, e_lock=100, e_dll=0, e_cons=0, e_mindays=1, e_qd_w=-1e9, e_cap=40, e_life=0,
             monthly=0, act=0, fixed_pay=0, f_type=0, f_lock=100, f_dll=0, after_mode=2, first_day=1, gap=1, nwin=0,
             win_w=-1e9, buffer=0, pct=0, twice=0, req_min=0, after_min=0, min_amt=0, perp=0, split=.9, pay_fee=0,
             max_pay=0, fee=1.22, f_life=0)
    d.update({k: v for k, v in acc.items() if k in IX})
    for k, v in d.items(): P[IX[k]] = v
    def arr6(x, default):
        if x is None: x = default
        if np.isscalar(x): x = [x]
        x = list(x) + [x[-1]] * (6 - len(x)); return np.array(x[:6], float)
    G = arr6(acc.get("goal"), -1e9)
    C = arr6(acc.get("cap"), 1e9)
    K = arr6(acc.get("cons_cyc"), 0.)
    sc = acc.get("scale", None)
    fc = acc.get("f_cap", acc.get("e_cap", 40))
    SC = np.array([1e12, 1e12, 1e12, fc, fc, fc, fc], float) if sc is None else np.array(sc, float)
    return P, G, C, K, SC
