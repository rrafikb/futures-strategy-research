"""Tennis surface-Elo betting backtest. See ../PREREG.md. Usage: python elo_bt.py atp|wta"""
import sys, glob, json, numpy as np, pandas as pd
from collections import defaultdict
TOUR = sys.argv[1] if len(sys.argv) > 1 else 'atp'
import os
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if TOUR == 'atp':
    WARM_END, TRAIN = 2009, (2010, 2022)
else:
    WARM_END, TRAIN = 2019, (2020, 2022)   # WTA: 2020-22 doubles as warm-up+train (weak)
TEST_START = 2023
WS, SS = [0, .25, .5, .75, 1], [.8, 1.0, 1.2]
THS = [0.0, 0.03, 0.05, 0.10]

def load():
    fs = sorted(glob.glob(f'{BASE}/data/{TOUR}/*.csv'))
    d = pd.concat([pd.read_csv(f, encoding='latin1', low_memory=False) for f in fs], ignore_index=True)
    d['Date'] = pd.to_datetime(d['Date'], format='mixed', errors='coerce')
    d = d.dropna(subset=['Date', 'Winner', 'Loser']).copy()
    d['Winner'] = d.Winner.str.strip(); d['Loser'] = d.Loser.str.strip()
    if 'Series' not in d and 'Tier' in d: d['Series'] = d['Tier']
    d['surf'] = d.Surface.replace({'Carpet': 'Hard'})
    d = d.drop_duplicates(subset=['Date', 'Tournament', 'Winner', 'Loser'])
    d = d.sort_values('Date', kind='stable').reset_index(drop=True)
    d['year'] = d.Date.dt.year
    for c in ['B365W','B365L','PSW','PSL','MaxW','MaxL','AvgW','AvgL','WRank','LRank']:
        d[c] = pd.to_numeric(d.get(c), errors='coerce')
    return d

def run_elo(d):
    """returns p(winner wins) per variant, plus experience counts"""
    n = len(d); P = {}
    expW = np.zeros(n); expL = np.zeros(n)
    for s in SS:
        R = defaultdict(lambda: 1500.); RS = defaultdict(lambda: 1500.)
        N = defaultdict(int); NS = defaultdict(int)
        pw = {w: np.zeros(n) for w in WS}
        for i, (a, b, sf, ser, com) in enumerate(zip(d.Winner, d.Loser, d.surf, d.Series, d.Comment)):
            ra, rb, rsa, rsb = R[a], R[b], RS[(a, sf)], RS[(b, sf)]
            for w in WS:
                x = w*(rsa-rsb) + (1-w)*(ra-rb)
                pw[w][i] = 1/(1+10**(-x/400))
            if s == 1.0: expW[i], expL[i] = N[a], N[b]
            if com == 'Walkover': continue
            m = 1.1 if ser == 'Grand Slam' else 1.0
            e = 1/(1+10**(-(ra-rb)/400)); es = 1/(1+10**(-(rsa-rsb)/400))
            ka, kb = s*m*250/(N[a]+5)**.4, s*m*250/(N[b]+5)**.4
            ksa, ksb = s*m*250/(NS[(a,sf)]+5)**.4, s*m*250/(NS[(b,sf)]+5)**.4
            R[a] += ka*(1-e); R[b] -= kb*(1-e)
            RS[(a,sf)] += ksa*(1-es); RS[(b,sf)] -= ksb*(1-es)
            N[a] += 1; N[b] += 1; NS[(a,sf)] += 1; NS[(b,sf)] += 1
        for w in WS: P[(w, s)] = pw[w]
    return P, expW, expL

def bets(d, p, th, src, mask, comm=None):
    """Return per-bet DataFrame. p = prob winner wins. Bets placed on either side."""
    if src == 'BF':
        iw, il = 1/d.PSW, 1/d.PSL; ov = iw+il
        oW, oL = ov/iw, ov/il    # fair odds
    else:
        oW, oL = d[src+'W'], d[src+'L']
    fairW = (1/d.PSW + 1/d.PSL)/(1/d.PSW)  # Pinnacle no-vig fair odds for winner
    fairL = (1/d.PSW + 1/d.PSL)/(1/d.PSL)
    out = []
    for side in ('W', 'L'):
        pm = p if side == 'W' else 1-p
        o = oW if side == 'W' else oL
        fair = fairW if side == 'W' else fairL
        ok = mask & o.notna() & fair.notna() & (o > 1) & (o <= 5.0) & (pm*o - 1 > th)
        won = (side == 'W')
        ret = np.where(won, (o-1)*(1-(comm or 0)), -1.0)
        df = pd.DataFrame({'i': d.index[ok], 'date': d.Date[ok], 'odds': o[ok], 'p': pm[ok],
                           'ret': ret[ok.values], 'clv': (o/fair - 1)[ok], 'series': d.Series[ok],
                           'minrank': np.fmax(d.WRank, d.LRank)[ok]})
        out.append(df)
    b = pd.concat(out).sort_values('date', kind='stable')
    # one bet per match max (can't have edge on both sides unless odds very wrong; keep the larger edge)
    b['edge'] = b.p*b.odds - 1
    b = b.sort_values('edge', ascending=False).drop_duplicates('i').sort_values(['date', 'i'])
    return b

def boot(r, B=5000, seed=0):
    rng = np.random.default_rng(seed); r = np.asarray(r)
    if len(r) < 5: return (np.nan, np.nan)
    m = rng.choice(r, (B, len(r))).mean(1); return tuple(np.percentile(m, [2.5, 97.5]))

def summ(b):
    if len(b) == 0: return dict(n=0)
    r = b.ret.values; lo, hi = boot(r)
    t = r.mean()/(r.std(ddof=1)/np.sqrt(len(r))) if len(r) > 2 else np.nan
    return dict(n=len(r), roi=round(r.mean()*100, 2), ci_lo=round(lo*100, 2), ci_hi=round(hi*100, 2),
                t=round(t, 2), clv=round(b.clv.mean()*100, 2), avg_odds=round(b.odds.mean(), 2),
                hit=round((r > 0).mean()*100, 1))

def bankroll(b, start, mode, seed=None):
    r = b.ret.values; p = b.p.values; o = b.odds.values
    if seed is not None:
        idx = np.random.default_rng(seed).permutation(len(r)); r, p, o = r[idx], p[idx], o[idx]
    bk = start; peak = start; mdd = 0; path = [bk]
    for ri, pi, oi in zip(r, p, o):
        if mode == 'flat': st = min(5.0, bk)
        else:
            f = max(0, (pi*oi-1)/(oi-1)) * 0.25; st = min(f, 0.05)*bk
        bk += st*ri; peak = max(peak, bk); mdd = max(mdd, (peak-bk)/peak); path.append(bk)
        if bk <= 1: break
    return bk, mdd, path

if __name__ == '__main__':
    os.makedirs(f'{BASE}/results', exist_ok=True)
    d = load(); P, eW, eL = run_elo(d)
    exp_ok = (eW >= 20) & (eL >= 20)
    tr = d.year.between(*TRAIN).values; te = (d.year >= TEST_START).values
    hasPS = d.PSW.notna() & d.PSL.notna() & (d.Comment != 'Walkover')
    res = {'tour': TOUR, 'n_matches': len(d), 'variants_tried': 0}
    # 1. Elo variant by train log-loss
    ll = {}
    m = tr & hasPS.values & exp_ok
    for k, p in P.items():
        pp = np.clip(p[m], 1e-6, 1-1e-6); ll[k] = -np.mean(np.log(pp))
    res['variants_tried'] += len(ll)
    best = min(ll, key=ll.get); res['elo_ll_train'] = {f'w{k[0]}_s{k[1]}': round(v, 4) for k, v in ll.items()}
    res['best_elo'] = dict(w=best[0], s=best[1])
    p = P[best]
    # accuracy vs Pinnacle
    for nm, mk in [('train', tr), ('test', te)]:
        mm = mk & hasPS.values & exp_ok
        pin = (1/d.PSW / (1/d.PSW + 1/d.PSL)).values[mm]
        pe = np.clip(p[mm], 1e-6, 1-1e-6)
        res[f'acc_{nm}'] = dict(n=int(mm.sum()), elo_logloss=round(-np.mean(np.log(pe)), 4),
                               pin_logloss=round(-np.mean(np.log(pin)), 4),
                               elo_brier=round(np.mean((1-pe)**2), 4), pin_brier=round(np.mean((1-pin)**2), 4))
    # 2. thresholds on train
    rows = []
    base = (d.Comment != 'Walkover').values & exp_ok
    for th in THS:
        for src in ['B365', 'PS', 'Max', 'Avg', 'BF']:
            for comm in ([None] if src != 'BF' else [0.02, 0.05]):
                for nm, mk in [('train', tr), ('test', te)]:
                    b = bets(d, p, th, src, pd.Series(base & mk, index=d.index), comm)
                    s = summ(b); s.update(period=nm, th=th, src=src + ('' if comm is None else f'_{int(comm*100)}%'))
                    rows.append(s)
    res['variants_tried'] += len(THS)
    tab = pd.DataFrame(rows)
    tab.to_csv(f'{BASE}/results/{TOUR}_rules.csv', index=False)
    trAvg = tab[(tab.period == 'train') & (tab.src == 'Avg')]
    th_best = float(trAvg.sort_values('roi', ascending=False).th.iloc[0])
    res['chosen_threshold'] = th_best
    res['train_avg_rows'] = trAvg.to_dict('records')
    # 3. primary test
    prim = {}
    for src, comm in [('Max', None), ('Avg', None), ('B365', None), ('PS', None), ('BF', 0.02), ('BF', 0.05)]:
        b = bets(d, p, th_best, src, pd.Series(base & te, index=d.index), comm)
        key = src + ('' if comm is None else f'_{int(comm*100)}%')
        prim[key] = summ(b)
        if src == 'Max': bmax = b
        if src == 'Avg': bavg = b
    res['test_primary'] = prim
    # 4. subgroups (small-event proxies) at Max odds, test
    sub = {}
    for nm, f in [('ATP250/WTA250-ish', bmax.series.isin(['ATP250', 'International', 'WTA250'])),
                  ('big events', ~bmax.series.isin(['ATP250', 'International', 'WTA250'])),
                  ('a player ranked >100', bmax.minrank > 100), ('both top100', bmax.minrank <= 100),
                  ('odds<2', bmax.odds < 2), ('odds>=2', bmax.odds >= 2)]:
        sub[nm] = summ(bmax[f.values])
    res['test_subgroups_max'] = sub
    res['variants_tried'] += len(sub)
    # 5. bankrolls on Avg-odds test bets (realistic: you won't always get the max price)
    bk = {}
    for start in [200, 300, 500]:
        for mode in ['flat', 'qkelly']:
            for nm, bb in [('Avg', bavg), ('Max', bmax)]:
                fin, mdd, _ = bankroll(bb, start, mode)
                sims = [bankroll(bb, start, mode, seed=s) for s in range(1000)]
                fins = np.array([x[0] for x in sims]); mdds = np.array([x[1] for x in sims])
                bk[f'{nm}_{mode}_{start}'] = dict(final=round(fin, 1), maxdd_pct=round(mdd*100, 1),
                    shuffled_final_p5_p50_p95=[round(x, 1) for x in np.percentile(fins, [5, 50, 95])],
                    shuffled_maxdd_median_pct=round(np.median(mdds)*100, 1),
                    p_lose_half=round((fins < start/2).mean(), 3))
    res['bankroll'] = bk
    bavg.to_csv(f'{BASE}/results/{TOUR}_test_bets_avg.csv', index=False)
    json.dump(res, open(f'{BASE}/results/{TOUR}_summary.json', 'w'), indent=1, default=float)
    print(json.dumps({k: v for k, v in res.items() if k not in ('train_avg_rows', 'elo_ll_train')}, indent=1, default=float))
