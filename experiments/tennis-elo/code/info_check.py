"""Does Elo add information beyond Pinnacle's price? Logit(y) ~ a*logit(p_pin) + b*logit(p_elo). b ~ 0 => no extra info."""
import sys, numpy as np, pandas as pd
sys.argv = ['x', sys.argv[1]]
import elo_bt as E
import statsmodels.api as sm
d = E.load(); P, eW, eL = E.run_elo(d)
r = {'atp': (0.5, 0.8), 'wta': (0.25, 0.8)}[E.TOUR]
p = P[r]; ok = (d.Comment != 'Walkover') & d.PSW.notna() & d.PSL.notna() & (eW >= 20) & (eL >= 20)
pin = (1/d.PSW)/(1/d.PSW + 1/d.PSL)
rng = np.random.default_rng(1); flip = rng.random(len(d)) < .5
y = np.where(flip, 0, 1); pp = np.where(flip, 1-pin, pin); pe = np.where(flip, 1-p, p)
lg = lambda x: np.log(np.clip(x, 1e-6, 1-1e-6)/(1-np.clip(x, 1e-6, 1-1e-6)))
for nm, m in [('train', d.year.between(*E.TRAIN)), ('test', d.year >= E.TEST_START)]:
    mm = (ok & m).values
    X = np.column_stack([lg(pp[mm]), lg(pe[mm])])
    f = sm.Logit(y[mm], X).fit(disp=0)
    print(E.TOUR, nm, 'n=', mm.sum(), 'coef pin, elo =', f.params.round(3), 't =', f.tvalues.round(2))
