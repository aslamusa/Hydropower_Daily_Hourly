"""Build shifted search boxes. Same width as original (in original units), shifted so the median best position (part A, all methods pooled)
moves to ~0.2 (even dimension index) or ~0.8 (odd index). Hard validity limits restrict the shift (box is moved back inside them, width kept)."""
import os, json
import numpy as np, pandas as pd
_HERE = os.path.dirname(os.path.abspath(__file__))
CB = os.path.abspath(os.environ.get("CB_DIR", os.path.join(_HERE, "..", "..", "results", "centre_bias")))  # results/centre_bias
OUT = CB
BOUNDS = [(100, 1000), (-2.5, -0.7), (4, 256), (5, 400), (0.2, 1.0), (0.2, 1.0), (0.0, 100.0)]
PN = ["n_estimators", "log10_lr", "num_leaves", "min_child_samples", "subsample", "colsample_bytree", "reg_lambda"]
# hard limits (x units): n_estimators 10..2000 (upper = compute cap), lr 1e-4..1, leaves >=2, min_child >=1, fractions 0.05..1, lambda >=0
HARD = [(10, 2000), (-4.0, 0.0), (2, 4096), (1, 5000), (0.05, 1.0), (0.05, 1.0), (0.0, 1e4)]
BP = pd.read_csv(os.path.join(OUT, "tables", "A_best_position_per_dim.csv"))
res = {}; rows = []
for kind in ("lgbm", "hurA", "hurB"):
    nb = []
    for d, (lo, hi) in enumerate(BOUNDS):
        w = hi - lo
        u = float(BP[(BP.kind == kind) & (BP.param == PN[d])]["median"].iloc[0])
        m = lo + u * w
        cands = []
        for t in ((0.2, 0.8) if d % 2 == 0 else (0.8, 0.2)):
            lo2 = m - t * w
            lo2 = min(max(lo2, HARD[d][0]), HARD[d][1] - w)
            pos = (m - lo2) / w
            cands.append((t, lo2, pos))
        pref = cands[0]
        if abs(pref[2] - pref[0]) <= 0.05:
            ch = pref
        else:
            ch = max(cands, key=lambda c: abs(c[2] - 0.5))
        t, lo2, pos = ch
        nb.append((float(lo2), float(lo2 + w)))
        rows.append(dict(kind=kind, param=PN[d], orig_lo=lo, orig_hi=hi, median_best_x=m, median_best_u_orig=u, target=t,
                         new_lo=lo2, new_hi=lo2 + w, median_best_u_new=pos, clipped_by_hard_limit=abs(pos - t) > 0.05,
                         shift_in_width_units=(lo2 - lo) / w))
    res[kind] = nb
json.dump(res, open(os.path.join(OUT, "shifted_bounds.json"), "w"), indent=1)
T = pd.DataFrame(rows); T.to_csv(os.path.join(OUT, "tables", "B_shifted_box_definition.csv"), index=False)
pd.set_option("display.width", 250); print(T.round(3).to_string())
