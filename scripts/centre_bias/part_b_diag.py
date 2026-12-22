"""Part B diagnostics: where do the methods search/end in the shifted box (shifted-box normalised coordinates) and pooled validation cost of the shift."""
import os, json, glob
import numpy as np, pandas as pd
_HERE = os.path.dirname(os.path.abspath(__file__))
CB = os.path.abspath(os.environ.get("CB_DIR", os.path.join(_HERE, "..", "..", "results", "centre_bias")))  # results/centre_bias
OUT = CB; TB = os.path.join(OUT, "tables")
SB = json.load(open(os.path.join(OUT, "shifted_bounds.json")))
PN = ["n_estimators", "log10_lr", "num_leaves", "min_child_samples", "subsample", "colsample_bytree", "reg_lambda"]
NAME = dict(gwo="GWO", rand="Random", pso="PSO", de="DE", tpe="TPE", woa="WOA", cma="CMA-ES")
rows = []; brows = []
for f in glob.glob(os.path.join(OUT, "shifted_box", "jobs", "*.json")):
    j = json.load(open(f))
    for k in (["hurA", "hurB"] if j["model"] == "hur" else ["lgbm"]):
        lo, hi = np.array(SB[k], float).T
        xs = np.array(j[f"{k}_x"]); cu = np.array(j[f"{k}_curve"]); assert xs.shape == (54, 7)
        assert (xs >= lo - 1e-9).all() and (xs <= hi + 1e-9).all()
        u = (xs - lo) / (hi - lo); ib = int(np.argmin(cu))
        dd = lambda a: float(np.mean(np.sqrt(np.mean((a - 0.5) ** 2, axis=-1))))
        rows.append(dict(kind=k, opt=j["optimiser"], year=j["year"], seed=j["seed"], d_init=dd(u[:6]), d_best=dd(u[ib][None]), d_all=dd(u), d_after_init=dd(u[6:]),
                         frac_on_edge=float(np.mean((u < 1e-9) | (u > 1 - 1e-9)))))
        for p, v in zip(PN, u[ib]): brows.append(dict(kind=k, opt=j["optimiser"], param=p, u_best=float(v)))
R = pd.DataFrame(rows); B = pd.DataFrame(brows)
O = ["gwo", "rand", "pso", "de", "tpe", "woa", "cma"]
T = R.groupby("opt")[["d_init", "d_best", "d_all", "d_after_init", "frac_on_edge"]].mean().reindex(O); T.index = [NAME[o] for o in T.index]
T.to_csv(os.path.join(TB, "B_distance_by_method_shifted_box.csv")); print(T.round(4))
# original box, same two model families (lgbm, hurA, hurB), for side-by-side
A = pd.read_csv(os.path.join(TB, "A_runs_distance.csv")); A = A[A.kind.isin(["lgbm", "hurA", "hurB"])]
TA = A.groupby("opt")[["d_init", "d_best", "d_all", "d_after_init", "frac_on_edge"]].mean().reindex(O); TA.index = [NAME[o] for o in O]
TA.to_csv(os.path.join(TB, "B_distance_by_method_original_box_same_kinds.csv")); print(TA.round(4))
M = B.groupby(["kind", "param"]).u_best.median().unstack(0).reindex(PN); M.to_csv(os.path.join(TB, "B_best_position_median_shifted_box.csv")); print(M.round(3))
# pooled cost of the shift in validation score
Rr = pd.read_csv(os.path.join(TB, "B_runs_all.csv"))
V = Rr.groupby(["model", "box"]).val_RMSE.agg(["mean", "std", "count"]).unstack("box"); print(V.round(4))
pm = Rr.pivot_table(index=["model", "opt", "year", "seed"], columns="box", values="val_RMSE").reset_index()
pm["d"] = pm["shift"] - pm["orig"]
out = []
for m, g in pm.groupby("model"):
    byyear = g.groupby(["opt", "year"]).d.mean()   # average the 3 seeds
    # best (min) over 54 evaluations per method: mean diff across all 63 runs; sd across runs; fraction worse
    out.append(dict(model=m, mean_val_diff=g.d.mean(), sd=g.d.std(), se=g.d.std() / np.sqrt(len(g)), frac_runs_worse=float((g.d > 0).mean()), n=len(g)))
    # paired-by-cell (same method, year, seed) -- seeds shared initial normalised points
V2 = pd.DataFrame(out); V2.to_csv(os.path.join(TB, "B_validation_cost_of_shift.csv"), index=False); print(V2.round(4))
# per-component for hurdle
pc = Rr[Rr.model == "hur"].groupby("box")[["hurA_best_fit", "hurB_best_fit"]].mean(); print(pc.round(4)); pc.to_csv(os.path.join(TB, "B_hurdle_components_by_box.csv"))
# first-6-points best vs final: improvement achieved
R.to_csv(os.path.join(TB, "B_runs_distance_shifted_box.csv"), index=False)
