"""Part A of the centre-bias test: distance of the stored best solutions from the box centre, from the stored jobs (no new training).
Normalised box: u = (x - lo)/(hi - lo) per dimension (log-scaled dims, log10_lr, are already searched in log10 space, so linear there = log scale).
Reported distance = RMS distance from the centre (0.5,...): sqrt(mean_d (u_d-0.5)^2). Uniform random points have expectation ~0.2887 (sqrt(1/12))."""
import os, sys, json, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
_HERE = os.path.dirname(os.path.abspath(__file__))
CB = os.path.abspath(os.environ.get("CB_DIR", os.path.join(_HERE, "..", "..", "results", "centre_bias")))  # results/centre_bias
OUT = CB
BOUNDS = {
    "lgbm": [(100, 1000), (-2.5, -0.7), (4, 256), (5, 400), (0.2, 1.0), (0.2, 1.0), (0.0, 100.0)],
    "xgb":  [(100, 1000), (-2.5, -0.7), (2, 10), (1, 100), (0.2, 1.0), (0.2, 1.0), (0.0, 100.0)],
}
BOUNDS["hurA"] = BOUNDS["lgbm"]; BOUNDS["hurB"] = BOUNDS["lgbm"]
PN = {"lgbm": ["n_estimators", "log10_lr", "num_leaves", "min_child_samples", "subsample", "colsample_bytree", "reg_lambda"],
      "xgb": ["n_estimators", "log10_lr", "max_depth", "min_child_weight", "subsample", "colsample_bytree", "reg_lambda"]}
PN["hurA"] = PN["hurB"] = PN["lgbm"]
NAME = dict(gwo="GWO", rand="Random", pso="PSO", de="DE", tpe="TPE", woa="WOA", cma="CMA-ES")
ORDER = ["gwo", "rand", "pso", "de", "tpe", "woa", "cma"]
rows = []; best_rows = []
nbad = 0
for src in ("orig_box",):
    for f in sorted(glob.glob(os.path.join(CB, src, "jobs", "*.json"))):
        j = json.load(open(f))
        if j["optimiser"] == "default":
            continue
        for k in (["hurA", "hurB"] if j["model"] == "hur" else [j["model"]]):
            b = np.array(BOUNDS[k], float); lo, hi = b[:, 0], b[:, 1]
            xs = np.array(j[f"{k}_x"], float); cu = np.array(j[f"{k}_curve"], float)
            assert xs.shape == (54, 7) and len(cu) == 54
            u = (xs - lo) / (hi - lo)
            if (u < -1e-9).any() or (u > 1 + 1e-9).any(): nbad += 1
            d = lambda a: float(np.sqrt(np.mean((a - 0.5) ** 2, axis=-1).mean()) if False else np.mean(np.sqrt(np.mean((a - 0.5) ** 2, axis=-1))))
            ib = int(np.argmin(cu))
            ub = u[ib]
            rows.append(dict(src=src, kind=k, opt=j["optimiser"], year=j["year"], seed=j["seed"],
                             d_init=d(u[:6]), d_best=d(ub[None]), d_all=d(u), d_after_init=d(u[6:]),
                             best_eval_index=ib + 1, best_fit=float(cu[ib]),
                             frac_on_edge=float(np.mean((u < 1e-9) | (u > 1 - 1e-9)))))
            for p, v in zip(PN[k], ub):
                best_rows.append(dict(kind=k, opt=j["optimiser"], year=j["year"], seed=j["seed"], param=p, u_best=float(v)))
            if j["optimiser"] == "gwo":
                pass
print("out-of-bounds jobs:", nbad)
R = pd.DataFrame(rows); BR = pd.DataFrame(best_rows)
os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
R.to_csv(os.path.join(OUT, "tables", "A_runs_distance.csv"), index=False)
print("rows", len(R), R.groupby(["kind", "opt"]).size().unstack())

# shared initial points check
chk = []
for kd in ["lgbm", "xgb", "hurA", "hurB"]:
    for s in (42, 43, 44):
        ini = {}
        for src in ("orig_box",):
            for f in glob.glob(os.path.join(CB, src, "jobs", "*_%d.json" % s)):
                j = json.load(open(f))
                mm = j["model"]
                if j["optimiser"] == "default" or f"{kd}_x" not in j: continue
                ini[(j["optimiser"], j["year"])] = np.array(j[f"{kd}_x"])[:6]
        ref = ini[("gwo", 2023)]
        for (o, y), a in ini.items():
            chk.append(dict(kind=kd, seed=s, opt=o, year=y, same_as_gwo2023=bool(np.allclose(a, ref))))
C = pd.DataFrame(chk); C.to_csv(os.path.join(OUT, "tables", "A_initial_points_check.csv"), index=False)
print(C.groupby("opt").same_as_gwo2023.agg(["sum", "count"]))

# table per method (mean over kinds/years/seeds), also per kind
agg = ["d_init", "d_best", "d_all", "d_after_init", "frac_on_edge"]
T1 = R.groupby("opt")[agg].mean().reindex(ORDER); T1.insert(0, "n_runs", R.groupby("opt").size().reindex(ORDER))
T1.index = [NAME[o] for o in T1.index]; T1.to_csv(os.path.join(OUT, "tables", "A_distance_by_method.csv"))
T2 = R.groupby(["kind", "opt"])[agg].mean(); T2 = T2.reindex(pd.MultiIndex.from_product([["lgbm", "hurA", "hurB", "xgb"], ORDER]))
T2.to_csv(os.path.join(OUT, "tables", "A_distance_by_kind_method.csv"))
print(T1.round(4)); print(T2.round(3))

# random baseline: uniform 7-d
rng = np.random.default_rng(0)
base = float(np.mean(np.sqrt(np.mean((rng.random((200000, 7)) - 0.5) ** 2, axis=1))))
print("uniform baseline mean RMS dist", base)

# best positions per dimension
BP = BR.groupby(["kind", "param"]).u_best.agg(median="median", q25=lambda s: s.quantile(.25), q75=lambda s: s.quantile(.75), n="size").reset_index()
BP["param"] = pd.Categorical(BP.param, categories=list(dict.fromkeys(PN["lgbm"] + PN["xgb"])), ordered=True)
BP = BP.sort_values(["kind", "param"]); BP.to_csv(os.path.join(OUT, "tables", "A_best_position_per_dim.csv"), index=False)
BPm = BR.groupby(["kind", "opt", "param"]).u_best.median().reset_index(); BPm.to_csv(os.path.join(OUT, "tables", "A_best_position_per_dim_by_method.csv"), index=False)
print(BP.round(3).to_string())
# fraction of best solutions within +-0.15 of the centre per dim, vs 0.30 expected under uniform
BR["near_centre"] = (BR.u_best - 0.5).abs() <= 0.15
print(BR.groupby(["kind", "param"]).near_centre.mean().unstack(0).round(2))

# paired test: is best closer to centre than initial?  per run
R["d_best_minus_init"] = R.d_best - R.d_init
print("mean d_best - d_init by method:\n", R.groupby("opt").d_best_minus_init.mean().reindex(ORDER).round(4))
# uniform null distribution of d for a single point and for 54 points
dsingle = np.sqrt(np.mean((rng.random((200000, 7)) - 0.5) ** 2, axis=1))
print("single uniform point: mean %.4f sd %.4f" % (dsingle.mean(), dsingle.std()))

# figure
fig, axs = plt.subplots(1, 3, figsize=(16, 4.3))
cols = dict(gwo="#d95f02", rand="#7f7f7f", pso="#1b9e77", de="#7570b3", tpe="#e7298a", woa="#66a61e", cma="#1f78b4")
x = np.arange(len(ORDER)); w = 0.27
for i, (c, lab) in enumerate([("d_init", "6 initial points"), ("d_best", "final best"), ("d_all", "all 54 evaluated")]):
    axs[0].bar(x + (i - 1) * w, [R[R.opt == o][c].mean() for o in ORDER], w, label=lab)
axs[0].axhline(base, color="k", ls="--", lw=1, label="uniform random (%.3f)" % base)
axs[0].set_xticks(x); axs[0].set_xticklabels([NAME[o] for o in ORDER], fontsize=8); axs[0].set_ylabel("RMS distance from box centre\n(normalised box)")
axs[0].legend(fontsize=7); axs[0].set_title("(a) distance from centre by method"); axs[0].grid(alpha=.3, axis="y")
for ax, kd, ttl in [(axs[1], "lgbm", "(b) best-solution position, LightGBM"), (axs[2], "hurB", "(c) best-solution position, Hurdle regressor")]:
    for dI, p in enumerate(PN["lgbm"]):
        v = BR[(BR.kind == kd) & (BR.param == p)].u_best.values
        ax.scatter(np.full(len(v), dI) + rng.uniform(-.2, .2, len(v)), v, s=5, alpha=.35, color="#555")
        ax.scatter([dI], [np.median(v)], marker="_", s=500, color="r", zorder=5)
    ax.axhline(0.5, color="b", ls="--", lw=1); ax.set_xticks(range(7)); ax.set_xticklabels(PN["lgbm"], rotation=30, ha="right", fontsize=8)
    ax.set_ylim(-.02, 1.02); ax.set_ylabel("normalised position (0-1)"); ax.set_title(ttl); ax.grid(alpha=.3, axis="y")
plt.tight_layout()
for e in ("png", "pdf"): plt.savefig(os.path.join(OUT, "figures", f"fig_e14_A_centre_distance.{e}"), dpi=200)
