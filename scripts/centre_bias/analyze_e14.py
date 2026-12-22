import os, json, glob
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
_HERE = os.path.dirname(os.path.abspath(__file__))
CB = os.path.abspath(os.environ.get("CB_DIR", os.path.join(_HERE, "..", "..", "results", "centre_bias")))  # results/centre_bias
OUT = CB; TB = os.path.join(OUT, "tables")
YEARS = (2023, 2024, 2025); SEEDS = (42, 43, 44)
MODELS = [("lgbm", "LightGBM"), ("hur", "Hurdle-EV")]
OPTS = ["gwo", "rand", "pso", "de", "tpe", "woa", "cma"]
NAME = dict(gwo="GWO", rand="Random", pso="PSO", de="DE", tpe="TPE", woa="WOA", cma="CMA-ES")
DIRS = {"orig": [os.path.join(CB, "orig_box")], "shift": [os.path.join(CB, "shifted_box")]}   # each holds jobs/ and preds/ (preds not shipped, see README)


def jobpath(box, m, o, y, s, kind, ext):
    for d in DIRS[box]:
        p = os.path.join(d, kind, f"{m}_{o}_{y}_{s}.{ext}")
        if os.path.exists(p): return p
    return None


rows = []
for box in DIRS:
    for m, _ in MODELS:
        for o in OPTS:
            for y in YEARS:
                for s in SEEDS:
                    p = jobpath(box, m, o, y, s, "jobs", "json")
                    if p is None: rows.append(dict(box=box, model=m, opt=o, year=y, seed=s, missing=True)); continue
                    j = json.load(open(p))
                    r = dict(box=box, model=m, opt=o, year=y, seed=s, missing=False, test_RMSE=j["test_RMSE"], val_RMSE=j["val_RMSE"],
                             n_fail=sum(j.get(k, 0) for k in j if k.endswith("_n_fail")), sec=j["sec"])
                    for k in ("lgbm", "hurA", "hurB"):
                        if f"{k}_best_fit" in j: r[f"{k}_best_fit"] = j[f"{k}_best_fit"]
                    rows.append(r)
R = pd.DataFrame(rows); print("missing:", int(R.missing.sum()), "rows", len(R)); R = R[~R.missing].drop(columns="missing")
R.to_csv(os.path.join(TB, "B_runs_all.csv"), index=False)
print(R.groupby(["box", "model", "opt"]).size().unstack())


def daysq(box, m, o, y, s):
    d = pd.read_csv(jobpath(box, m, o, y, s, "preds", "csv.gz"), index_col=0, parse_dates=True)
    return ((d.pred - d.y) ** 2).groupby(d.index.floor("D")).mean().values


cache = {}
def dq(box, m, o, y, s):
    k = (box, m, o, y, s)
    if k not in cache: cache[k] = daysq(*k)
    return cache[k]


def rm(a): return np.sqrt(a.mean())


def boot(m, pairs, nrep=2000, seed=0):
    """pairs: list of (box, oa, ob). returns dict name-> (point, lo, hi) for each pair's diff RMSE(oa)-RMSE(ob), plus diff-in-diff (pair1 - pair0) if two pairs.
    7-day circular blocks, same start indices for all arms of a given year (all arms share the same test days), seed-averaged, mean over 3 years."""
    rng = np.random.default_rng(seed)
    n = {y: len(dq(pairs[0][0], m, pairs[0][1], y, 42)) for y in YEARS}
    D = [[] for _ in pairs]; pts = []
    for (box, oa, ob) in pairs:
        pts.append(np.mean([np.mean([rm(dq(box, m, oa, y, s)) - rm(dq(box, m, ob, y, s)) for y in YEARS]) for s in SEEDS]))
    for _ in range(nrep):
        ixs = {}
        for y in YEARS:
            nb = int(np.ceil(n[y] / 7)); st = rng.integers(0, n[y], nb)
            ixs[y] = ((st[:, None] + np.arange(7)[None, :]) % n[y]).reshape(-1)[:n[y]]
        for i, (box, oa, ob) in enumerate(pairs):
            D[i].append(np.mean([np.mean([rm(dq(box, m, oa, y, s)[ixs[y]]) - rm(dq(box, m, ob, y, s)[ixs[y]]) for s in SEEDS]) for y in YEARS]))
    D = [np.array(d) for d in D]
    out = [(pts[i], np.percentile(D[i], 2.5), np.percentile(D[i], 97.5)) for i in range(len(pairs))]
    if len(pairs) == 2:
        dd = D[1] - D[0]; out.append((pts[1] - pts[0], np.percentile(dd, 2.5), np.percentile(dd, 97.5)))
    return out


# ---- table 1: summary orig vs shift
S = []
for m, mn in MODELS:
    for o in OPTS:
        a = R[(R.box == "orig") & (R.model == m) & (R.opt == o)]; b = R[(R.box == "shift") & (R.model == m) & (R.opt == o)]
        if a.empty or b.empty: continue
        S.append(dict(model=mn, optimiser=NAME[o], n_orig=len(a), n_shift=len(b), RMSE_orig=a.test_RMSE.mean(), RMSE_shift=b.test_RMSE.mean(),
                      shift_minus_orig=b.test_RMSE.mean() - a.test_RMSE.mean(),
                      sd_orig=a.groupby("year").test_RMSE.std(ddof=1).mean(), sd_shift=b.groupby("year").test_RMSE.std(ddof=1).mean(),
                      val_orig=a.val_RMSE.mean(), val_shift=b.val_RMSE.mean(), val_shift_minus_orig=b.val_RMSE.mean() - a.val_RMSE.mean(),
                      nfail_orig=int(a.n_fail.sum()), nfail_shift=int(b.n_fail.sum())))
S = pd.DataFrame(S); S.to_csv(os.path.join(TB, "B_summary_orig_vs_shift.csv"), index=False)
# per-year
PY = R.groupby(["model", "opt", "box", "year"]).test_RMSE.mean().unstack("year").reset_index(); PY.to_csv(os.path.join(TB, "B_test_rmse_per_year.csv"), index=False)
# hurdle components validation
HC = R[R.model == "hur"].groupby(["opt", "box"])[["hurA_best_fit", "hurB_best_fit", "val_RMSE"]].mean().unstack("box"); HC.to_csv(os.path.join(TB, "B_hurdle_val_components.csv"))
LC = R[R.model == "lgbm"].groupby(["opt", "box"])[["lgbm_best_fit"]].mean().unstack("box"); LC.to_csv(os.path.join(TB, "B_lgbm_val_cv.csv"))

# ---- ranks
RK = []
for m, mn in MODELS:
    d = S[S.model == mn].copy()
    d["rank_orig"] = d.RMSE_orig.rank(); d["rank_shift"] = d.RMSE_shift.rank()
    from scipy.stats import spearmanr, kendalltau
    rho = spearmanr(d.RMSE_orig, d.RMSE_shift)[0]
    RK.append(d[["model", "optimiser", "RMSE_orig", "rank_orig", "RMSE_shift", "rank_shift"]].assign(spearman_rho=rho))
RK = pd.concat(RK); RK.to_csv(os.path.join(TB, "B_ranking.csv"), index=False)

# ---- paired bootstraps
P = []
for m, mn in MODELS:
    for o in [x for x in OPTS if x != "gwo"]:
        ref = "gwo"
        res = boot(m, [("orig", "gwo", o), ("shift", "gwo", o)])
        for tag, r in zip(("original", "shifted", "shifted minus original"), res):
            P.append(dict(model=mn, comparison=f"GWO - {NAME[o]}", box=tag, diff=r[0], ci_lo=r[1], ci_hi=r[2], excludes_zero=bool(r[1] > 0 or r[2] < 0)))
        print(mn, o, [round(float(r[0]), 4) for r in res], flush=True)
P = pd.DataFrame(P); P.to_csv(os.path.join(TB, "B_paired_gwo_vs_others.csv"), index=False)
# method vs method inside the same box: shifted-vs-original effect for each method (same method, different box)
BX = []
for m, mn in MODELS:
    for o in OPTS:
        n = {y: len(dq("orig", m, o, y, 42)) for y in YEARS}
        rng = np.random.default_rng(1); D = []
        for _ in range(2000):
            t = []
            for y in YEARS:
                nb = int(np.ceil(n[y] / 7)); st = rng.integers(0, n[y], nb); ix = ((st[:, None] + np.arange(7)[None, :]) % n[y]).reshape(-1)[:n[y]]
                t.append(np.mean([rm(dq("shift", m, o, y, s)[ix]) - rm(dq("orig", m, o, y, s)[ix]) for s in SEEDS]))
            D.append(np.mean(t))
        pt = np.mean([np.mean([rm(dq("shift", m, o, y, s)) - rm(dq("orig", m, o, y, s)) for y in YEARS]) for s in SEEDS])
        BX.append(dict(model=mn, optimiser=NAME[o], shift_minus_orig=pt, ci_lo=np.percentile(D, 2.5), ci_hi=np.percentile(D, 97.5)))
BX = pd.DataFrame(BX); BX.to_csv(os.path.join(TB, "B_box_effect_per_method.csv"), index=False)
pd.set_option("display.width", 250)
print(S.round(4).to_string(index=False)); print(RK.round(4).to_string(index=False)); print(P.round(4).to_string(index=False)); print(BX.round(4).to_string(index=False))

# ---- figure
cols = dict(gwo="#d95f02", rand="#7f7f7f", pso="#1b9e77", de="#7570b3", tpe="#e7298a", woa="#66a61e", cma="#1f78b4")
fig, axs = plt.subplots(1, 3, figsize=(16, 4.2))
for ax, (m, mn) in zip(axs[:2], MODELS):
    for i, o in enumerate(OPTS):
        a = R[(R.box == "orig") & (R.model == m) & (R.opt == o)].test_RMSE; b = R[(R.box == "shift") & (R.model == m) & (R.opt == o)].test_RMSE
        ax.scatter(np.full(len(a), i - .17) + np.random.default_rng(i).uniform(-.08, .08, len(a)), a, s=10, color=cols[o], alpha=.5)
        ax.scatter(np.full(len(b), i + .17) + np.random.default_rng(i + 9).uniform(-.08, .08, len(b)), b, s=10, color=cols[o], alpha=.5, marker="s")
        ax.plot([i - .3, i - .05], [a.mean()] * 2, "k", lw=2); ax.plot([i + .05, i + .3], [b.mean()] * 2, "k", lw=2)
    ax.set_xticks(range(len(OPTS))); ax.set_xticklabels([NAME[o] for o in OPTS], fontsize=8); ax.set_title(f"{mn}: original (circles, left) vs shifted box (squares, right)", fontsize=9)
    ax.grid(alpha=.3, axis="y"); ax.set_ylabel("test RMSE (MW)")
d = P[P.box != "shifted minus original"]
ypos = 0; yt = []; yl = []
for mn in ("LightGBM", "Hurdle-EV"):
    for o in [x for x in OPTS if x != "gwo"]:
        for bx, c, off in (("original", "#444", -.12), ("shifted", "#d95f02", .12)):
            r = d[(d.model == mn) & (d.comparison == f"GWO - {NAME[o]}") & (d.box == bx)].iloc[0]
            axs[2].errorbar(r["diff"], ypos + off, xerr=[[r["diff"] - r.ci_lo], [r.ci_hi - r["diff"]]], fmt="o", color=c, ms=4, capsize=2)
        yt.append(ypos); yl.append(f"{mn[:4]}: vs {NAME[o]}"); ypos += 1
axs[2].axvline(0, color="k", lw=1); axs[2].set_yticks(yt); axs[2].set_yticklabels(yl, fontsize=7); axs[2].invert_yaxis()
axs[2].set_xlabel("GWO minus other (MW), negative = GWO better\n(grey: original box, orange: shifted box; 95% block bootstrap)"); axs[2].grid(alpha=.3, axis="x")
plt.tight_layout()
for e in ("png", "pdf"): plt.savefig(os.path.join(OUT, "figures", f"fig_e14_B_shift_comparison.{e}"), dpi=200)
