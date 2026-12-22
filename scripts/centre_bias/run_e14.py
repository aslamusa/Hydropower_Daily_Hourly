"""Runner of the centre-bias (shifted-box) test: 54-evaluation searches (GWO, random, PSO, DE, TPE, WOA, CMA-ES) for LightGBM and the Hurdle-EV trees in scenario S3, test years 2023-2025, search seeds 42-44.
Needs the authors' internal modules hes_v2 and hes_lib (not in this repository), pointed to by the environment variable HES_ROOT. Set E14_BOX=orig|shift and E14_OUT=<output folder>; usage: python run_e14.py --workers N --opts gwo,rand --seeds 42,43,44"""
import os, sys, json, time, argparse
ROOT = os.environ["HES_ROOT"]   # root of the authors' internal project that provides hes_v2 and hes_lib (NOT included in this repository)
_HERE = os.path.dirname(os.path.abspath(__file__))
os.environ["HES_ROOT"] = ROOT

os.environ.setdefault("HES_THREADS", "2"); os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"; sys.dont_write_bytecode = True
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(ROOT)
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
SCEN = "S3"
BOX = os.environ.get("E14_BOX", "shift")   # orig | shift
OUT = os.environ["E14_OUT"]
YEARS = (2023, 2024, 2025)
_D = {}


def D_():
    if "D" not in _D:
        import hes_v2 as V
        V.XGB_DEVICE = "cpu"
        if BOX == "shift":
            sb = json.load(open(os.path.join(_HERE, "..", "..", "results", "centre_bias", "shifted_bounds.json")))
            for k, b in sb.items():
                V.BOUNDS[k] = [tuple(v) for v in b]
        _D["V"] = V; _D["D"] = V.load_data()
    return _D["V"], _D["D"]


def hourly_metrics(y, p):
    import hes_lib as L
    m = L.metrics(y, p)
    return dict(test_RMSE=m["RMSE"], test_R2=m["R2"], test_MAE=m["MAE"])


def tag_of(model, opt, year, seed):
    return f"{model}_{opt}_{year}_{seed}"


def task(model, opt, year, seed):
    tag = tag_of(model, opt, year, seed)
    jf = os.path.join(OUT, "jobs", tag + ".json")
    if os.path.exists(jf):
        return tag + " (exists)"
    V, D = D_()
    import opt12 as O
    fo = [f for f in D["folds"] if f["year"] == year][0]
    blocks = V.make_blocks(fo)
    fit = np.where(fo["train"] | fo["val"])[0]; te = np.where(fo["test"])[0]; tr = np.where(fo["train"])[0]; va = np.where(fo["val"])[0]
    X, yy = D["X"], D["yy"]
    t0 = time.time(); info = dict(model=model, optimiser=opt, year=year, seed=seed)
    kinds = ["hurA", "hurB"] if model == "hur" else [model]
    params = {}
    for k in kinds:
        if opt == "default":
            params[k] = {}
            continue
        f = V.cv_fitness(k, D, blocks)
        ts = time.time()
        bx, bf, curve, xs = O.OPTS[opt](f, V.BOUNDS[k], seed, 54)
        assert len(curve) == 54
        params[k] = V.decode(k, bx)
        info[f"{k}_best_fit"] = bf; info[f"{k}_curve"] = curve; info[f"{k}_x"] = xs; info[f"{k}_params"] = params[k]
        info[f"{k}_search_sec"] = time.time() - ts
        info[f"{k}_n_fail"] = int(sum(c >= 1e8 for c in curve))
    if model == "hur":
        pA, pB = params["hurA"], params["hurB"]
        A, B = V.fit_hurdle(X, yy, fit, pA, pB); P, m = V.hurdle_pm(A, B, X[te]); pred = P * m
        if opt != "default":   # validation RMSE of the EV combination (fit on train only, as in run_v2 val run)
            Av, Bv = V.fit_hurdle(X, yy, tr, pA, pB); Pv, mv = V.hurdle_pm(Av, Bv, X[va])
            info["val_RMSE"] = V.rmse(yy[va], Pv * mv)
        info["val_fit_note"] = "val_RMSE = RMSE of EV (train-only fit) on val year; search objectives: hurA=logloss, hurB=RMSE on positive hours"
    else:
        pred = V.fit_window_pred(model, params[model], D, fo)
        if opt != "default":
            info["val_RMSE"] = info[f"{model}_best_fit"]
    info.update(hourly_metrics(yy[te], pred))
    info["sec"] = time.time() - t0
    pd.DataFrame({"y": yy[te], "pred": pred}, index=D["Fo"].index[te]).to_csv(os.path.join(OUT, "preds", tag + ".csv.gz"))
    json.dump(info, open(jf, "w"), default=float)
    return f"{tag} {info['sec']:.0f}s test_RMSE={info['test_RMSE']:.4f}"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--opts", default="gwo,rand,pso,de,tpe,woa,cma")
    ap.add_argument("--models", default="lgbm,hur")
    ap.add_argument("--years", default="2023,2024,2025")
    a = ap.parse_args()
    os.makedirs(os.path.join(OUT, "jobs"), exist_ok=True); os.makedirs(os.path.join(OUT, "preds"), exist_ok=True)
    jobs = []
    for md in a.models.split(","):
        for y in [int(v) for v in a.years.split(",")]:
            pass
            for o in a.opts.split(","):
                for s in a.seeds.split(","):
                    jobs.append((md, o, y, int(s)))
    jobs.sort(key=lambda j: {"hur": 0, "xgb": 1, "lgbm": 2}[j[0]])   # longest first
    t0 = time.time(); print("jobs", len(jobs), flush=True)
    with ProcessPoolExecutor(a.workers) as ex:
        futs = {ex.submit(task, *j): j for j in jobs}
        for fu in as_completed(futs):
            try:
                print(f"[{time.time()-t0:6.0f}s] {fu.result()}", flush=True)
            except Exception as e:
                import traceback; print("ERR", futs[fu], repr(e), traceback.format_exc(), flush=True)
    print("DONE", time.time() - t0, flush=True)
