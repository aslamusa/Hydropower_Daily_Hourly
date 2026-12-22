#!/usr/bin/env python
"""Day-ahead hourly forecasting of one run-of-river hydropower plant (Arca, Turkiye).

A forecast is issued at 00:00 for the 24 hours of the same day. Validation is an expanding window with
the test years 2023-2025. The last 365 days before a test year are used for tuning and early stopping.
Code for "Hourly and Day-Ahead Hydropower Forecasting at a Run-of-River Plant: A Leakage-Controlled
Comparison of Machine Learning Models and Nature-Inspired Hyper-Parameter Tuning" (Biomimetics, 2026).
README.md lists what is and is not reproduced. Examples of the command line are in README.md.

Input files, in --data-dir or --data-dir/raw (local time):
    production_hourly.csv           datetime, mwh; one row per hour
    era5_meteoroloji_2019_2025.csv  first column Tarih; columns <variable>_<point>, points Caykara, Dernekpazari
    glofas_debi_gunluk.csv          first column Tarih; DEBI_m3s = daily discharge in m3/s
The Mendeley Data names era5_weather_hourly_2019_2025.csv and glofas_discharge_daily_2019_2025.csv are
also accepted. Hours without weather or discharge (end of 2025) are dropped. Nothing is imputed.
Instead of production_hourly.csv the script can read semicolon-separated monthly exports in raw_generation/
(columns Tarih, Saat, Toplam).

Scenarios (same 60,241 hourly rows in all three):
    S1  calendar, weather, lagged and same-day discharge              33 features, no production history
    S2  calendar, weather, lagged discharge, production history       44 features, main scenario
    S3  S2 plus same-day discharge                                    46 features
S1 and S3 use the discharge of the target day, which is not known at 00:00.

Models: persistence (same hour of the previous day), ridge, rf, lightgbm, hurdle_ev, hurdle_resgru,
cnn_gru, nhits, and xgboost (only for the comparison of search methods).

Tuners: none, gwo, random, pso, de, tpe, woa, cmaes. For a given seed all start from the same six random
points and use the same budget (default 54 evaluations). "median" reads the median settings of the paper
from configs/selected_hyperparameters.json.

Differences from the paper:
  * Not included: market prices and the imbalance-cost proxy, the bidding-deadline experiment, the
    forecast-weather test, the TCN, Transformer and GRU-attention networks, prediction intervals, and
    the leakage ladder except the shuffled-fold step.
  * Predictions are clipped to 0-17 MWh/h.
  * The paper searched the networks in S3 and retrained them on S2. Here they are searched in the chosen
    scenario with at most 30 candidates, or take the median settings with --tuner median.
"""
import argparse
import glob
import json
import math
import os
import time
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# Constants
SEED = 42
CAPACITY_MW = 16.35          # installed capacity (operator figure)
Y_MAX = 17.0                 # physical upper bound for predictions (observed max 16.8 MWh)
ZT = 0.1                     # label threshold of the hurdle model (MWh), changed by --zt
ZT_FEATURE = 0.1             # threshold used for the zero-hour share feature; not changed by --zt
POINTS = ("Caykara", "Dernekpazari")
WEATHER_VARS = {
    POINTS[0]: ["precipitation", "snowfall", "temperature_2m", "relative_humidity_2m",
                "shortwave_radiation", "surface_pressure", "cloud_cover",
                "et0_fao_evapotranspiration", "wind_speed_10m"],
    POINTS[1]: ["precipitation", "snowfall", "temperature_2m", "relative_humidity_2m"],
}
SCEN_NAME = {"S1": "S1_physical", "S2": "S2_strict", "S3": "S3_main"}
ALL_MODELS = ["persistence", "ridge", "rf", "lightgbm", "hurdle_ev", "hurdle_resgru", "cnn_gru", "nhits"]
EXTRA_MODELS = ["xgboost"]       # only in the comparison of search methods, not in the default model list
TUNERS = ["none", "gwo", "random", "pso", "de", "tpe", "woa", "cmaes", "median"]
CONFIG_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "configs", "selected_hyperparameters.json")
LABEL = {"persistence": "Persist-24h", "ridge": "Ridge", "rf": "RandomForest", "lightgbm": "LightGBM",
         "hurdle_ev": "Hurdle-EV", "hurdle_resgru": "Hurdle+Res-GRU", "cnn_gru": "CNN-GRU", "nhits": "N-HiTS",
         "xgboost": "XGBoost"}
THREADS = 2
DEVICE = "cpu"
XGB_DEVICE = "cpu"
QUICK = False


# Data loading
# The files as published on Mendeley Data have clearer English names; both names are accepted.
ALT_NAMES = {
    "era5_meteoroloji_2019_2025.csv": "era5_weather_hourly_2019_2025.csv",
    "glofas_debi_gunluk.csv": "glofas_discharge_daily_2019_2025.csv",
}


def _find(data_dir, name, required=True):
    for n in (name, ALT_NAMES.get(name)):
        if n is None:
            continue
        for d in (data_dir, os.path.join(data_dir, "raw")):
            p = os.path.join(d, n)
            if os.path.exists(p):
                return p
    if required:
        raise FileNotFoundError(
            "%s not found in %s. The data are not part of this repository: download them from "
            "Mendeley Data (see data/README.md) and put them into the data folder." % (name, data_dir))
    return None


def load_production(data_dir):
    """Hourly production (MWh) as a Series on a complete hourly index."""
    p = _find(data_dir, "production_hourly.csv", required=False)
    if p:
        d = pd.read_csv(p, parse_dates=[0])
        s = d.set_index(d.columns[0])[d.columns[1]].astype(float)
        s = s[~s.index.duplicated()].sort_index()
    else:
        fs = sorted(glob.glob(os.path.join(data_dir, "raw_generation", "*.csv")) +
                    glob.glob(os.path.join(data_dir, "raw", "raw_generation", "*.csv")))
        if not fs:
            _find(data_dir, "production_hourly.csv")  # raises the explanatory error
        d = pd.concat([pd.read_csv(f, sep=";", usecols=["Tarih", "Saat", "Toplam"], dtype=str) for f in fs])
        d["ds"] = pd.to_datetime(d["Tarih"] + " " + d["Saat"], format="%d.%m.%Y %H:%M")
        d["y"] = pd.to_numeric(d["Toplam"].str.replace(",", ".", regex=False), errors="coerce")
        s = d.drop_duplicates("ds").sort_values("ds").set_index("ds")["y"]
    full = pd.date_range(s.index.min().floor("D"), s.index.max().floor("D") + pd.Timedelta(hours=23), freq="h")
    return s.reindex(full).rename("y")


def build_hourly_table(data_dir):
    """Hourly table h: y, weather (13 columns), q (daily discharge spread over the day), has_inputs."""
    y = load_production(data_dir)
    m = pd.read_csv(_find(data_dir, "era5_meteoroloji_2019_2025.csv"), parse_dates=[0], index_col=0)
    m.index.name = "ds"
    keep = ["%s_%s" % (v, pt) for pt, vs in WEATHER_VARS.items() for v in vs]
    m = m[keep].reindex(y.index)
    g = pd.read_csv(_find(data_dir, "glofas_debi_gunluk.csv"), parse_dates=[0], index_col=0)
    q = g["DEBI_m3s"] if "DEBI_m3s" in g.columns else g.iloc[:, 0]
    h = pd.DataFrame(index=y.index)
    h["y"] = y
    h = h.join(m)
    h["q"] = pd.Series(y.index.floor("D"), index=y.index).map(q).values
    h["has_inputs"] = h[["q"] + keep].notna().all(axis=1)
    h.index.name = "ds"
    return h


# Features (calendar, weather raw + derived, lagged discharge, same-day discharge, production history)
def _to_hourly(daily, index):
    return pd.Series(index.floor("D"), index=index).map(daily).values


def hourly_features(h):
    idx, hr, day, y = h.index, h.index.hour.values, h.index.floor("D"), h["y"]
    F = pd.DataFrame(index=idx)
    F["hr_sin"] = np.sin(2 * np.pi * hr / 24); F["hr_cos"] = np.cos(2 * np.pi * hr / 24)
    doy = idx.dayofyear.values
    F["doy_sin"] = np.sin(2 * np.pi * doy / 365.25); F["doy_cos"] = np.cos(2 * np.pi * doy / 365.25)
    F["month"] = idx.month.values
    cal = list(F.columns)
    met = [c for c in h.columns if c not in ("y", "q", "has_inputs")]
    for c in met:
        F[c] = h[c]
    pr = h["precipitation_%s" % POINTS[0]] + h["precipitation_%s" % POINTS[1]]
    sn = h["snowfall_%s" % POINTS[0]] + h["snowfall_%s" % POINTS[1]]
    t = h["temperature_2m_%s" % POINTS[0]]
    for n in (24, 72, 168):
        F["pr_%dh" % n] = pr.rolling(n, min_periods=n).sum()
    F["sn_168h"] = sn.rolling(168, min_periods=168).sum()
    F["sn_720h"] = sn.rolling(720, min_periods=720).sum()
    F["t_24h"] = t.rolling(24, min_periods=24).mean()
    F["t_168h"] = t.rolling(168, min_periods=168).mean()
    F["pdd_168h"] = t.clip(lower=0).rolling(168, min_periods=168).sum()
    wx = met + ["pr_24h", "pr_72h", "pr_168h", "sn_168h", "sn_720h", "t_24h", "t_168h", "pdd_168h"]
    # discharge (daily GloFAS)
    qd = h["q"].groupby(day).first()
    F["q_d1"] = _to_hourly(qd.shift(1), idx); F["q_d2"] = _to_hourly(qd.shift(2), idx)
    F["q_d3"] = _to_hourly(qd.shift(3), idx)
    F["q_m7"] = _to_hourly(qd.shift(1).rolling(7, min_periods=7).mean(), idx)
    F["q_diff12"] = F["q_d1"] - F["q_d2"]
    q_lag = ["q_d1", "q_d2", "q_d3", "q_m7", "q_diff12"]
    F["q_d0"] = _to_hourly(qd, idx); F["q_d0_d1"] = F["q_d0"] - F["q_d1"]
    q_now = ["q_d0", "q_d0_d1"]
    # production history (origin 00:00 -> every lag >= 24 h except last hour / 6-h mean)
    for n in (24, 48, 72, 168):
        F["y_lag%d" % n] = y.shift(n)
    F["y_lagm7"] = sum(y.shift(24 * k) for k in range(1, 8)) / 7.0
    yd = y.groupby(day).sum(min_count=24)
    zs = (y <= ZT_FEATURE).groupby(day).mean()
    F["tot_d1"] = _to_hourly(yd.shift(1), idx); F["tot_d2"] = _to_hourly(yd.shift(2), idx)
    F["tot_d3"] = _to_hourly(yd.shift(3), idx)
    F["tot_m7"] = _to_hourly(yd.shift(1).rolling(7, min_periods=7).mean(), idx)
    F["tot_max7"] = _to_hourly(yd.shift(1).rolling(7, min_periods=7).max(), idx)
    F["zero_d1"] = _to_hourly(zs.shift(1), idx)
    F["y_last"] = y.shift(1).where(hr == 0).groupby(day).transform("first")
    F["y_m6"] = y.rolling(6, min_periods=6).mean().shift(1).where(hr == 0).groupby(day).transform("first")
    prod = ["y_lag24", "y_lag48", "y_lag72", "y_lag168", "y_lagm7", "tot_d1", "tot_d2", "tot_d3",
            "tot_m7", "tot_max7", "zero_d1", "y_last", "y_m6"]
    cols = {"S1_physical": cal + wx + q_lag + q_now,
            "S2_strict": cal + wx + q_lag + prod,
            "S3_main": cal + wx + q_lag + q_now + prod}
    return F, y, cols


def make_folds(index, test_years, val_days=365):
    """Expanding window: train = before the last `val_days` days preceding the test year, val = those days, test = year."""
    out = []
    for yr in test_years:
        t0, t1 = pd.Timestamp("%d-01-01" % yr), pd.Timestamp("%d-01-01" % (yr + 1))
        vs = t0 - pd.Timedelta(days=val_days)
        out.append(dict(year=yr, train=np.asarray(index < vs), val=np.asarray((index >= vs) & (index < t0)),
                        test=np.asarray((index >= t0) & (index < t1))))
    return out


def load_data(data_dir, scenario, test_years):
    """Returns dict with Fo (feature frame on valid rows), X, yy, folds, h, pos. Rows are the same for all scenarios."""
    h = build_hourly_table(data_dir)
    F, y, cols = hourly_features(h)
    full = cols["S3_main"]
    ok = (F[full].notna().all(axis=1) & y.notna() & h["has_inputs"]).values
    Fo, yo = F[ok].copy(), y[ok]
    c = cols[SCEN_NAME[scenario]]
    if scenario == "S2":
        Fo["q_d0"] = Fo["q_d1"]    # tabular input of the residual GRU: no same-day discharge in S2
    return dict(h=h, Fo=Fo, c=c, X=Fo[c].values.astype("float64"), yy=yo.values.astype("float64"),
                folds=make_folds(Fo.index, test_years), pos=h.index.get_indexer(Fo.index))


# Metrics
def metrics(yt, yp):
    """R2 (= NSE), RMSE, MAE and the Kling-Gupta efficiency with its components (Gupta et al. 2009)."""
    yt, yp = np.asarray(yt, float), np.asarray(yp, float)
    e = yp - yt
    sst = np.sum((yt - yt.mean()) ** 2)
    out = dict(R2=float(1 - np.sum(e ** 2) / sst) if sst > 0 else np.nan,
               RMSE=float(np.sqrt(np.mean(e ** 2))), MAE=float(np.mean(np.abs(e))))
    if yp.std() > 0 and yt.std() > 0:
        r = float(np.corrcoef(yt, yp)[0, 1])
        al, be = float(yp.std() / yt.std()), float(yp.mean() / yt.mean())
        out.update(KGE=1 - math.sqrt((r - 1) ** 2 + (al - 1) ** 2 + (be - 1) ** 2), KGE_r=r, KGE_alpha=al, KGE_beta=be)
    else:                                   # constant forecast: correlation is undefined
        out.update(KGE=np.nan, KGE_r=np.nan, KGE_alpha=np.nan, KGE_beta=np.nan)
    return out


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def clip(p, hi=Y_MAX):
    return np.clip(np.asarray(p, float), 0, hi)


def daily_from_hourly(s):
    """s: Series of hourly values indexed by timestamp -> daily sums (only days with all 24 hours)."""
    day = s.index.floor("D")
    cnt = s.groupby(day).transform("count")
    return s[cnt == 24].groupby(day[cnt == 24]).sum()


# Optimisers (all: fn(f, bounds, seed, budget) -> best_x ; identical initial population for a seed)
NP = 6   # wolves / particles / population


class _Counter:
    def __init__(self, f, budget):
        self.f, self.budget, self.fs, self.xs = f, budget, [], []

    def __call__(self, x):
        assert len(self.fs) < self.budget, "budget exceeded"
        x = np.asarray(x, float).copy()
        v = float(self.f(x))
        self.fs.append(v); self.xs.append(x)
        return v

    def best(self):
        return self.xs[int(np.argmin(self.fs))]


def gwo(f, bounds, n_wolves, n_iter, seed):
    """Grey wolf optimiser (Mirjalili 2014); elitist leaders (best three of all evaluated points).
    Evaluations = n_wolves * (n_iter + 1)."""
    rng = np.random.default_rng(seed)
    lo, hi = np.array(bounds, float).T
    dim = len(lo)
    X = rng.uniform(lo, hi, (n_wolves, dim))
    pool_X, pool_f = list(X), [f(x) for x in X]

    def leaders():
        o = np.argsort(pool_f)[:3]
        return [pool_X[i].copy() for i in o]

    for t in range(n_iter):
        lead = leaders()
        a = 2 - 2 * t / n_iter
        newX = np.empty_like(X)
        for i in range(n_wolves):
            comps = []
            for Lx in lead:
                A = 2 * a * rng.random(dim) - a
                C = 2 * rng.random(dim)
                comps.append(Lx - A * np.abs(C * Lx - X[i]))
            newX[i] = np.clip(sum(comps) / 3.0, lo, hi)
        X = newX
        pool_X += list(X); pool_f += [f(x) for x in X]


def run_gwo(f, bounds, seed, budget):
    n = min(NP, budget)
    T = _Counter(f, budget)
    gwo(T, bounds, n, max(0, budget // n - 1), seed)
    return T.best()


def run_random(f, bounds, seed, budget):
    lo, hi = np.array(bounds, float).T
    X = np.random.default_rng(seed).uniform(lo, hi, (budget, len(lo)))
    T = _Counter(f, budget)
    for x in X:
        T(x)
    return T.best()


def run_pso(f, bounds, seed, budget, w=0.7, c1=1.5, c2=1.5):
    lo, hi = np.array(bounds, float).T; d = len(lo); R = hi - lo
    n = min(NP, budget)
    rng = np.random.default_rng(seed)
    X = rng.uniform(lo, hi, (n, d)); V = rng.uniform(-0.2 * R, 0.2 * R, (n, d))
    T = _Counter(f, budget)
    fx = np.array([T(x) for x in X]); P, fp = X.copy(), fx.copy()
    g, fg = P[np.argmin(fp)].copy(), fp.min()
    while len(T.fs) < budget:
        r1, r2 = rng.random((n, d)), rng.random((n, d))
        V = np.clip(w * V + c1 * r1 * (P - X) + c2 * r2 * (g - X), -R, R)
        Xn = X + V
        V[(Xn < lo) | (Xn > hi)] = 0.0
        X = np.clip(Xn, lo, hi)
        for i in range(n):
            if len(T.fs) >= budget:
                break
            fx[i] = T(X[i])
            if fx[i] < fp[i]:
                P[i], fp[i] = X[i].copy(), fx[i]
                if fx[i] < fg:
                    g, fg = X[i].copy(), fx[i]
    return T.best()


def run_de(f, bounds, seed, budget, F=0.6, CR=0.8):
    lo, hi = np.array(bounds, float).T; d = len(lo)
    n = max(4, min(NP, budget))
    rng = np.random.default_rng(seed)
    X = rng.uniform(lo, hi, (n, d))
    T = _Counter(f, budget)
    fx = np.array([T(x) for x in X[:budget]])
    if budget < n:
        return T.best()
    while len(T.fs) < budget:
        Xn, fn = X.copy(), fx.copy()
        for i in range(n):
            if len(T.fs) >= budget:
                break
            r = rng.choice([j for j in range(n) if j != i], 3, replace=False)
            mut = X[r[0]] + F * (X[r[1]] - X[r[2]])
            cross = rng.random(d) < CR
            cross[rng.integers(d)] = True
            trial = np.clip(np.where(cross, mut, X[i]), lo, hi)
            ft = T(trial)
            if ft <= fx[i]:
                Xn[i], fn[i] = trial, ft
        X, fx = Xn, fn
    return T.best()


def run_tpe(f, bounds, seed, budget):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    st = optuna.create_study(direction="minimize",
                             sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=min(NP, budget)))
    T = _Counter(f, budget)
    for _ in range(budget):
        t = st.ask()
        x = [t.suggest_float("x%d" % j, float(a), float(b)) for j, (a, b) in enumerate(bounds)]
        st.tell(t, T(x))
    return T.best()


def run_woa(f, bounds, seed, budget, b=1.0):
    """Whale optimisation algorithm (Mirjalili and Lewis 2016), written like the GWO above: 6 whales, the
    first six points shared with the other methods, then (budget // 6 - 1) iterations with a = 2 - 2t/n_iter,
    positions clipped to the bounds, leader = best point found so far. With budget 54 that is 8 iterations."""
    lo, hi = np.array(bounds, float).T
    d = len(lo)
    n = min(NP, budget)
    n_iter = max(0, budget // n - 1)
    rng = np.random.default_rng(seed)
    X = rng.uniform(lo, hi, (n, d))
    T = _Counter(f, budget)
    fx = np.array([T(x) for x in X])
    best, fbest = X[np.argmin(fx)].copy(), fx.min()
    for t in range(n_iter):
        a = 2 - 2 * t / n_iter
        Xn = np.empty_like(X)
        for i in range(n):
            A = 2 * a * rng.random() - a
            C = 2 * rng.random()
            p, l = rng.random(), rng.uniform(-1, 1)
            if p < 0.5:
                xr = best if abs(A) < 1 else X[rng.integers(n)]       # encircle the best / search around a random whale
                Xn[i] = xr - A * np.abs(C * xr - X[i])
            else:                                                       # spiral around the best
                Xn[i] = np.abs(best - X[i]) * np.exp(b * l) * np.cos(2 * np.pi * l) + best
        X = np.clip(Xn, lo, hi)
        fx = np.array([T(x) for x in X])
        j = int(np.argmin(fx))
        if fx[j] < fbest:
            best, fbest = X[j].copy(), fx[j]
    return T.best()


def run_cmaes(f, bounds, seed, budget):
    """CMA-ES through the CmaEsSampler of Optuna (population 6). The six shared starting points are evaluated first and
    registered as the first six trials; CMA-ES then starts from the best of them with the default step size
    (Optuna would otherwise ignore them). Needs the packages optuna and cmaes."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    lo, hi = np.array(bounds, float).T
    d = len(lo)
    n = min(NP, budget)
    X0 = np.random.default_rng(seed).uniform(lo, hi, (n, d))
    dist = {"x%d" % j: optuna.distributions.FloatDistribution(float(lo[j]), float(hi[j])) for j in range(d)}
    T = _Counter(f, budget)
    fv = [T(x) for x in X0]
    x0 = {"x%d" % j: float(X0[int(np.argmin(fv)), j]) for j in range(d)}
    sampler = optuna.samplers.CmaEsSampler(seed=seed, popsize=NP, n_startup_trials=n, x0=x0,
                                           warn_independent_sampling=False)
    st = optuna.create_study(direction="minimize", sampler=sampler)
    for x, v in zip(X0, fv):
        st.add_trial(optuna.trial.create_trial(params={"x%d" % j: float(x[j]) for j in range(d)},
                                               distributions=dist, value=v))
    while len(T.fs) < budget:
        t = st.ask()
        x = [t.suggest_float("x%d" % j, float(lo[j]), float(hi[j])) for j in range(d)]
        st.tell(t, T(x))
    return T.best()


OPTIMISERS = {"gwo": run_gwo, "random": run_random, "pso": run_pso, "de": run_de, "tpe": run_tpe,
              "woa": run_woa, "cmaes": run_cmaes}


# Tabular models (Ridge, RF, LightGBM, Hurdle) + search spaces
import lightgbm as lgb                                                   # noqa: E402
from sklearn.ensemble import RandomForestRegressor                       # noqa: E402
from sklearn.linear_model import Ridge                                   # noqa: E402
from sklearn.pipeline import make_pipeline                               # noqa: E402
from sklearn.preprocessing import StandardScaler                         # noqa: E402

BOUNDS = {
    "ridge": [(-3.0, 4.0)],                                              # log10 alpha
    "rf": [(1, 40), (0.2, 1.0), (0.2, 0.9)],                             # min_samples_leaf, max_features, max_samples
    "lgbm": [(100, 1000), (-2.5, -0.7), (4, 256), (5, 400), (0.2, 1.0), (0.2, 1.0), (0.0, 100.0)],
}
BOUNDS["xgb"] = [(100, 1000), (-2.5, -0.7), (2, 10), (1, 100), (0.2, 1.0), (0.2, 1.0), (0.0, 100.0)]
# xgb: n_estimators, log10 lr, max_depth, min_child_weight, subsample, colsample, lambda
BOUNDS["hurA"] = BOUNDS["hurB"] = BOUNDS["lgbm"]  # n_estimators, log10 lr, leaves, min_child, subsample, colsample, lambda
GBM_DEFAULT = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                   subsample=1.0, colsample_bytree=1.0, reg_lambda=0.0)
RF_DEFAULT = dict(msl=5, mf=0.5, ms=None)
XGB_DEFAULT = dict(n_estimators=300, learning_rate=0.05, max_depth=6, min_child_weight=1,
                   subsample=1.0, colsample_bytree=1.0, reg_lambda=1.0)


def decode(kind, x):
    if kind == "ridge":
        return dict(alpha=float(10 ** x[0]))
    if kind == "rf":
        return dict(msl=int(round(x[0])), mf=float(x[1]), ms=float(x[2]))
    if kind == "xgb":
        return dict(n_estimators=int(round(x[0])), learning_rate=float(10 ** x[1]), max_depth=int(round(x[2])),
                    min_child_weight=float(x[3]), subsample=float(x[4]), colsample_bytree=float(x[5]),
                    reg_lambda=float(x[6]))
    return dict(n_estimators=int(round(x[0])), learning_rate=float(10 ** x[1]), num_leaves=int(round(x[2])),
                min_child_samples=int(round(x[3])), subsample=float(x[4]), colsample_bytree=float(x[5]),
                reg_lambda=float(x[6]))


def mk_xgb(p=None):
    import xgboost as xgb
    q = dict(XGB_DEFAULT); q.update(p or {})
    return xgb.XGBRegressor(tree_method="hist", device=XGB_DEVICE, random_state=SEED, n_jobs=THREADS,
                            verbosity=0, **q)


def mk_lgb(p=None, clf=False):
    q = dict(GBM_DEFAULT); q.update(p or {})
    kw = dict(n_estimators=q["n_estimators"], learning_rate=q["learning_rate"], num_leaves=q["num_leaves"],
              min_child_samples=q["min_child_samples"], subsample=q["subsample"],
              subsample_freq=1 if q["subsample"] < 1 else 0, colsample_bytree=q["colsample_bytree"],
              reg_lambda=q["reg_lambda"], random_state=SEED, n_jobs=THREADS, verbose=-1)
    return lgb.LGBMClassifier(**kw) if clf else lgb.LGBMRegressor(**kw)


def fit_pred(kind, p, X, yy, tr, te, n_trees=300):
    if kind == "ridge":
        m = make_pipeline(StandardScaler(), Ridge(alpha=p["alpha"]))
    elif kind == "rf":
        ms = p.get("ms")
        m = RandomForestRegressor(n_estimators=n_trees, min_samples_leaf=p["msl"], max_features=p["mf"],
                                  max_samples=None if (ms is None or ms >= 0.999) else ms,
                                  n_jobs=THREADS, random_state=SEED)
    elif kind == "xgb":
        m = mk_xgb(p)
    else:
        m = mk_lgb(p)
    m.fit(X[tr], yy[tr])
    return clip(m.predict(X[te]))


def _logloss(z, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(z * np.log(p) + (1 - z) * np.log(1 - p)))


def val_blocks(fo, nb=3):
    """Last 365 days split into nb consecutive blocks; for each block train on everything before it."""
    fit = np.where(fo["train"] | fo["val"])[0]
    va = np.where(fo["val"])[0]
    return [(fit[fit < ch[0]], ch) for ch in np.array_split(va, nb)]


def cv_fitness(kind, D, blocks, search_trees=40):
    """Mean score over the 3 time blocks. hurA: log-loss of the zero/non-zero classifier;
    hurB: RMSE of the positive-hours regressor; others: hourly RMSE."""
    X, yy = D["X"], D["yy"]

    def f(x):
        p = decode(kind, x)
        try:
            r = []
            for tr, va in blocks:
                if kind == "hurA":
                    m = mk_lgb(p, clf=True).fit(X[tr], yy[tr] > ZT)
                    r.append(_logloss((yy[va] > ZT).astype(float), m.predict_proba(X[va])[:, 1]))
                elif kind == "hurB":
                    trp, vap = tr[yy[tr] > ZT], va[yy[va] > ZT]
                    m = mk_lgb(p).fit(X[trp], yy[trp])
                    r.append(rmse(yy[vap], clip(m.predict(X[vap]))))
                else:
                    r.append(rmse(yy[va], fit_pred(kind, p, X, yy, tr, va, search_trees)))
            return float(np.mean(r))
        except Exception:
            return 1e9
    return f


_CFG = {}


def median_params(kind):
    """Median settings of the nine S2 searches, from configs/selected_hyperparameters.json (kind: ridge, rf, lgbm,
    hurA, hurB, xgb is not in the file and falls back to the defaults)."""
    if not _CFG:
        with open(CONFIG_FILE) as fh:
            _CFG.update(json.load(fh))
    return dict(_CFG["median"].get(kind, {}))


def tune_params(kind, D, fo, tuner, budget, seed):
    """Tune one model kind on the validation blocks of fold fo; returns decoded parameters."""
    if tuner == "median":        # settings of the paper tables (median of the nine searches), no search
        return median_params(kind)
    if tuner == "none":
        if kind == "ridge":      # alpha grid on train -> val
            tr, va = np.where(fo["train"])[0], np.where(fo["val"])[0]
            sc = {a: rmse(D["yy"][va], fit_pred("ridge", dict(alpha=a), D["X"], D["yy"], tr, va))
                  for a in (0.01, 0.1, 1, 10, 100, 1000)}
            return dict(alpha=min(sc, key=sc.get))
        return dict(RF_DEFAULT) if kind == "rf" else {}
    f = cv_fitness(kind, D, val_blocks(fo), 10 if QUICK else 40)
    return decode(kind, OPTIMISERS[tuner](f, BOUNDS[kind], seed, budget))


# --- hurdle: P(y>0.1) * E[y | y>0.1] ----------------------------------------------------------
def fit_hurdle(X, yy, idx, pA, pB):
    A = mk_lgb(pA, clf=True).fit(X[idx], yy[idx] > ZT)
    pos = idx[yy[idx] > ZT]
    return A, mk_lgb(pB).fit(X[pos], yy[pos])


def hurdle_pm(A, B, Xq):
    return A.predict_proba(Xq)[:, 1], clip(B.predict(Xq))


def hurdle_cfg(D, fo, pA, pB):
    """Combination rule chosen on the validation year only (train -> val): expected value P*m or threshold P>tau."""
    tr, va = np.where(fo["train"])[0], np.where(fo["val"])[0]
    A, B = fit_hurdle(D["X"], D["yy"], tr, pA, pB)
    P, m = hurdle_pm(A, B, D["X"][va])
    taus = np.arange(0.05, 0.951, 0.05)
    tau = float(taus[int(np.argmin([rmse(D["yy"][va], (P > t) * m) for t in taus]))])
    comb = "ev" if rmse(D["yy"][va], P * m) <= rmse(D["yy"][va], (P > tau) * m) else "thr"
    return dict(tau=tau, comb=comb)


# Hurdle + residual GRU
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn
    HAS_TORCH = True
except Exception:                                  # pragma: no cover
    HAS_TORCH = False
GRU_HP = dict(hid=64, drop=0.1, lr=2e-3, win=168)


def standardize(Xtr, *others):
    mu, sd = np.nanmean(Xtr, 0), np.nanstd(Xtr, 0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    f = lambda a: np.nan_to_num((a - mu) / sd)     # noqa: E731
    return (f(Xtr),) + tuple(f(a) for a in others)


def oof_base(n, fit_idx, te_idx, fn, nb=5):
    """Time-ordered expanding-block out-of-fold base forecasts: block b predicted by a model fitted on blocks < b.
    The first block stays NaN; test rows come from a model fitted on all of fit_idx."""
    base = np.full(n, np.nan); prob = np.full(n, np.nan)
    edges = np.linspace(0, len(fit_idx), nb + 1).astype(int)
    for b in range(1, nb):
        pr = fit_idx[edges[b]:edges[b + 1]]
        base[pr], prob[pr] = fn(fit_idx[:edges[b]], pr)
    base[te_idx], prob[te_idx] = fn(fit_idx, te_idx)
    return base, prob


if HAS_TORCH:
    class SeqNet(nn.Module):
        """GRU over the last `win` hourly base-forecast errors + tabular branch -> error of the target hour."""
        def __init__(self, n_ch, n_tab, hid, drop):
            super().__init__()
            self.gru = nn.GRU(n_ch, hid, batch_first=True)
            self.tab = nn.Sequential(nn.Linear(n_tab, hid), nn.ReLU())
            self.head = nn.Sequential(nn.Linear(2 * hid, hid), nn.ReLU(), nn.Dropout(drop), nn.Linear(hid, 1))

        def forward(self, w, x):
            _, h = self.gru(w)
            return self.head(torch.cat([h[-1], self.tab(x)], 1)).squeeze(1)


def _win(A, o, win):
    return A[o[:, None] + torch.arange(-win, 0, device=o.device)[None, :]]


def train_seq(arr, o_tr, X_tr, y_tr, o_va, X_va, y_va, hp, seed, epochs, patience=5, bs=256):
    torch.manual_seed(seed); np.random.seed(seed)
    A = torch.tensor(arr, dtype=torch.float32, device=DEVICE)
    t = lambda a, dt=torch.float32: torch.tensor(a, dtype=dt, device=DEVICE)    # noqa: E731
    otr, ova, Xtr, Xva, ytr, yva = t(o_tr, torch.long), t(o_va, torch.long), t(X_tr), t(X_va), t(y_tr), t(y_va)
    net = SeqNet(A.shape[1], Xtr.shape[1], hp["hid"], hp["drop"]).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=hp["lr"], weight_decay=1e-4)
    lossf = nn.SmoothL1Loss(); best, state, bad = 1e18, None, 0; n = len(otr); w = hp["win"]
    for _ in range(epochs):
        net.train(); perm = torch.randperm(n, device=DEVICE)
        for i in range(0, n, bs):
            b = perm[i:i + bs]; opt.zero_grad()
            lossf(net(_win(A, otr[b], w), Xtr[b]), ytr[b]).backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        net.eval()
        with torch.no_grad():
            pv = torch.cat([net(_win(A, ova[i:i + 2048], w), Xva[i:i + 2048]) for i in range(0, len(ova), 2048)])
            v = torch.sqrt(torch.mean((pv - yva) ** 2)).item()
        if v < best - 1e-5:
            best, bad = v, 0; state = {k: x.detach().clone() for k, x in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(state); net.eval()
    return net


def hurdle_resgru(D, fo, pA, pB, seeds, epochs):
    """Hurdle-EV forecast b_t, then y = max(0, b_t + GRU(errors of previous 168 h, b_t, p_t, hour, discharge)).
    Returns (hurdle_ev_pred, resgru_pred) for the test year."""
    X, yy, Fo = D["X"], D["yy"], D["Fo"]
    n = len(yy); hr = Fo.index.hour.values
    fit = np.where(fo["train"] | fo["val"])[0]; te = np.where(fo["test"])[0]
    cfg = hurdle_cfg(D, fo, pA, pB)
    A, B = fit_hurdle(X, yy, fit, pA, pB)
    P, m = hurdle_pm(A, B, X[te])
    ev = P * m

    def hfn(tr_i, pr_i):
        a, b = fit_hurdle(X, yy, tr_i, pA, pB); p_, m_ = hurdle_pm(a, b, X[pr_i])
        return ((p_ * m_) if cfg["comb"] == "ev" else (p_ > cfg["tau"]) * m_), p_
    base, prob = oof_base(n, fit, te, hfn)
    res = yy - base
    fitm = np.zeros(n, bool); fitm[fit] = True
    sd = np.nanstd(res[fitm])
    arr = np.nan_to_num(res / sd).astype("float32")[:, None]
    tab = np.c_[np.nan_to_num(base), Fo["hr_sin"].values, Fo["hr_cos"].values, Fo["q_d0"].values, np.nan_to_num(prob)]
    tgt = res / sd; o = np.arange(n) - hr; ok = ~np.isnan(base) & (o >= GRU_HP["win"])
    es = fit[-8760:]; tr0 = fit[:-8760]
    tr, va = tr0[ok[tr0]], es[ok[es]]
    Xtr, Xva, Xte = standardize(tab[tr], tab[va], tab[te])
    ps = []
    for s in seeds:
        net = train_seq(arr, o[tr], Xtr, tgt[tr], o[va], Xva, tgt[va], GRU_HP, s, epochs)
        A_t = torch.tensor(arr, dtype=torch.float32, device=DEVICE)
        ot = torch.tensor(o[te], dtype=torch.long, device=DEVICE); Xt = torch.tensor(Xte, dtype=torch.float32, device=DEVICE)
        with torch.no_grad():
            ps.append(torch.cat([net(_win(A_t, ot[i:i + 2048], GRU_HP["win"]), Xt[i:i + 2048])
                                 for i in range(0, len(ot), 2048)]).cpu().numpy())
    return clip(ev), clip(base[te] + np.mean(ps, 0) * sd)


# Deep networks: CNN-GRU and N-HiTS (look-back window + 24 target-hour features -> 24 hours)
if HAS_TORCH:
    class CNNGRU(nn.Module):
        def __init__(s, C, p, w, nl, drop, k, **kw):
            super().__init__(); s.convs = nn.ModuleList(); c = C
            for _ in range(nl):
                s.convs.append(nn.Conv1d(c, w, k, padding="same")); c = w
            s.drop = nn.Dropout(drop); s.gru = nn.GRU(w, w, 1, batch_first=True); s.xe = nn.Linear(p, w)
            s.dec = nn.GRU(w, w, 1, batch_first=True); s.out = nn.Sequential(nn.Dropout(drop), nn.Linear(w, 1))

        def forward(s, h, x):
            z = h.transpose(1, 2)
            for cv in s.convs:
                z = s.drop(Fn.gelu(cv(z)))
                if z.shape[2] >= 16:
                    z = Fn.max_pool1d(z, 2)
            _, hn = s.gru(z.transpose(1, 2)); do, _ = s.dec(Fn.gelu(s.xe(x)), hn)
            return s.out(do).squeeze(-1)

    KNOTS = {0: [2, 4, 6, 12], 1: [3, 6, 12, 24], 2: [6, 12, 24, 24]}

    class NHiTS(nn.Module):
        def __init__(s, C, p, w, nl, drop, pool, dens, Lh, **kw):
            super().__init__(); s.C, s.Lh = C, Lh
            s.red = nn.Linear(p, 4); s.blocks = nn.ModuleList(); s.r = []; s.K = []
            for i in range(nl):
                r = min(24, max(1, int(round(pool ** (nl - 1 - i))))); Lr = math.ceil(Lh / r); K = KNOTS[dens][min(i, 3)]
                s.r.append(r); s.K.append(K)
                s.blocks.append(nn.ModuleDict(dict(
                    mlp=nn.Sequential(nn.Linear(Lr * C + 96, w), nn.ReLU(), nn.Dropout(drop), nn.Linear(w, w), nn.ReLU()),
                    back=nn.Linear(w, Lr * C), fore=nn.Linear(w, K))))

        def forward(s, h, x):
            res = h.transpose(1, 2); xr = s.red(x).flatten(1); out = 0
            for b, r, K in zip(s.blocks, s.r, s.K):
                pooled = Fn.max_pool1d(res, r, ceil_mode=True) if r > 1 else res
                m = b["mlp"](torch.cat([pooled.flatten(1), xr], 1))
                back = b["back"](m).view(h.shape[0], s.C, -1)
                back = back.repeat_interleave(r, dim=2)[:, :, :s.Lh] if r > 1 else back
                res = res - back
                out = out + Fn.interpolate(b["fore"](m).unsqueeze(1), size=24, mode="linear", align_corners=False).squeeze(1)
            return out

    DEEP_NETS = {"cnn_gru": CNNGRU, "nhits": NHiTS}
DEEP_DEFAULT = {"cnn_gru": dict(nl=2, w=64, drop=0.1, lr=2e-3, Ld=7, k=3),
                "nhits": dict(nl=2, w=64, drop=0.1, lr=2e-3, Ld=7, pool=2, dens=1)}
DEEP_COMMON = [(1, 4), (16, 128), (0.0, 0.5), (-3.5, -2.3), (2, 14)]    # layers, width, dropout, log10 lr, look-back days
DEEP_SPEC = {"cnn_gru": [(2, 7)], "nhits": [(1, 4), (0, 2)]}              # kernel | pooling base, knot density


def decode_deep(m, x):
    hp = dict(nl=int(round(x[0])), w=int(round(x[1])), drop=float(x[2]), lr=float(10 ** x[3]), Ld=int(round(x[4])))
    if m == "cnn_gru":
        hp["k"] = int(round(x[5]))
    else:
        hp.update(pool=int(round(x[5])), dens=int(round(x[6])))
    return hp


class DeepJob:
    """Day tensors (24 target-hour features, 24 targets) and look-back channels
    [production/capacity, discharge, temperature, rain] for one fold. Scaling uses fit rows only."""
    def __init__(self, D, fit, scenario):
        Fo, h, pos, X, yy = D["Fo"], D["h"], D["pos"], D["X"], D["yy"]
        self.D, n = D, len(yy)
        chan = np.c_[h["y"].fillna(0).values / CAPACITY_MW, h["q"].ffill().values,
                     h["temperature_2m_%s" % POINTS[0]].values,
                     (h["precipitation_%s" % POINTS[0]] + h["precipitation_%s" % POINTS[1]]).values]
        if scenario == "S1":
            chan[:, 0] = 0.0                                 # no production history in S1
        last = pos[fit.max()]
        mu, sd = np.nanmean(chan[:last], 0), np.nanstd(chan[:last], 0)
        mu[0], sd[0] = 0.0, 1.0
        arr = np.nan_to_num((chan - mu) / np.where(sd < 1e-9, 1, sd)).astype("float32")
        mx, sx = np.nanmean(X[fit], 0), np.nanstd(X[fit], 0); sx[sx < 1e-9] = 1
        Z = np.nan_to_num((X - mx) / sx).astype("float32")
        day, hr = Fo.index.floor("D"), Fo.index.hour.values
        dfm = pd.DataFrame({"d": day, "h": hr, "i": np.arange(n)})
        full = dfm[dfm.groupby("d")["h"].transform("count") == 24].sort_values(["d", "h"])
        self.rows = full["i"].values.reshape(-1, 24)
        self.o = pos[self.rows[:, 0]]                         # position of 00:00 in the full hourly table
        t = lambda a: torch.tensor(a, device=DEVICE)         # noqa: E731
        self.A, self.xh, self.oo = t(arr), t(Z[self.rows]), t(self.o)
        self.yd = t((yy[self.rows] / CAPACITY_MW).astype("float32"))
        self.C, self.p, self.n = arr.shape[1], Z.shape[1], n

    def days_in(self, mask):
        return np.where(mask[self.rows].all(1))[0]

    def hist(self, ids, Lh):
        return self.A[self.oo[ids][:, None] + torch.arange(-Lh, 0, device=DEVICE)[None, :]]

    def train(self, m, hp, seed, epochs, pat, tr_days, es_days):
        Lh = hp["Ld"] * 24
        torch.manual_seed(seed); np.random.seed(seed)
        ok = self.o >= Lh
        tr_days, es_days = tr_days[ok[tr_days]], es_days[ok[es_days]]
        net = DEEP_NETS[m](C=self.C, p=self.p, Lh=Lh, **{k: v for k, v in hp.items() if k != "Ld"}).to(DEVICE)
        opt = torch.optim.AdamW(net.parameters(), lr=hp["lr"], weight_decay=1e-4)
        trt, est = torch.tensor(tr_days, device=DEVICE), torch.tensor(es_days, device=DEVICE)
        best, state, bad = 1e9, None, 0
        for _ in range(epochs):
            net.train(); perm = trt[torch.randperm(len(trt), device=DEVICE)]
            for i in range(0, len(perm), 32):
                b = perm[i:i + 32]; opt.zero_grad()
                ((net(self.hist(b, Lh), self.xh[b]) - self.yd[b]) ** 2).mean().backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
            net.eval()
            with torch.no_grad():
                pe = torch.cat([net(self.hist(est[i:i + 256], Lh), self.xh[est[i:i + 256]]) for i in range(0, len(est), 256)])
                v = torch.sqrt(((pe - self.yd[est]) ** 2).mean()).item()
            if not np.isfinite(v):
                return net, 1e3
            if v < best - 1e-5:
                best, bad = v, 0; state = {k: x.detach().clone() for k, x in net.state_dict().items()}
            else:
                bad += 1
                if bad >= pat:
                    break
        net.load_state_dict(state); net.eval()
        return net, best * CAPACITY_MW

    def predict_rows(self, net, hp, days):
        Lh = hp["Ld"] * 24; ids = torch.tensor(days, device=DEVICE)
        with torch.no_grad():
            pr = torch.cat([net(self.hist(ids[i:i + 256], Lh), self.xh[ids[i:i + 256]])
                            for i in range(0, len(ids), 256)]).cpu().numpy() * CAPACITY_MW
        out = np.full(self.n, np.nan); out[self.rows[days].reshape(-1)] = pr.reshape(-1)
        return out


def deep_forecast(model, D, fo, scenario, scenario_tuner, budget, search_seed, net_seeds, epochs, tune_epochs):
    """Tune (optional) on train -> val year, then fit 3 nets on train+val (last 365 days = early stopping), mean forecast."""
    fit = np.where(fo["train"] | fo["val"])[0]; te = np.where(fo["test"])[0]
    job = DeepJob(D, fit, scenario)
    hp = dict(DEEP_DEFAULT[model])
    if scenario_tuner == "median":
        median_params("ridge")                       # loads the config file
        hp.update(_CFG.get("median_deep", {}).get(model, {}))
    elif scenario_tuner != "none":
        trd, vad = job.days_in(fo["train"]), job.days_in(fo["val"])
        bnd = DEEP_COMMON + DEEP_SPEC[model]
        f = lambda x: job.train(model, decode_deep(model, x), 0, tune_epochs, 3, trd, vad)[1]    # noqa: E731
        hp = decode_deep(model, OPTIMISERS[scenario_tuner](f, bnd, search_seed, budget))
    fd = job.days_in(np.isin(np.arange(job.n), fit))
    fd = fd[(job.o >= hp["Ld"] * 24)[fd]]
    ps = []
    for s in net_seeds:
        net, _ = job.train(model, hp, s, epochs, 10, fd[:-365], fd[-365:])
        ps.append(job.predict_rows(net, hp, job.days_in(np.isin(np.arange(job.n), te)))[te])
    p = np.mean(ps, 0)
    return clip(np.where(np.isnan(p), 0.0, p)), hp


# Pipeline: loop over test years x models x search seeds
def run(args):
    global THREADS, DEVICE, QUICK, ZT, XGB_DEVICE
    THREADS, QUICK, ZT, XGB_DEVICE = args.threads, args.quick, args.zt, args.xgb_device
    DEVICE = ("cuda" if (HAS_TORCH and torch.cuda.is_available()) else "cpu") if args.device == "auto" else args.device
    if HAS_TORCH:
        torch.set_num_threads(THREADS)
    t_all = time.time()
    D = load_data(args.data_dir, args.scenario, args.test_years)
    print("rows=%d features=%d scenario=%s device=%s" % (len(D["yy"]), len(D["c"]), args.scenario, DEVICE))
    budget = 12 if args.quick else args.budget
    seeds = [None] if args.tuner in ("none", "median") else (args.seeds[:1] if args.quick else args.seeds)
    net_seeds = (0,) if args.quick else (0, 1, 2)
    ep_gru, ep_deep, ep_tune = (3, 3, 2) if args.quick else (25, 60, 25)
    deep_budget = 6 if args.quick else min(budget, 30)
    models = args.models
    if args.scenario == "S1" and "hurdle_resgru" in models:
        print("note: hurdle_resgru skipped in S1 (needs production history)")
        models = [m for m in models if m != "hurdle_resgru"]
    os.makedirs(args.out_dir, exist_ok=True)
    preds = {}                                                  # (year, label, seed) -> test prediction
    ytest = {}
    cache = {}

    def params(kind, fo, s):
        k = (kind, fo["year"], s)
        if k not in cache:
            cache[k] = tune_params(kind, D, fo, args.tuner, budget, s)
        return cache[k]

    for fo in D["folds"]:
        yr = fo["year"]; te = np.where(fo["test"])[0]; fit = np.where(fo["train"] | fo["val"])[0]
        ytest[yr] = (D["Fo"].index[te], D["yy"][te])
        for mname in models:
            for s in seeds:
                t0 = time.time()
                lab = LABEL[mname]
                if mname == "persistence":
                    preds[(yr, lab, s)] = clip(D["Fo"]["y_lag24"].values[te])
                elif mname in ("ridge", "rf", "lightgbm", "xgboost"):
                    kind = {"ridge": "ridge", "rf": "rf", "lightgbm": "lgbm", "xgboost": "xgb"}[mname]
                    preds[(yr, lab, s)] = fit_pred(kind, params(kind, fo, s), D["X"], D["yy"], fit, te, 30 if QUICK else 300)
                elif mname == "hurdle_ev":
                    pA, pB = params("hurA", fo, s), params("hurB", fo, s)
                    A, B = fit_hurdle(D["X"], D["yy"], fit, pA, pB)
                    P, m = hurdle_pm(A, B, D["X"][te])
                    preds[(yr, lab, s)] = clip(P * m)
                elif mname == "hurdle_resgru":
                    pA, pB = params("hurA", fo, s), params("hurB", fo, s)
                    preds[(yr, lab, s)] = hurdle_resgru(D, fo, pA, pB, net_seeds, ep_gru)[1]
                elif mname in ("cnn_gru", "nhits"):
                    preds[(yr, lab, s)] = deep_forecast(mname, D, fo, args.scenario, args.tuner, deep_budget,
                                                        s if s is not None else SEED, net_seeds, ep_deep, ep_tune)[0]
                print("[%d] %-15s seed=%s RMSE=%.4f (%.0fs)" % (yr, lab, s, rmse(ytest[yr][1], preds[(yr, lab, s)]),
                                                                time.time() - t0), flush=True)
                if mname == "persistence":
                    break                                       # nothing to tune
    write_outputs(args, preds, ytest)
    print("done in %.0fs" % (time.time() - t_all))


# Output tables and block bootstrap
def write_outputs(args, preds, ytest):
    rows = []
    for (yr, lab, s), p in preds.items():
        idx, yt = ytest[yr]
        mh = metrics(yt, p)
        ps, ys = pd.Series(p, index=idx), pd.Series(yt, index=idx)
        md = metrics(daily_from_hourly(ys), daily_from_hourly(ps).reindex(daily_from_hourly(ys).index))
        rows.append(dict(model=lab, year=yr, seed=s if s is not None else -1,
                         R2=mh["R2"], RMSE=mh["RMSE"], MAE=mh["MAE"], KGE=mh["KGE"], KGE_r=mh["KGE_r"],
                         KGE_alpha=mh["KGE_alpha"], KGE_beta=mh["KGE_beta"],
                         R2_daily=md["R2"], RMSE_daily=md["RMSE"], MAE_daily=md["MAE"], KGE_daily=md["KGE"]))
    per = pd.DataFrame(rows)
    per.to_csv(os.path.join(args.out_dir, "per_year_%s.csv" % args.scenario), index=False)
    # mean over years (and over search seeds): average the per-year metrics, as in the paper tables
    order = [LABEL[m] for m in ALL_MODELS + EXTRA_MODELS if LABEL[m] in set(per["model"])]
    mets = ["R2", "RMSE", "MAE", "KGE", "KGE_r", "KGE_alpha", "KGE_beta", "R2_daily", "RMSE_daily", "MAE_daily", "KGE_daily"]
    ps_ = per.groupby(["model", "seed"])[mets].mean().reset_index()
    mean = ps_.groupby("model")[mets].mean().reindex(order)
    mean["RMSE_sd_over_seeds"] = ps_.groupby("model")["RMSE"].std(ddof=0).reindex(order)
    if LABEL["persistence"] in mean.index:
        mean["Skill_vs_persist"] = 1 - mean["RMSE"] / mean.loc[LABEL["persistence"], "RMSE"]
    mean.round(4).to_csv(os.path.join(args.out_dir, "table_mean_%s.csv" % args.scenario))
    hourly = mean[["R2", "RMSE", "MAE", "KGE"] + (["Skill_vs_persist"] if "Skill_vs_persist" in mean else [])]
    print("\nHourly metrics, mean over test years %s (scenario %s, tuner %s):" % (args.test_years, args.scenario, args.tuner))
    print(hourly.round(3).to_string())
    print("\nDaily totals from hourly forecasts:")
    print(mean[["R2_daily", "RMSE_daily", "MAE_daily", "KGE_daily"]].round(3).to_string())
    # predictions
    parts = {}
    for (yr, lab, s), p in preds.items():
        parts.setdefault("%s|s%s" % (lab, s), []).append(pd.Series(p, index=ytest[yr][0]))
    P = pd.DataFrame({k: pd.concat(v) for k, v in parts.items()}).sort_index()
    P.insert(0, "y", pd.concat([pd.Series(v[1], index=v[0]) for v in ytest.values()]).sort_index())
    P.to_csv(os.path.join(args.out_dir, "predictions_%s.csv.gz" % args.scenario))
    if args.bootstrap > 0:
        block_bootstrap(args, preds, ytest, ref=args.bootstrap_ref)


def block_bootstrap(args, preds, ytest, ref="Persist-24h", block=7, seed=2026):
    """Paired 7-day circular block bootstrap inside each test year. For every model the RMSE (mean over years and
    seeds) minus the reference RMSE; 95% percentile range of the 2000 paired differences."""
    rng = np.random.default_rng(seed)
    yrs = sorted(ytest)
    W, ids = {}, {}
    for yr in yrs:
        d = ytest[yr][0].floor("D"); ud = pd.unique(d); n = len(ud)
        ids[yr] = pd.Series(np.arange(n), index=ud).reindex(d).values
        nb = int(math.ceil(n / block)); w = np.zeros((args.bootstrap, n))
        for b in range(args.bootstrap):
            st = rng.integers(0, n, nb)
            w[b] = np.bincount(np.concatenate([(np.arange(s, s + block) % n) for s in st])[:n], minlength=n)
        W[yr] = w
    labs = sorted({k[1] for k in preds})
    if ref not in labs:
        print("bootstrap skipped: reference model %s not run" % ref)
        return

    def boot_rmse(lab):
        tot = 0
        for s in {k[2] for k in preds if k[1] == lab}:
            for yr in yrs:
                yt = ytest[yr][1]; e2 = (preds[(yr, lab, s)] - yt) ** 2
                cnt = np.bincount(ids[yr], minlength=W[yr].shape[1]).astype(float)
                sse = W[yr] @ np.bincount(ids[yr], e2, W[yr].shape[1])
                tot = tot + np.sqrt(sse / (W[yr] @ cnt)) / len(yrs)
        return tot / len({k[2] for k in preds if k[1] == lab})
    br = boot_rmse(ref)
    out = []
    for lab in labs:
        if lab == ref:
            continue
        d = boot_rmse(lab) - br
        lo, hi = np.percentile(d, [2.5, 97.5])
        out.append(dict(model=lab, ref=ref, dRMSE_mean=float(d.mean()), CI95_lo=lo, CI95_hi=hi,
                        excludes_zero=bool(lo > 0 or hi < 0)))
    tag = "persistence" if ref == "Persist-24h" else ref.lower().replace("+", "_")
    pd.DataFrame(out).round(4).to_csv(os.path.join(args.out_dir, "bootstrap_vs_%s_%s.csv" % (tag, args.scenario)), index=False)
    print("\nBlock-bootstrap (RMSE difference vs %s, 95%% range):" % ref)
    print(pd.DataFrame(out).round(3).to_string(index=False))


# Leakage demo (shuffled folds only)
def leakage_demo(args):
    """Default LightGBM on S3. Clean time-ordered split (test years) vs random 5-fold CV over all rows."""
    global THREADS
    THREADS = args.threads
    D = load_data(args.data_dir, "S3", args.test_years)
    X, yy = D["X"], D["yy"]
    clean = []
    for fo in D["folds"]:
        fit, te = np.where(fo["train"] | fo["val"])[0], np.where(fo["test"])[0]
        clean.append(rmse(yy[te], fit_pred("lgbm", {}, X, yy, fit, te)))
    rng = np.random.default_rng(SEED)
    fold = rng.integers(0, 5, len(yy)); pred = np.zeros(len(yy))
    for k in range(5):
        te = np.where(fold == k)[0]; tr = np.where(fold != k)[0]
        pred[te] = fit_pred("lgbm", {}, X, yy, tr, te)
    res = pd.DataFrame([dict(setting="time-ordered (clean)", RMSE=np.mean(clean)),
                        dict(setting="shuffled 5-fold CV (leaky)", RMSE=rmse(yy, pred))])
    os.makedirs(args.out_dir, exist_ok=True)
    res.to_csv(os.path.join(args.out_dir, "leakage_demo.csv"), index=False)
    print(res.round(3).to_string(index=False))


# Command line
def main():
    ap = argparse.ArgumentParser(description="Day-ahead hourly hydropower forecasting (paper pipeline).")
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--out-dir", default="./out")
    ap.add_argument("--scenario", choices=["S1", "S2", "S3"], default="S2")
    ap.add_argument("--models", nargs="+", default=ALL_MODELS, choices=ALL_MODELS + EXTRA_MODELS)
    ap.add_argument("--tuner", choices=TUNERS, default="gwo")
    ap.add_argument("--budget", type=int, default=54, help="evaluations per search (GWO: 6 wolves x 8 iterations + 6)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44], help="search seeds")
    ap.add_argument("--test-years", nargs="+", type=int, default=[2023, 2024, 2025])
    ap.add_argument("--quick", action="store_true", help="tiny budgets/epochs, one seed (smoke test)")
    ap.add_argument("--device", default="auto", help="auto | cpu | cuda (neural networks)")
    ap.add_argument("--threads", type=int, default=2, help="CPU threads for LightGBM / RF / torch")
    ap.add_argument("--bootstrap", type=int, default=0, help="number of 7-day block-bootstrap resamples (0 = off)")
    ap.add_argument("--bootstrap-ref", default="Persist-24h",
                    help="reference model (output label) for the paired bootstrap differences")
    ap.add_argument("--zt", type=float, default=0.1, help="label threshold of the hurdle model in MWh (paper: 0.1)")
    ap.add_argument("--xgb-device", default="cpu", help="cpu | cuda (XGBoost only)")
    ap.add_argument("--leakage-demo", action="store_true", help="only run the shuffled-fold leakage demonstration")
    args = ap.parse_args()
    if args.leakage_demo:
        leakage_demo(args)
    else:
        run(args)


if __name__ == "__main__":
    main()
