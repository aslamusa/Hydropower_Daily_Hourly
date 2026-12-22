"""Optimisers used by the runner: the five arms of opt.py (imported unchanged) plus WOA and CMA-ES (Optuna CmaEsSampler). Same interface and same six initial points per seed."""
import os, sys, importlib.util
import numpy as np
_p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "opt.py")
_s = importlib.util.spec_from_file_location("opt_e10", _p); O10 = importlib.util.module_from_spec(_s); _s.loader.exec_module(O10)
Tracker, _finish, NP = O10.Tracker, O10._finish, O10.NP


def run_woa(f, bounds, seed, budget=54, n_iter=8, b=1.0):
    """Whale Optimization Algorithm (Mirjalili & Lewis 2016). Population 6, 8 iterations after the initial population (6+6*8=54).
    Same conventions as hes_lib.gwo: a = 2-2t/n_iter, clip to bounds, elitist leader = best solution of the whole history."""
    lo, hi = np.array(bounds, float).T; d = len(lo)
    rng = np.random.default_rng(seed)
    X = rng.uniform(lo, hi, (NP, d))                 # identical initial population as the other arms
    T = Tracker(f, budget)
    fit = np.array([T(x) for x in X])
    ib = int(np.argmin(fit)); best, fbest = X[ib].copy(), fit[ib]
    for t in range(n_iter):
        a = 2 - 2 * t / n_iter
        Xn = np.empty_like(X)
        for i in range(NP):
            A = 2 * a * rng.random() - a; C = 2 * rng.random(); p = rng.random(); l = rng.uniform(-1, 1)
            if p < 0.5:
                if abs(A) < 1:
                    xr = best                                    # encircling the best
                else:
                    xr = X[rng.integers(NP)]                     # exploration: random whale
                Xn[i] = xr - A * np.abs(C * xr - X[i])
            else:                                                # spiral bubble-net
                Xn[i] = np.abs(best - X[i]) * np.exp(b * l) * np.cos(2 * np.pi * l) + best
        X = np.clip(Xn, lo, hi)
        fit = np.array([T(x) for x in X])
        j = int(np.argmin(fit))
        if fit[j] < fbest:
            best, fbest = X[j].copy(), fit[j]
    assert len(T.fs) == budget, len(T.fs)
    return _finish(T)


def run_cmaes(f, bounds, seed, budget=54):
    """CMA-ES through Optuna's CmaEsSampler (package cmaes). popsize=6. The shared 6 initial points are evaluated first and
    registered as the first 6 trials (n_startup_trials=6); CMA-ES then starts from x0 = best initial point (default sigma0)."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    lo, hi = np.array(bounds, float).T; d = len(lo)
    X0 = np.random.default_rng(seed).uniform(lo, hi, (NP, d))
    dist = {f"x{j}": optuna.distributions.FloatDistribution(float(lo[j]), float(hi[j])) for j in range(d)}
    T = Tracker(f, budget)
    fv = [T(x) for x in X0]
    x0 = {f"x{j}": float(X0[int(np.argmin(fv)), j]) for j in range(d)}
    st = optuna.create_study(direction="minimize", sampler=optuna.samplers.CmaEsSampler(
        seed=seed, popsize=NP, n_startup_trials=NP, x0=x0, warn_independent_sampling=False))
    for x, v in zip(X0, fv):
        st.add_trial(optuna.trial.create_trial(params={f"x{j}": float(x[j]) for j in range(d)}, distributions=dist, value=v))
    while len(T.fs) < budget:
        t = st.ask()
        x = [t.suggest_float(f"x{j}", float(lo[j]), float(hi[j])) for j in range(d)]
        st.tell(t, T(x))
    assert len(T.fs) == budget
    return _finish(T)


OPTS = dict(O10.OPTS); OPTS["woa"] = run_woa; OPTS["cma"] = run_cmaes
