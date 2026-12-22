"""Search methods. All: search(fitness, bounds, seed, budget=54) -> (best_x, best_f, evals_f list, evals_x list).
Interface fitness(x)->float (minimised). Identical bounds. All use the same initial 6 points for a given seed
(= first draw of default_rng(seed).uniform, as in hes_lib.gwo), so the arms differ only in how they move afterwards."""
import sys, os
import numpy as np

NP = 6  # population / wolves / particles


class Tracker:
    def __init__(self, f, budget):
        self.f, self.budget, self.fs, self.xs = f, budget, [], []

    def __call__(self, x):
        assert len(self.fs) < self.budget, "budget exceeded"
        x = np.asarray(x, float).copy()
        v = float(self.f(x))
        self.fs.append(v); self.xs.append(x)
        return v


def _finish(T):
    i = int(np.argmin(T.fs))
    return T.xs[i], T.fs[i], list(T.fs), [list(map(float, x)) for x in T.xs]


def run_random(f, bounds, seed, budget=54):
    lo, hi = np.array(bounds, float).T
    rng = np.random.default_rng(seed)
    X = rng.uniform(lo, hi, (budget, len(lo)))   # first NP rows identical to the shared initial population
    T = Tracker(f, budget)
    for x in X:
        T(x)
    return _finish(T)


def run_pso(f, bounds, seed, budget=54, w=0.7, c1=1.5, c2=1.5):
    lo, hi = np.array(bounds, float).T; d = len(lo); R = hi - lo
    rng = np.random.default_rng(seed)
    X = rng.uniform(lo, hi, (NP, d))
    V = rng.uniform(-0.2 * R, 0.2 * R, (NP, d))
    T = Tracker(f, budget)
    fx = np.array([T(x) for x in X])
    P, fp = X.copy(), fx.copy()
    g = P[np.argmin(fp)].copy(); fg = fp.min()
    while len(T.fs) < budget:
        r1, r2 = rng.random((NP, d)), rng.random((NP, d))
        V = w * V + c1 * r1 * (P - X) + c2 * r2 * (g - X)
        V = np.clip(V, -R, R)
        Xn = X + V
        hit = (Xn < lo) | (Xn > hi)
        V[hit] = 0.0
        X = np.clip(Xn, lo, hi)
        for i in range(NP):
            if len(T.fs) >= budget:
                break
            fx[i] = T(X[i])
            if fx[i] < fp[i]:
                P[i], fp[i] = X[i].copy(), fx[i]
                if fx[i] < fg:
                    g, fg = X[i].copy(), fx[i]
    return _finish(T)


def run_de(f, bounds, seed, budget=54, F=0.6, CR=0.8):
    lo, hi = np.array(bounds, float).T; d = len(lo)
    rng = np.random.default_rng(seed)
    X = rng.uniform(lo, hi, (NP, d))
    T = Tracker(f, budget)
    fx = np.array([T(x) for x in X])
    while len(T.fs) < budget:
        Xn, fn = X.copy(), fx.copy()
        for i in range(NP):
            if len(T.fs) >= budget:
                break
            r = rng.choice([j for j in range(NP) if j != i], 3, replace=False)
            mut = X[r[0]] + F * (X[r[1]] - X[r[2]])
            cross = rng.random(d) < CR
            cross[rng.integers(d)] = True
            tr = np.clip(np.where(cross, mut, X[i]), lo, hi)
            ft = T(tr)
            if ft <= fx[i]:
                Xn[i], fn[i] = tr, ft
        X, fx = Xn, fn
    return _finish(T)


def run_gwo(f, bounds, seed, budget=54):
    sys.path.insert(0, os.environ.get("HES_ROOT", os.getcwd()))
    import hes_lib as L
    T = Tracker(f, budget)
    L.gwo(T, bounds, NP, 8, seed)
    assert len(T.fs) == budget, len(T.fs)
    return _finish(T)


def run_tpe(f, bounds, seed, budget=54):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    st = optuna.create_study(direction="minimize",
                             sampler=optuna.samplers.TPESampler(seed=seed, n_startup_trials=NP))
    T = Tracker(f, budget)
    for _ in range(budget):
        t = st.ask()
        x = [t.suggest_float(f"x{j}", float(a), float(b)) for j, (a, b) in enumerate(bounds)]
        st.tell(t, T(x))
    return _finish(T)


OPTS = {"gwo": run_gwo, "rand": run_random, "pso": run_pso, "de": run_de, "tpe": run_tpe}
