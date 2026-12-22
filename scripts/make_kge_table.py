"""KGE table of the paper (hourly NSE/R2, KGE and its components, KGE of daily totals) from the stored S2 predictions.

Reads results/main_S2/preds_S2.csv.gz and writes results/table_kge_S2.csv. Metrics are computed per test year and then
averaged over the years; for the tree and hurdle models also over the three search seeds (42, 43, 44).
"""
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
pr = pd.read_csv(os.path.join(RES, "main_S2", "preds_S2.csv.gz"), parse_dates=["ds"])
pr["date"] = pr["ds"].dt.date


def kge(o, s):
    r = np.corrcoef(o, s)[0, 1]
    a, b = s.std() / o.std(), s.mean() / o.mean()
    return 1 - np.sqrt((r - 1) ** 2 + (a - 1) ** 2 + (b - 1) ** 2), r, a, b


def r2(o, s):
    return 1 - ((o - s) ** 2).sum() / ((o - o.mean()) ** 2).sum()


# column of the stored predictions for each model: tuned (%d = search seed) and default
tuned = {"Persistence-24h": "Persist-24h", "Ridge": "Ridge+GWO [s%d]", "Random forest": "RandomForest+GWO [s%d]",
         "LightGBM": "LightGBM+GWO [s%d]", "Hurdle-EV": "Hurdle-EV+GWO [s%d]",
         "Hurdle + residual GRU": "Hurdle+Res-GRU+GWO [s%d]", "CNN-GRU": "CNN-GRU+GWO", "N-HiTS": "N-HiTS+GWO"}
default = {"Persistence-24h": "Persist-24h", "Ridge": "Ridge", "Random forest": "RandomForest", "LightGBM": "LightGBM",
           "Hurdle-EV": "Hurdle-EV", "Hurdle + residual GRU": "Hurdle+Res-GRU", "CNN-GRU": "CNN-GRU",
           "N-HiTS": "N-HiTS"}

rows = []
for name, pat in tuned.items():
    for variant, cols in (("GWO", [pat % s for s in (42, 43, 44)] if "%d" in pat else [pat]),
                          ("default", [default[name]])):
        per_year = []
        for yr in (2023, 2024, 2025):
            sub = pr[pr["fold"] == yr]
            acc = []
            for c in cols:
                o, s = sub["y"].values, sub[c].values
                k, r, a, b = kge(o, s)
                dg = sub.groupby("date").agg(o=("y", "sum"), s=(c, "sum"), n=("y", "size"))
                dg = dg[dg["n"] == 24]
                acc.append([r2(o, s), np.sqrt(((o - s) ** 2).mean()), k, r, a, b, kge(dg["o"].values, dg["s"].values)[0]])
            per_year.append(np.mean(acc, axis=0))
        m = np.mean(per_year, axis=0)
        rows.append([name, variant] + list(m))
out = pd.DataFrame(rows, columns=["model", "variant", "R2_NSE", "RMSE", "KGE", "r", "alpha", "beta", "KGE_daily"])
out = out[~((out["model"] == "Persistence-24h") & (out["variant"] == "GWO"))]      # nothing to tune
out.loc[out["model"] == "Persistence-24h", "variant"] = "none"
out.round(4).to_csv(os.path.join(RES, "table_kge_S2.csv"), index=False)
print(out.round(3).to_string(index=False))
