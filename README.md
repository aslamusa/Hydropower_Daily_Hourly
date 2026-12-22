# Hydropower_Daily_Hourly

Code for the paper "Hourly and Day-Ahead Hydropower Forecasting at a Run-of-River Plant: A Leakage-Controlled Comparison of Machine Learning Models and Nature-Inspired Hyper-Parameter Tuning" (Erdoğan, Akyazı, Aslan, Aydin, Oden; Biomimetics, 2026; DOI to be added). The paper forecasts the hourly production of the Arca plant (16.35 MW, Eastern Black Sea region, Türkiye) for the 24 hours of the next day, issued at 00:00. It compares eight models, tunes them with the grey wolf optimiser and six other search methods, and measures the effect of data leakage. The repository has the main script, the tuned settings and the result tables behind the paper.

## Layout

```
hydropower_forecast.py       main pipeline in one file
configs/                     search ranges, fixed settings, median tuned settings
data/                        place for the three input files (see data/README.md)
results/                     result tables (see results/README.md)
scripts/make_kge_table.py    KGE table from the stored S2 predictions
scripts/centre_bias/         code of the shifted-box test (Discussion of the paper)
```

## Data

The data are on Mendeley Data, doi:10.17632/44tm676psm.2 (Arca HES Hourly and Daily Hydropower Generation Dataset, 2019-2025). Download the three CSV files and put them in `data/`. Market prices are not shared.

## Installation and use

Python 3.12 was used. Install the packages with

```
pip install -r requirements.txt
```

torch is needed only for the neural networks, optuna and cmaes only for the TPE and CMA-ES searches, and xgboost only for the XGBoost model.

Run everything from the repository root. Output goes to `./out` unless `--out-dir` is given. A run with default settings and no tuning takes about a minute:

```
python hydropower_forecast.py --scenario S2 --tuner none --models persistence ridge
```

Other examples:

```
# paper set-up for the tree models: GWO, 54 evaluations, seeds 42 43 44
python hydropower_forecast.py --scenario S2 --tuner gwo --models ridge rf lightgbm hurdle_ev

# other search methods (random, pso, de, tpe, woa, cmaes)
python hydropower_forecast.py --tuner pso --models lightgbm xgboost hurdle_ev

# scenarios S1 and S3
python hydropower_forecast.py --scenario S1 --tuner none

# median settings of the paper instead of a search
python hydropower_forecast.py --tuner median --models ridge rf lightgbm hurdle_ev

# shuffled 5-fold CV against the time-ordered split
python hydropower_forecast.py --leakage-demo
```

`--help` lists the remaining options. The script writes `per_year_<scenario>.csv`, `table_mean_<scenario>.csv`, `predictions_<scenario>.csv.gz` and, with `--bootstrap`, `bootstrap_vs_persistence_<scenario>.csv`. The full GWO runs take hours when run in one process; we split years and seeds over several workers.

## Reproduction

With the Mendeley files, scenario S2 and `--tuner none`, the mean RMSE over the three test years is 2.658 for Persistence-24h and 1.984 for Ridge, as in the paper. Tuned results depend on the search seed, so the paper reports the mean of three seeds. Network results can differ a little between machines.

The paper tables come from our own run scripts. `results/README.md` says which file belongs to which table. Some tables have no script here: the S3 leakage ladder, the bidding-deadline test, zero-hour errors, basic statistics, interval coverage, the paired comparisons between tuned models and the imbalance-cost proxy. The centre-bias scripts import internal modules that are not in this repository, so only the analysis of the stored jobs can be rerun.

## Results

`results/` holds the CSV tables, the figures of the centre-bias test and the records of the individual searches. The file list is in `results/README.md`.

## Licence and citation

The code is under the MIT licence (`LICENSE`). The data have their own licence on Mendeley Data. Please cite the paper (`CITATION.cff`) and, if you use the data, the Mendeley Data record.
