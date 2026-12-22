# Results

CSV tables from the runs behind the paper. They were written by our own run scripts, not by `hydropower_forecast.py`, and are copied here unchanged except for a few renamed files and the three files marked "derived". RMSE and MAE are in MWh/h unless the column says daily (MWh/day). The scenario is S2 unless the folder name says otherwise. Means are taken over the three test years (2023-2025). Tuned tree and hurdle models are also averaged over the search seeds 42, 43 and 44.

| file | paper table or figure |
|---|---|
| `main_S2/table_hourly_S2.csv` | Main results, hourly, with default and GWO-tuned settings. The columns `RMSE_<year>` and `R2_<year>` give the by-year table |
| `main_S2/table_daily_from_hourly_S2.csv` | Main results, daily totals obtained by summing the hourly forecasts |
| `main_S2/table_hourly_S3_same_models.csv`, `table_daily_from_hourly_S3_same_models.csv` | The same models in scenario S3 (comparison column of the by-year table) |
| `main_S2/table_S2_minus_S3_with_ci.csv` | S2 minus S3 differences with 95 % block-bootstrap ranges (by-year table) |
| `main_S2/preds_S2.csv.gz` | Test-year predictions of all S2 models (hourly, 11 MB); input of the KGE table |
| `table_kge_S2.csv` | NSE (= R²), KGE and its components r, alpha, beta, and KGE of the daily totals. Derived: made by `scripts/make_kge_table.py` from `main_S2/preds_S2.csv.gz` |
| `table_hyperparameters_median.csv` | Search ranges and the median, minimum and maximum of the selected settings over nine searches (the two hyper-parameter tables). Derived from the stored search results; the same medians are in `../configs/selected_hyperparameters.json` |
| `optimisers/S3_five_methods_*.csv` | Comparison of GWO, random search, PSO, DE and TPE (scenario S3, 54 evaluations): `summary` = mean test RMSE per model and method, `paired` = paired differences with block-bootstrap ranges, `runs` = every single search, `rf_consistency` = random forest with 40 and 300 trees |
| `optimisers/S3_seven_methods_*.csv` | The same with WOA and CMA-ES added (table of the two additional methods and the convergence figure with all seven methods). In `paired`, `mean_diff_RMSE` is RMSE(`optimiser`) minus RMSE(`reference`), negative = `optimiser` better |
| `optimisers/S2_lightgbm_seven_methods_*.csv` | Repetition for LightGBM in scenario S2 (44 features) with all seven methods |
| `S1/table_S1_hourly_daily.csv`, `S1/table_S1_S2_S3_comparison.csv` | Scenario S1 (no production history), with S2 and S3 side by side. The Hurdle + residual GRU rows are marked in the `NOTE` column: that model uses production history in its residual stage and is not a valid S1 result; the paper leaves it out |
| `hurdle_threshold/hurdleEV.csv` | Label-threshold sensitivity of Hurdle-EV with GWO (0.05, 0.1, 0.2, 0.5 MWh; stored settings, no re-tuning); `perfold.csv` by test year and seed; `pipeline_*.csv` the hurdle + residual GRU repetition (seed 42) |
| `table_zero_hours_training_S3.csv` | Removing zero-production hours from training (default LightGBM, S3). Derived: the original file had Turkish row labels, translated here |
| `leakage_ablation_S2/table_ladder_ablation_S2.csv` | Leakage ladder and feature-group ablation in scenario S2 (default LightGBM and Ridge; overlapping tuning for LightGBM) |
| `weather_test/weather_test.csv` | Forecast-weather test, RMSE of default and tuned LightGBM, XGBoost and Hurdle-EV. Columns: `era` observed ERA5 weather (main table), `a` trained on ERA5 and tested on the Open-Meteo historical-forecast archive, `c` trained on ERA5 plus forecast weather and tested on forecast weather, `a_p1` GFS forecast issued the previous day, `b` trained and tested on forecast weather. `ci_vs_era.csv` has the paired ranges, `reproduction_check.csv` shows that the `era` column equals the main table |

## Not in this repository

The following tables have no CSV here and no flag in `hydropower_forecast.py`: the S3 leakage ladder, the bidding-deadline experiment, the zero-hour error table, basic statistics, prediction-interval coverage, and the paired comparisons between the tuned models (Section 4.1). `--bootstrap` gives paired differences against one reference model only. The imbalance-cost tables need market prices, which are not shared. Predictions other than the S2 predictions are left out to keep the repository small.

## Centre-bias test (Discussion of the paper)

The test asks whether the search methods do well only because the best settings lie near the centre of the search box. Part A measures the distance of the stored best solutions of the seven methods from the box centre. Part B repeats the 54-evaluation searches for LightGBM and the Hurdle-EV trees (S3, test years 2023-2025, seeds 42-44) in a box of the same width, moved so that the typical best position is off-centre. The files are in `centre_bias/`, the code in `../scripts/centre_bias/`.

| file | content |
|---|---|
| `shifted_bounds.json` | bounds of the shifted box per model part (`lgbm`, `hurA`, `hurB`), 7 parameters each; written by `scripts/centre_bias/make_shift.py` |
| `tables/A_*.csv` | Part A: distance of initial points, best points and all evaluated points from the box centre (`A_runs_distance` per run, `A_distance_by_method`, `A_distance_by_kind_method`), position of the best solution per parameter (`A_best_position_per_dim*.csv`), check that the methods share the same initial points (`A_initial_points_check`) |
| `tables/B_shifted_box_definition.csv` | original and shifted bounds per parameter |
| `tables/B_runs_all.csv` | every search run in both boxes (test and validation RMSE, failures, runtime) |
| `tables/B_summary_orig_vs_shift.csv`, `B_test_rmse_per_year.csv`, `B_box_effect_per_method.csv` | test RMSE by method in the original and the shifted box, by year, and the box effect with block-bootstrap ranges |
| `tables/B_ranking.csv`, `B_paired_gwo_vs_others.csv` | method ranking in the two boxes (rank correlation) and paired GWO-minus-other differences in both boxes |
| `tables/B_distance_by_method_*.csv`, `B_runs_distance_shifted_box.csv`, `B_best_position_median_shifted_box.csv` | where the methods search and end inside the shifted box |
| `tables/B_validation_cost_of_shift.csv`, `B_hurdle_*.csv`, `B_lgbm_val_cv.csv` | validation score in the two boxes, hurdle components |
| `figures/fig_e14_A_centre_distance.png/.pdf` | figure of Part A (distance from the centre, position of best solutions) |
| `figures/fig_e14_B_shift_comparison.png/.pdf` | figure of Part B (RMSE per method in both boxes, paired GWO differences) |
| `orig_box/jobs/*.json`, `shifted_box/jobs/*.json` | per-search records (the 54 evaluated points, the fitness curve, selected settings, test and validation RMSE); inputs of the analysis scripts. File name: `<model>_<method>_<year>_<seed>.json` |

Set `CB_DIR` to use another results folder.

- `part_a.py` makes the Part A tables and figure from `orig_box/jobs`. `make_shift.py` builds `shifted_bounds.json` from `A_best_position_per_dim.csv`. `part_b_diag.py` gives diagnostics of the shifted-box runs from `shifted_box/jobs`. These three run on the stored jobs and reproduce the shipped tables, apart from row order and a `src` label in two files.
- `analyze_e14.py` makes the Part B tables, bootstraps and figure. It also needs the test predictions of every search (`<box>/preds/*.csv.gz`), which are not stored here, so it cannot be rerun.
- `run_e14.py`, `opt12.py` and `opt.py` are the runner and the seven search methods. They import the internal modules `hes_v2` and `hes_lib` (path in `HES_ROOT`), which are not part of this repository. `hydropower_forecast.py --tuner <method>` is a standalone implementation of the same methods for scenario S2.
- The scripts contain no price data and no data files.
