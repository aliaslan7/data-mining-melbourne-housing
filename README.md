# Melbourne Housing: Effect of Data Preprocessing on Gradient Boosting

Data Mining course project. **Problem:** regression (house price prediction).
**Algorithm:** `GradientBoostingRegressor`. **Data:** Kaggle *Melbourne Housing Snapshot* (`melb_data.csv`, 13,580 rows, 21 columns).

The project compares the same model before preprocessing (**Experiment I**) and after cleaning, feature engineering,
normalization and feature selection (**Experiment II**), using the same train/test split and model parameters.
Preprocessing steps that learn from data (imputation, scaling, selection, PCA) are fitted on the training set only (no data leakage).

## Results (test set, 2,716 rows)

| | MAE | RMSE | R² |
|---|---|---|---|
| Experiment I (raw) | 187,222 | 287,940 | 0.791 |
| Experiment II (preprocessed) | 187,474 | 292,346 | 0.785 |

On this tree-based model the preprocessing did not reduce the error. Ablation and method comparison tables
(missing values, outliers, normalization, discretization, feature selection, sampling) are in `outputs/tables/`
(`15_*` and `16_*`), plots in `outputs/figures/`.

## Run

```bash
pip install -r requirements.txt
# download melb_data.csv into data/ (see data/README.md)
python src/run_project.py          # ~2 min; writes tables, figures and processed data into outputs/
```

## Layout

```
src/run_project.py   statistics, visualization, distance measures, Experiment I/II, extra experiments
outputs/tables/      all result tables (CSV/JSON)
outputs/figures/     all plots
outputs/results.json collected results
data/                put melb_data.csv here
```
