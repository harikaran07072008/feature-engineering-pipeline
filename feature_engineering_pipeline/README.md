# Feature Engineering & Leak-Free Preprocessing Pipeline

Reusable, leak-free Scikit-Learn preprocessing pipeline on the **Credit Default Risk (`credit-g`)** dataset (`1,000` rows × `21` columns).

## Highlights
- **Leakage Prevention:** Stratified `train_test_split` performed *before* correlation analysis, imputation, scaling, encoding, or feature selection.
- **Custom Feature Engineering (`CreditFeatureEngineer`):** Adds row-wise domain ratios (`credit_per_month`, `amount_per_existing_credit`).
- **Reusable `ColumnTransformer` + `Pipeline` (`preprocessing_pipeline.py`):**
  - Numeric features: `SimpleImputer(strategy="median")` + `StandardScaler()`
  - Low-cardinality categoricals: `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`
  - High-cardinality categoricals (`purpose`): `SimpleImputer(strategy="constant")` + cross-fitted `TargetEncoder`
- **Feature Importance Analysis:** Compares **Mutual Information (`mutual_info_classif`)** and **Random Forest** feature rankings.

## Files
- `feature_engineering_pipeline.ipynb` — Executed Jupyter Notebook with correlation heatmap, pipeline evaluation, imputation stress-test, and feature importance charts.
- `preprocessing_pipeline.py` — Reusable Scikit-Learn module (`CreditFeatureEngineer`, `build_preprocessor`, `build_model_pipeline`).
- `credit_default_risk.csv` — German Credit Default Risk dataset (`1,000` × `21`).
- `outputs/` — Saved correlation heatmap and feature importance comparison plots.

## How to Run
```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
python preprocessing_pipeline.py
```
Or open the interactive notebook:
```bash
jupyter notebook feature_engineering_pipeline.ipynb
```
