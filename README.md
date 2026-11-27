# Feature Engineering & Leak-Free Preprocessing Pipeline

Reusable, leak-free Scikit-Learn preprocessing pipeline on the **Credit Default Risk (`credit-g`)** dataset (`1,000` rows × `21` columns).

## Project Files (`feature_engineering_pipeline/`)
- [`feature_engineering_pipeline.ipynb`](feature_engineering_pipeline/feature_engineering_pipeline.ipynb) — Executed Jupyter Notebook with correlation heatmap, pipeline evaluation, imputation stress-test, and feature importance analysis.
- [`preprocessing_pipeline.py`](feature_engineering_pipeline/preprocessing_pipeline.py) — Reusable Scikit-Learn module (`CreditFeatureEngineer`, `build_preprocessor`, `build_model_pipeline`).
- [`credit_default_risk.csv`](feature_engineering_pipeline/credit_default_risk.csv) — Credit Default Risk dataset (`1,000` × `21`).

## Key Highlights
- **Zero Data Leakage:** Stratified `train_test_split` (`800` train / `200` test) performed *before* correlation analysis, imputation, scaling, encoding, or feature selection.
- **Reusable `ColumnTransformer` + `Pipeline`:** Median imputation + `StandardScaler` (numeric), mode imputation + `OneHotEncoder` (low-cardinality categoricals), and cross-fitted `TargetEncoder` (`purpose`).
- **Results:** Logistic Regression ROC-AUC `0.7880`, Random Forest ROC-AUC `0.7819`; engineered `credit_per_month` ranked #1 by Random Forest importance (`0.0833`).

## Visualizations
![Correlation Heatmap](feature_engineering_pipeline/outputs/numeric_correlation_heatmap.png)
![Feature Importance Comparison](feature_engineering_pipeline/outputs/feature_importance_comparison.png)

## How to Run
```bash
cd feature_engineering_pipeline
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
python preprocessing_pipeline.py
```
