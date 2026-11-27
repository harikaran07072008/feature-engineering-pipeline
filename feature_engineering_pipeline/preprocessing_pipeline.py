"""Reusable, leak-free Scikit-Learn feature engineering and preprocessing pipeline."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "credit_default_risk.csv"
OUTPUT_DIR = BASE_DIR / "outputs"

NUMERIC_COLS = [
    "duration",
    "credit_amount",
    "installment_commitment",
    "residence_since",
    "age",
    "existing_credits",
    "num_dependents",
]
HIGH_CARD_CAT_COLS = ["purpose"]
LOW_CARD_CAT_COLS = [
    "checking_status",
    "credit_history",
    "savings_status",
    "employment",
    "personal_status",
    "other_parties",
    "property_magnitude",
    "other_payment_plans",
    "housing",
    "job",
    "own_telephone",
    "foreign_worker",
]


class CreditFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add leak-free row-wise domain ratio features without touching target or cross-row stats."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = X.copy()
        duration_safe = out["duration"].replace(0, np.nan)
        credits_safe = out["existing_credits"].replace(0, np.nan)
        out["credit_per_month"] = out["credit_amount"] / duration_safe
        out["amount_per_existing_credit"] = out["credit_amount"] / credits_safe
        return out


def build_preprocessor(
    numeric_cols: list[str] = NUMERIC_COLS,
    low_card_cols: list[str] = LOW_CARD_CAT_COLS,
    high_card_cols: list[str] = HIGH_CARD_CAT_COLS,
) -> Pipeline:
    """Build a reusable preprocessing pipeline with imputation, scaling, OHE, and target encoding."""
    engineered_num_cols = list(numeric_cols) + [
        "credit_per_month",
        "amount_per_existing_credit",
    ]

    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    low_card_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    high_card_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("target_enc", TargetEncoder(random_state=42)),
        ]
    )

    col_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, engineered_num_cols),
            ("cat_ohe", low_card_pipe, list(low_card_cols)),
            ("cat_target", high_card_pipe, list(high_card_cols)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("feature_engineer", CreditFeatureEngineer()),
            ("column_transformer", col_transformer),
        ]
    )


def build_model_pipeline(estimator) -> Pipeline:
    """Wrap any sklearn classifier with the reusable preprocessing pipeline."""
    return Pipeline(
        steps=[
            ("preprocess", build_preprocessor()),
            ("classifier", estimator),
        ]
    )


def main() -> None:
    plt.style.use("ggplot")
    OUTPUT_DIR.mkdir(exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns=["class"])
    y = (df["class"] == "bad").astype(int)

    # Split BEFORE any preprocessing or statistics to prevent data leakage
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"Train shape: {X_train.shape} | Test shape: {X_test.shape}")
    print(f"Train default rate: {y_train.mean():.3f} | Test default rate: {y_test.mean():.3f}")

    # Correlation analysis on X_train numeric + engineered features only
    train_engineered = CreditFeatureEngineer().transform(X_train)
    corr_cols = NUMERIC_COLS + ["credit_per_month", "amount_per_existing_credit"]
    corr_matrix = train_engineered[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
    ax.set_title("Training-Set Numeric & Engineered Feature Correlations")
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "numeric_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # Fit and evaluate Logistic Regression and Random Forest pipelines
    lr_pipe = build_model_pipeline(LogisticRegression(max_iter=1000, random_state=42))
    rf_pipe = build_model_pipeline(RandomForestClassifier(n_estimators=200, random_state=42))

    lr_pipe.fit(X_train, y_train)
    rf_pipe.fit(X_train, y_train)

    lr_probs = lr_pipe.predict_proba(X_test)[:, 1]
    rf_probs = rf_pipe.predict_proba(X_test)[:, 1]
    print(f"\nLogistic Regression Test ROC-AUC: {roc_auc_score(y_test, lr_probs):.4f}")
    print(f"Random Forest Test ROC-AUC:       {roc_auc_score(y_test, rf_probs):.4f}")
    print("\nRandom Forest Classification Report (Test):")
    print(classification_report(y_test, rf_pipe.predict(X_test), target_names=["good (0)", "bad (1)"]))

    # Imputation stress-test on X_test with simulated missingness
    X_test_missing = X_test.copy()
    X_test_missing.loc[X_test_missing.index[:10], "age"] = np.nan
    X_test_missing.loc[X_test_missing.index[10:20], "purpose"] = np.nan
    X_test_missing.loc[X_test_missing.index[20:30], "checking_status"] = np.nan
    missing_probs = rf_pipe.predict_proba(X_test_missing)[:, 1]
    print(f"Imputation stress-test (30 rows w/ NaNs) ROC-AUC: {roc_auc_score(y_test, missing_probs):.4f}")

    # Feature importance: Mutual Information vs. Random Forest on transformed X_train
    prep = rf_pipe.named_steps["preprocess"]
    X_train_tx = prep.transform(X_train)
    feature_names = prep.named_steps["column_transformer"].get_feature_names_out()

    mi_scores = mutual_info_classif(X_train_tx, y_train, random_state=42)
    rf_importances = rf_pipe.named_steps["classifier"].feature_importances_

    imp_df = pd.DataFrame(
        {
            "Feature": feature_names,
            "Mutual_Info": mi_scores,
            "RF_Importance": rf_importances,
        }
    )
    top_mi = imp_df.sort_values("Mutual_Info", ascending=False).head(12)
    top_rf = imp_df.sort_values("RF_Importance", ascending=False).head(12)

    print("\nTop 8 Features by Mutual Information:")
    print(top_mi[["Feature", "Mutual_Info"]].head(8).to_string(index=False))
    print("\nTop 8 Features by Random Forest Importance:")
    print(top_rf[["Feature", "RF_Importance"]].head(8).to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    top_mi.sort_values("Mutual_Info").plot(
        kind="barh", x="Feature", y="Mutual_Info", ax=axes[0], legend=False, color="teal"
    )
    axes[0].set_title("Top 12 Features — Mutual Information")
    axes[0].set_xlabel("MI Score")

    top_rf.sort_values("RF_Importance").plot(
        kind="barh", x="Feature", y="RF_Importance", ax=axes[1], legend=False, color="darkorange"
    )
    axes[1].set_title("Top 12 Features — Random Forest Importance")
    axes[1].set_xlabel("Gini Importance")

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "feature_importance_comparison.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
