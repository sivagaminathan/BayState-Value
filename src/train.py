"""Train the BayState Value v2 Greater Boston sold-price prediction models.

Loads ``data/boston_housing.csv`` (real 2024+ MassGIS sales), splits into
train/val/test (60%/20%/20%), fits two ``DictVectorizer`` + ``XGBRegressor``
pipelines (features-only and features + assessed_value), evaluates RMSE, MAE,
MdAPE, and PPE20, and exports ``models/model.bin``.
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor


CATEGORICAL_COLS = ["town", "zip_code", "property_type", "style"]
NUMERICAL_COLS = ["rooms", "stories", "living_sqft", "lot_sqft", "year_built"]
BASE_FEATURES = CATEGORICAL_COLS + NUMERICAL_COLS
ASSESSED_FEATURES = BASE_FEATURES + ["assessed_value"]
TARGET_COL = "price"


def _eval_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute RMSE, MAE, MdAPE (%), and PPE20 (% within +/-20%)."""
    ape = np.abs(y_true - y_pred) / y_true * 100.0
    return {
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "mdape": float(np.median(ape)),
        "ppe20": float(np.mean(ape <= 20.0) * 100.0),
    }


def _fit_xgb(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    df_test: pd.DataFrame,
    feature_cols: list[str],
) -> tuple[DictVectorizer, XGBRegressor, dict[str, float], dict[str, float]]:
    """Fit a DictVectorizer + XGBRegressor pipeline and return val/test metrics."""
    dv = DictVectorizer(sparse=False)
    X_train = dv.fit_transform(df_train[feature_cols].to_dict(orient="records"))
    y_train = np.log1p(df_train[TARGET_COL].values)

    X_val = dv.transform(df_val[feature_cols].to_dict(orient="records"))
    X_test = dv.transform(df_test[feature_cols].to_dict(orient="records"))

    model = XGBRegressor(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=5,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    val_metrics = _eval_metrics(df_val[TARGET_COL].values, np.expm1(model.predict(X_val)))
    test_metrics = _eval_metrics(df_test[TARGET_COL].values, np.expm1(model.predict(X_test)))
    return dv, model, val_metrics, test_metrics


def train_and_save(
    data_path: Path | None = None,
    model_path: Path | None = None,
) -> dict[str, dict[str, float]]:
    """Train both v2 sold-price pipelines and save them to disk."""
    project_root = Path(__file__).resolve().parent.parent
    data_path = data_path or (project_root / "data" / "boston_housing.csv")
    model_path = model_path or (project_root / "models" / "model.bin")
    model_path.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path, dtype={"zip_code": str, "sale_date": str})

    df_full_train, df_test = train_test_split(df, test_size=0.20, random_state=42)
    df_train, df_val = train_test_split(df_full_train, test_size=0.25, random_state=42)

    dv_base, model_base, val_base, test_base = _fit_xgb(df_train, df_val, df_test, BASE_FEATURES)
    dv_assess, model_assess, val_assess, test_assess = _fit_xgb(
        df_train, df_val, df_test, ASSESSED_FEATURES
    )

    print("1) Property Features Only -> Sale Price:")
    print(
        f"   Val  -> RMSE: ${val_base['rmse']:,.2f} | MAE: ${val_base['mae']:,.2f} "
        f"| MdAPE: {val_base['mdape']:.1f}% | PPE20: {val_base['ppe20']:.1f}%"
    )
    print(
        f"   Test -> RMSE: ${test_base['rmse']:,.2f} | MAE: ${test_base['mae']:,.2f} "
        f"| MdAPE: {test_base['mdape']:.1f}% | PPE20: {test_base['ppe20']:.1f}%"
    )

    print("2) Features + Assessed Value -> Sale Price:")
    print(
        f"   Val  -> RMSE: ${val_assess['rmse']:,.2f} | MAE: ${val_assess['mae']:,.2f} "
        f"| MdAPE: {val_assess['mdape']:.1f}% | PPE20: {val_assess['ppe20']:.1f}%"
    )
    print(
        f"   Test -> RMSE: ${test_assess['rmse']:,.2f} | MAE: ${test_assess['mae']:,.2f} "
        f"| MdAPE: {test_assess['mdape']:.1f}% | PPE20: {test_assess['ppe20']:.1f}%"
    )

    bundle = {
        "dv_base": dv_base,
        "model_base": model_base,
        "dv_assess": dv_assess,
        "model_assess": model_assess,
    }
    with open(model_path, "wb") as f_out:
        pickle.dump(bundle, f_out)
    print(f"Saved v2 model bundle to {model_path}")

    return {"val_base": val_base, "test_base": test_base, "val_assess": val_assess, "test_assess": test_assess}


if __name__ == "__main__":
    train_and_save()
