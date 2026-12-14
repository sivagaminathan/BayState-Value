"""Train the BayState Value Greater Boston housing price prediction model.

Loads ``data/boston_housing.csv``, cleans missing values, splits into
train/val/test (60%/20%/20%), fits a ``DictVectorizer`` + tuned ``XGBRegressor``
pipeline, evaluates RMSE and MAE, and exports ``models/model.bin``.
"""

import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor


CATEGORICAL_COLS = ["town", "zip_code", "property_type"]
NUMERICAL_COLS = ["bedrooms", "bathrooms", "living_sqft", "lot_sqft", "year_built"]
FEATURE_COLS = CATEGORICAL_COLS + NUMERICAL_COLS
TARGET_COL = "price"


def load_and_clean_data(csv_path: Path) -> pd.DataFrame:
    """Load dataset and impute missing values deterministically."""
    df = pd.read_csv(csv_path, dtype={"zip_code": str})
    df["lot_sqft"] = df["lot_sqft"].fillna(0.0)
    df["year_built"] = df["year_built"].fillna(df["year_built"].median())
    return df


def prepare_features(df: pd.DataFrame) -> list[dict]:
    """Convert feature columns into a list of dicts for DictVectorizer."""
    return df[FEATURE_COLS].to_dict(orient="records")


def train_and_save(
    data_path: Path | None = None,
    model_path: Path | None = None,
) -> dict[str, float]:
    """Train the winning XGBoost pipeline and save it to disk."""
    project_root = Path(__file__).resolve().parent.parent
    data_path = data_path or (project_root / "data" / "boston_housing.csv")
    model_path = model_path or (project_root / "models" / "model.bin")
    model_path.parent.mkdir(parents=True, exist_ok=True)

    df = load_and_clean_data(data_path)

    # 60% train, 20% val, 20% test
    df_full_train, df_test = train_test_split(df, test_size=0.20, random_state=42)
    df_train, df_val = train_test_split(df_full_train, test_size=0.25, random_state=42)

    dv = DictVectorizer(sparse=False)
    X_train = dv.fit_transform(prepare_features(df_train))
    y_train = np.log1p(df_train[TARGET_COL].values)

    X_val = dv.transform(prepare_features(df_val))
    y_val_raw = df_val[TARGET_COL].values

    X_test = dv.transform(prepare_features(df_test))
    y_test_raw = df_test[TARGET_COL].values

    model = XGBRegressor(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    val_preds = np.expm1(model.predict(X_val))
    test_preds = np.expm1(model.predict(X_test))

    metrics = {
        "val_rmse": float(root_mean_squared_error(y_val_raw, val_preds)),
        "val_mae": float(mean_absolute_error(y_val_raw, val_preds)),
        "test_rmse": float(root_mean_squared_error(y_test_raw, test_preds)),
        "test_mae": float(mean_absolute_error(y_test_raw, test_preds)),
    }

    print(
        f"Validation -> RMSE: ${metrics['val_rmse']:,.2f} | MAE: ${metrics['val_mae']:,.2f}"
    )
    print(
        f"Test       -> RMSE: ${metrics['test_rmse']:,.2f} | MAE: ${metrics['test_mae']:,.2f}"
    )

    with open(model_path, "wb") as f_out:
        pickle.dump((dv, model), f_out)
    print(f"Saved model pipeline to {model_path}")

    return metrics


if __name__ == "__main__":
    train_and_save()
