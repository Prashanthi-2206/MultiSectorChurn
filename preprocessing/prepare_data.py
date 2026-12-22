
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "datasets"
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

# Dataset configuration
datasets = {
    "bank": {
        "file": "Bank Customer Churn Prediction.csv",
        "target": "churn",
        "drop": ["customer_id"]
    },
    "telecom": {
        "file": "WA_Fn-UseC_-Telco-Customer-Churn.csv",
        "target": "Churn",
        "drop": ["customerID"]
    },
    "ecommerce": {
        "file": "E Commerce Customer Insights and Churn Dataset.csv",
        "target": "subscription_status",
        "drop": ["customer_id"]
    }
}

for sector, config in datasets.items():

    print("\n" + "=" * 55)
    print("PREPARING:", sector.upper())
    print("=" * 55)

    # Load dataset
    df = pd.read_csv(DATA_DIR / config["file"])

    # Clean telecom TotalCharges
    if sector == "telecom":
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"], errors="coerce"
        )

    # Ecommerce target preparation
    if sector == "ecommerce":

        df[config["target"]] = (
            df[config["target"]]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        print("Original subscription status:")
        print(df[config["target"]].value_counts())

        # Exclude paused customers because their churn
        # status is ambiguous for binary classification.
        df = df[
            df[config["target"]].isin(["active", "cancelled"])
        ].copy()

    # Separate target
    y = df[config["target"]]

    if sector == "telecom":
        y = y.map({"No": 0, "Yes": 1})

    elif sector == "ecommerce":
        y = y.map({
            "active": 0,
            "cancelled": 1
        })

    # Bank target is already binary
    else:
        y = pd.to_numeric(y, errors="coerce")

    # Validate target
    if y.isna().any():
        raise ValueError(
            f"Missing or invalid target values found in {sector}"
        )

    X = df.drop(
        columns=[config["target"]] + [
            col for col in config["drop"] if col in df.columns
        ]
    )

    # Identify column types
    numeric_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    # Numerical preprocessing
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    # Combine preprocessing
    transformers = []

    if numeric_columns:
        transformers.append(
            ("num", numeric_pipeline, numeric_columns)
        )

    if categorical_columns:
        transformers.append(
            ("cat", categorical_pipeline, categorical_columns)
        )

    preprocessor = ColumnTransformer(transformers)

    # Split before fitting preprocessing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Fit only on training data
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    # Get transformed feature names
    feature_names = preprocessor.get_feature_names_out()

    # Save prepared data and preprocessing object
    result = {
        "X_train": X_train_processed,
        "X_test": X_test_processed,
        "y_train": y_train.to_numpy(),
        "y_test": y_test.to_numpy(),
        "feature_names": feature_names,
        "preprocessor": preprocessor,
        "input_columns": X.columns.tolist(),
        "sector": sector
    }

    output_file = MODEL_DIR / f"{sector}_prepared.pkl"
    joblib.dump(result, output_file)

    print("Original records:", len(df))
    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Original features:", X.shape[1])
    print("Processed features:", X_train_processed.shape[1])
    print("Training churn cases:", int(y_train.sum()))
    print("Testing churn cases:", int(y_test.sum()))
    print("Saved:", output_file)

print("\nAll three datasets prepared successfully!")
