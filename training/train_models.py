
import os
import joblib
import numpy as np
import pandas as pd
import shutil

from pathlib import Path
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    ExtraTreesClassifier,
    VotingClassifier,
    StackingClassifier
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

MODEL_DIR.mkdir(exist_ok=True)

DATASETS = {
    "BANK": MODEL_DIR / "bank_prepared.pkl",
    "TELECOM": MODEL_DIR / "telecom_prepared.pkl",
    "ECOMMERCE": MODEL_DIR / "ecommerce_prepared.pkl"
}


# ==========================================
# MACHINE LEARNING MODELS
# ==========================================

def create_models():

    rf = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

    gb = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        random_state=42
    )

    et = ExtraTreesClassifier(
        n_estimators=150,
        max_depth=12,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

    lr = LogisticRegression(
        max_iter=1000,
        class_weight="balanced",
        random_state=42
    )

    dt = DecisionTreeClassifier(
        max_depth=8,
        class_weight="balanced",
        random_state=42
    )

    voting = VotingClassifier(
        estimators=[
            ("rf", rf),
            ("gb", gb),
            ("et", et)
        ],
        voting="soft",
        n_jobs=-1
    )

    stacking = StackingClassifier(
        estimators=[
            ("rf", rf),
            ("gb", gb),
            ("et", et)
        ],
        final_estimator=LogisticRegression(
            max_iter=1000,
            random_state=42
        ),
        cv=5,
        n_jobs=-1
    )

    return {
        "Random Forest": rf,
        "Gradient Boosting": gb,
        "Extra Trees": et,
        "Logistic Regression": lr,
        "Decision Tree": dt,
        "Hybrid Voting Ensemble": voting,
        "Hybrid Stacking Ensemble": stacking
    }


# ==========================================
# TRAIN AND EVALUATE DATASET
# ==========================================

def train_dataset(dataset_name, file_path):

    print("\n" + "=" * 65)
    print(f"TRAINING: {dataset_name}")
    print("=" * 65)

    data = joblib.load(file_path)

    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    y_test = data["y_test"]

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Features:", X_train.shape[1])

    models = create_models()

    results = []
    trained_models = {}

    # ======================================
    # TRAIN EACH ALGORITHM
    # ======================================

    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        probabilities = model.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(y_test, predictions)

        precision = precision_score(
            y_test, predictions, zero_division=0
        )

        recall = recall_score(
            y_test, predictions, zero_division=0
        )

        f1 = f1_score(
            y_test, predictions, zero_division=0
        )

        auc = roc_auc_score(y_test, probabilities)

        results.append({
            "Model": name,
            "Accuracy": round(accuracy * 100, 2),
            "Precision": round(precision * 100, 2),
            "Recall": round(recall * 100, 2),
            "F1 Score": round(f1 * 100, 2),
            "ROC AUC": round(auc * 100, 2)
        })

        trained_models[name] = model

        print(f"Accuracy  : {accuracy * 100:.2f}%")
        print(f"Precision : {precision * 100:.2f}%")
        print(f"Recall    : {recall * 100:.2f}%")
        print(f"F1 Score  : {f1 * 100:.2f}%")
        print(f"ROC AUC   : {auc * 100:.2f}%")

    # ======================================
    # MODEL COMPARISON
    # ======================================

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="F1 Score",
        ascending=False
    ).reset_index(drop=True)

    print("\n" + "=" * 65)
    print(f"{dataset_name} MODEL COMPARISON")
    print("=" * 65)

    print(results_df.to_string(index=False))

    # ======================================
    # SELECT BEST MODEL
    # ======================================

    best_model_name = results_df.iloc[0]["Model"]

    best_model = trained_models[best_model_name]

    print("\nBest Model:", best_model_name)

    best_predictions = best_model.predict(X_test)

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            best_predictions,
            zero_division=0
        )
    )

    print("\nConfusion Matrix:")

    print(confusion_matrix(y_test, best_predictions))

    # ======================================
    # SAVE MODEL FILES
    # ======================================

    sector = dataset_name.lower()

    all_models_file = MODEL_DIR / f"{sector}_all_models.pkl"
    best_model_file = MODEL_DIR / f"{sector}_best_model.pkl"
    results_file = MODEL_DIR / f"{sector}_results.csv"

    joblib.dump(trained_models, all_models_file)

    joblib.dump(best_model, best_model_file)

    results_df.to_csv(results_file, index=False)

    print("\nSaved files:")
    print(all_models_file)
    print(best_model_file)
    print(results_file)

    print("\nCompleted:", dataset_name)

    return results_df


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    all_results = {}

    for dataset_name, file_path in DATASETS.items():

        if not file_path.exists():
            print(f"\nDataset not found: {file_path}")
            continue

        try:

            all_results[dataset_name] = train_dataset(
                dataset_name,
                file_path
            )

        except Exception as error:

            print(f"\nERROR training {dataset_name}:")
            print(error)

            raise

    # ======================================
    # FINAL SUMMARY
    # ======================================

    print("\n" + "=" * 65)
    print("ALL SECTOR TRAINING COMPLETED!")
    print("=" * 65)

    for sector, results in all_results.items():

        print(f"\n{sector}:")

        print(
            results[
                ["Model", "Accuracy", "F1 Score", "ROC AUC"]
            ].to_string(index=False)
        )

    print("\nTotal sectors trained:", len(all_results))

    print("\nAvailable sectors:")

    for sector in all_results:
        print("-", sector)

    print("\nTraining process finished!")
