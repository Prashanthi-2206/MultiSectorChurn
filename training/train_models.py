
import os
import joblib
import numpy as np
import pandas as pd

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
# CONFIGURATION
# ==========================================

MODEL_DIR = "models"
os.makedirs(MODEL_DIR, exist_ok=True)

DATASETS = {
    "BANK": "models/bank_prepared.pkl",
    "TELECOM": "models/telecom_prepared.pkl"
}

# ==========================================
# MACHINE LEARNING MODELS
# ==========================================

def create_models():

    rf = RandomForestClassifier(
        n_estimators=150,
        max_depth=12,
        random_state=42,
        class_weight="balanced"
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
        class_weight="balanced"
    )

    lr = LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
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
        voting="soft"
    )

    stacking = StackingClassifier(
        estimators=[
            ("rf", rf),
            ("gb", gb),
            ("et", et)
        ],
        final_estimator=LogisticRegression(
            max_iter=1000
        ),
        cv=5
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
# TRAIN AND EVALUATE
# ==========================================

def train_dataset(dataset_name, file_path):

    print("\n" + "=" * 60)
    print(f"TRAINING: {dataset_name}")
    print("=" * 60)

    data = joblib.load(file_path)

    # Expected format from prepare_data.py:
    # X_train, X_test, y_train, y_test

    X_train = data["X_train"]
    X_test = data["X_test"]
    y_train = data["y_train"]
    y_test = data["y_test"]

    models = create_models()

    results = []
    trained_models = {}

    for name, model in models.items():

        print(f"\nTraining {name}...")

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        probabilities = model.predict_proba(X_test)[:, 1]

        accuracy = accuracy_score(
            y_test, predictions
        )

        precision = precision_score(
            y_test, predictions, zero_division=0
        )

        recall = recall_score(
            y_test, predictions, zero_division=0
        )

        f1 = f1_score(
            y_test, predictions, zero_division=0
        )

        auc = roc_auc_score(
            y_test, probabilities
        )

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
    # COMPARE MODELS
    # ======================================

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="F1 Score",
        ascending=False
    )

    print("\n" + "=" * 60)
    print(f"{dataset_name} MODEL COMPARISON")
    print("=" * 60)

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
    # SAVE MODELS
    # ======================================

    joblib.dump(
        trained_models,
        f"models/{dataset_name.lower()}_all_models.pkl"
    )

    joblib.dump(
        best_model,
        f"models/{dataset_name.lower()}_best_model.pkl"
    )

    results_df.to_csv(
        f"models/{dataset_name.lower()}_results.csv",
        index=False
    )

    print(f"\nSaved best model: {dataset_name.lower()}_best_model.pkl")
    print(f"Saved comparison: {dataset_name.lower()}_results.csv")

    return results_df


# ==========================================
# MAIN PROGRAM
# ==========================================

if __name__ == "__main__":

    all_results = {}

    for dataset_name, file_path in DATASETS.items():

        if not os.path.exists(file_path):
            print(f"Dataset not found: {file_path}")
            continue

        all_results[dataset_name] = train_dataset(
            dataset_name,
            file_path
        )

    print("\n" + "=" * 60)
    print("ALL DATASET TRAINING COMPLETED!")
    print("=" * 60)
