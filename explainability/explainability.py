import os
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("results", exist_ok=True)


def explain_dataset(dataset_name):

    print("\n" + "=" * 55)
    print("SHAP EXPLAINABILITY:", dataset_name)
    print("=" * 55)

    # Load trained model and prepared data
    model = joblib.load(
        f"models/{dataset_name}_best_model.pkl"
    )

    data = joblib.load(
        f"models/{dataset_name}_prepared.pkl"
    )

    X_train = data["X_train"]
    X_test = data["X_test"]

    # Preserve feature names
    if isinstance(X_train, pd.DataFrame):
        feature_names = list(X_train.columns)
    else:
        feature_names = [
            f"Feature_{i+1}"
            for i in range(X_train.shape[1])
        ]

        X_train = pd.DataFrame(
            X_train, columns=feature_names
        )

        X_test = pd.DataFrame(
            X_test, columns=feature_names
        )

    # Small background and explanation samples
    background = X_train.sample(
        min(50, len(X_train)),
        random_state=42
    )

    explain_data = X_test.sample(
        min(20, len(X_test)),
        random_state=42
    )

    print("Features:", len(feature_names))
    print("Explaining customers:", len(explain_data))

    # Explain predicted churn probabilities
    explainer = shap.Explainer(
        model.predict_proba,
        background,
        algorithm="permutation"
    )

    shap_values = explainer(
        explain_data,
        max_evals=2 * len(feature_names) + 1
    )

    # Select churn class (class 1)
    values = np.asarray(shap_values.values)
    base_values = np.asarray(shap_values.base_values)

    if values.ndim == 3:
        values = values[:, :, 1]

    if base_values.ndim == 2:
        base_values = base_values[:, 1]

    explanation = shap.Explanation(
        values=values,
        base_values=base_values,
        data=explain_data.to_numpy(),
        feature_names=feature_names
    )

    # Save SHAP bar chart
    plt.figure()

    shap.plots.bar(
        explanation,
        max_display=15,
        show=False
    )

    plt.savefig(
        f"results/{dataset_name}_shap_bar.png",
        bbox_inches="tight"
    )

    plt.close()

    # Save SHAP summary plot
    plt.figure()

    shap.plots.beeswarm(
        explanation,
        max_display=15,
        show=False
    )

    plt.savefig(
        f"results/{dataset_name}_shap_summary.png",
        bbox_inches="tight"
    )

    plt.close()

    print("SHAP analysis completed!")
    print("Saved SHAP bar chart.")
    print("Saved SHAP summary chart.")


if __name__ == "__main__":

    explain_dataset("bank")
    explain_dataset("telecom")

    print("\nALL SHAP ANALYSIS COMPLETED!")