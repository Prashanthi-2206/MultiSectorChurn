
from flask import Flask, render_template, request
import pandas as pd
import joblib
import os
import shap
import numpy as np
from scipy import sparse
app = Flask(__name__)

# =====================================
# LOAD TRAINED MODELS AND PREPROCESSORS
# =====================================

MODELS = {}
PREPROCESSORS = {}

for sector in ["bank", "telecom"]:

    model_path = f"models/{sector}_best_model.pkl"
    data_path = f"models/{sector}_prepared.pkl"

    if not os.path.exists(model_path):
        raise FileNotFoundError(model_path)

    if not os.path.exists(data_path):
        raise FileNotFoundError(data_path)

    MODELS[sector] = joblib.load(model_path)

    prepared_data = joblib.load(data_path)

    PREPROCESSORS[sector] = prepared_data["preprocessor"]

# =====================================
# SHAP EXPLAINER INITIALIZATION
# =====================================

EXPLAINERS = {}
FEATURE_NAMES = {}

for sector in ["bank", "telecom"]:

    prepared_data = joblib.load(
        f"models/{sector}_prepared.pkl"
    )

    X_train = prepared_data["X_train"]

    # Get feature names
    if isinstance(X_train, pd.DataFrame):
        feature_names = list(X_train.columns)
        background = X_train.sample(
            min(20, len(X_train)),
            random_state=42
        )
    else:
        X_train_array = X_train.toarray() if sparse.issparse(X_train) else np.asarray(X_train)

        try:
            feature_names = list(
                PREPROCESSORS[sector].get_feature_names_out()
            )
        except Exception:
            feature_names = [
                f"Feature_{i+1}"
                for i in range(X_train_array.shape[1])
            ]

        background = X_train_array[
            :min(20, len(X_train_array))
        ]

    FEATURE_NAMES[sector] = feature_names

    # Create model-agnostic SHAP explainer
    EXPLAINERS[sector] = shap.Explainer(
        MODELS[sector].predict_proba,
        background,
        algorithm="permutation"
    )

print("SHAP explainers loaded successfully!")

# =====================================
# HOME PAGE
# =====================================

@app.route("/")
def home():

    sector = request.args.get("sector", "")

    if sector not in ["bank", "telecom"]:
        sector = ""

    return render_template(
        "index.html",
        sector=sector
    )

# =====================================
# INDIVIDUAL CUSTOMER EXPLANATION
# =====================================

def explain_customer(sector, processed_data):

    feature_names = FEATURE_NAMES[sector]

    # Convert transformed input to a dense array
    if sparse.issparse(processed_data):
        processed_data = processed_data.toarray()

    processed_array = np.asarray(processed_data)

    customer_df = pd.DataFrame(
        processed_array,
        columns=feature_names
    )

    explainer = EXPLAINERS[sector]

    explanation = explainer(
        customer_df,
        max_evals=2 * len(feature_names) + 1
    )

    shap_values = np.asarray(explanation.values)

    # Extract churn class (class 1)
    if shap_values.ndim == 3:
        customer_values = shap_values[0, :, 1]

    elif shap_values.ndim == 2:
        customer_values = shap_values[0, :]

    else:
        raise ValueError("Unexpected SHAP output shape")

    # Sort features by absolute SHAP contribution
    feature_importance = []

    for name, value in zip(
        feature_names,
        customer_values
    ):

        feature_importance.append({
            "name": name,
            "value": float(value),
            "impact": round(abs(float(value)) * 100, 2),
            "direction": (
                "Increases churn risk"
                if value > 0
                else "Reduces churn risk"
            ),
            "color": (
                "danger" if value > 0 else "success"
            )
        })

    feature_importance.sort(
        key=lambda item: abs(item["value"]),
        reverse=True
    )

    return feature_importance[:5]

# =====================================
# CUSTOMER PREDICTION
# =====================================

@app.route("/predict", methods=["POST"])
def predict():

    sector = request.form.get("sector")

    if sector not in ["bank", "telecom"]:
        return "Invalid sector", 400

    try:

        # BANK CUSTOMER INPUT
        if sector == "bank":

            customer = {
                "credit_score": float(request.form["credit_score"]),
                "country": request.form["country"],
                "gender": request.form["gender"],
                "age": float(request.form["age"]),
                "tenure": float(request.form["tenure"]),
                "balance": float(request.form["balance"]),
                "products_number": int(request.form["products_number"]),
                "credit_card": int(request.form["credit_card"]),
                "active_member": int(request.form["active_member"]),
                "estimated_salary": float(request.form["estimated_salary"])
            }

        # TELECOM CUSTOMER INPUT
        else:

            customer = {
                "gender": request.form["gender"],
                "SeniorCitizen": int(request.form["SeniorCitizen"]),
                "Partner": request.form["Partner"],
                "Dependents": request.form["Dependents"],
                "tenure": float(request.form["tenure"]),
                "PhoneService": request.form["PhoneService"],
                "MultipleLines": request.form["MultipleLines"],
                "InternetService": request.form["InternetService"],
                "OnlineSecurity": request.form["OnlineSecurity"],
                "OnlineBackup": request.form["OnlineBackup"],
                "DeviceProtection": request.form["DeviceProtection"],
                "TechSupport": request.form["TechSupport"],
                "StreamingTV": request.form["StreamingTV"],
                "StreamingMovies": request.form["StreamingMovies"],
                "Contract": request.form["Contract"],
                "PaperlessBilling": request.form["PaperlessBilling"],
                "PaymentMethod": request.form["PaymentMethod"],
                "MonthlyCharges": float(request.form["MonthlyCharges"]),
                "TotalCharges": float(request.form["TotalCharges"])
            }

        # CONVERT INPUT INTO DATAFRAME
        input_df = pd.DataFrame([customer])

        # APPLY ORIGINAL PREPROCESSING
        preprocessor = PREPROCESSORS[sector]

        processed_data = preprocessor.transform(input_df)

        # LOAD SELECTED MODEL
        model = MODELS[sector]

        # PREDICTION
        prediction = int(model.predict(processed_data)[0])

        # CHURN PROBABILITY
        probabilities = model.predict_proba(processed_data)[0]

        classes = list(model.classes_)
        churn_index = classes.index(1)

        churn_probability = float(
            probabilities[churn_index] * 100
        )
        # Generate individual customer explanation
        shap_factors = explain_customer(
            sector,
           processed_data
        )

        if prediction == 1:

            status = "Customer Likely to Churn"

            recommendation = (
                "Contact the customer, understand their concerns, "
                "and consider personalized retention offers."
            )

        else:

            status = "Customer Likely to Stay"

            recommendation = (
                "Maintain customer engagement and continue "
                "providing quality services."
            )

        return render_template(
            "index.html",
            sector=sector,
            prediction=status,
            probability=round(churn_probability, 2),
            recommendation=recommendation,
             shap_factors=shap_factors
        )

    except (ValueError, KeyError) as error:

        return render_template(
            "index.html",
            sector=sector,
            error=f"Invalid or missing customer input: {error}"
        )

    except Exception as error:

        app.logger.exception("Prediction failed")

        return render_template(
            "index.html",
            sector=sector,
            error=f"Prediction failed: {error}"
        )


# =====================================
# RUN APPLICATION
# =====================================

if __name__ == "__main__":

    app.run(debug=True)
