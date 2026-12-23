import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import os
import plotly.express as px
from scipy import sparse

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Multi-Sector Churn AI",
    page_icon="📊",
    layout="wide"
)

# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
.block-container {
    padding-top: 2rem;
}
.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #183153;
}
.subtitle {
    color: #64748b;
    font-size: 16px;
}
div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e2e8f0;
    padding: 18px;
    border-radius: 12px;
    box-shadow: 0 3px 12px rgba(0,0,0,0.04);
}
.stButton button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    height: 45px;
    font-weight: 600;
}
</style>
""", unsafe_allow_html=True)

# ==========================================
# LOAD MODELS AND SHAP EXPLAINERS
# ==========================================

@st.cache_resource
def load_models():

    models = {}
    preprocessors = {}
    explainers = {}
    feature_names = {}

    for sector in ["bank", "telecom", "ecommerce"]:

        model_path = f"models/{sector}_best_model.pkl"
        data_path = f"models/{sector}_prepared.pkl"

        if sector == "ecommerce" and not (
            os.path.exists(model_path) and os.path.exists(data_path)
        ):
            continue

        if not os.path.exists(model_path):
            raise FileNotFoundError(model_path)

        if not os.path.exists(data_path):
            raise FileNotFoundError(data_path)

        models[sector] = joblib.load(model_path)

        prepared = joblib.load(data_path)

        preprocessors[sector] = prepared["preprocessor"]

        X_train = prepared["X_train"]

        if isinstance(X_train, pd.DataFrame):

            names = list(X_train.columns)

            background = X_train.sample(
                min(20, len(X_train)),
                random_state=42
            )

        else:

            X_array = (
                X_train.toarray()
                if sparse.issparse(X_train)
                else np.asarray(X_train)
            )

            try:
                names = list(
                    preprocessors[sector].get_feature_names_out()
                )
            except Exception:
                names = [
                    f"Feature_{i+1}"
                    for i in range(X_array.shape[1])
                ]

            background = X_array[:min(20, len(X_array))]

        feature_names[sector] = names

        explainers[sector] = shap.Explainer(
            models[sector].predict_proba,
            background,
            algorithm="permutation"
        )

    return models, preprocessors, explainers, feature_names


# ==========================================
# SHAP EXPLANATION FUNCTION
# ==========================================

def explain_customer(sector, processed_data,
                     explainers, feature_names):

    if sparse.issparse(processed_data):
        processed_data = processed_data.toarray()

    processed_array = np.asarray(processed_data)

    customer_df = pd.DataFrame(
        processed_array,
        columns=feature_names[sector]
    )

    explanation = explainers[sector](
        customer_df,
        max_evals=2 * len(feature_names[sector]) + 1
    )

    values = np.asarray(explanation.values)

    if values.ndim == 3:
        shap_values = values[0, :, 1]

    elif values.ndim == 2:
        shap_values = values[0, :]

    else:
        raise ValueError("Unexpected SHAP output shape")

    results = []

    for name, value in zip(
        feature_names[sector],
        shap_values
    ):

        results.append({
            "Feature": name,
            "SHAP Value": float(value),
            "Impact": abs(float(value)),
            "Effect": (
                "Increases churn risk"
                if value > 0
                else "Reduces churn risk"
            )
        })

    results.sort(
        key=lambda x: x["Impact"],
        reverse=True
    )

    return pd.DataFrame(results[:10])


# ==========================================
# CUSTOMER INPUT FORMS
# ==========================================

def bank_inputs():

    st.subheader("🏦 Bank Customer Details")

    col1, col2 = st.columns(2)

    with col1:

        credit_score = st.number_input(
            "Credit Score",
            300, 900, 650
        )

        country = st.selectbox(
            "Country",
            ["France", "Germany", "Spain"]
        )

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        age = st.number_input(
            "Age",
            18, 100, 35
        )

        tenure = st.number_input(
            "Tenure (Years)",
            0, 10, 5
        )

    with col2:

        balance = st.number_input(
            "Account Balance",
            min_value=0.0,
            value=50000.0
        )

        products_number = st.selectbox(
            "Number of Products",
            [1, 2, 3, 4]
        )

        credit_card = st.selectbox(
            "Has Credit Card?",
            [1, 0],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        active_member = st.selectbox(
            "Active Member?",
            [1, 0],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        estimated_salary = st.number_input(
            "Estimated Salary",
            min_value=0.0,
            value=50000.0
        )

    return {
        "credit_score": credit_score,
        "country": country,
        "gender": gender,
        "age": age,
        "tenure": tenure,
        "balance": balance,
        "products_number": products_number,
        "credit_card": credit_card,
        "active_member": active_member,
        "estimated_salary": estimated_salary
    }


def telecom_inputs():

    st.subheader("📱 Telecom Customer Details")

    col1, col2 = st.columns(2)

    with col1:

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        senior = st.selectbox(
            "Senior Citizen",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        partner = st.selectbox(
            "Partner",
            ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Dependents",
            ["Yes", "No"]
        )

        tenure = st.number_input(
            "Tenure (Months)",
            0, 100, 12
        )

        phone = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )

        multiple = st.selectbox(
            "Multiple Lines",
            ["No phone service", "No", "Yes"]
        )

        internet = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        security = st.selectbox(
            "Online Security",
            ["No internet service", "No", "Yes"]
        )

        backup = st.selectbox(
            "Online Backup",
            ["No internet service", "No", "Yes"]
        )

    with col2:

        device = st.selectbox(
            "Device Protection",
            ["No internet service", "No", "Yes"]
        )

        support = st.selectbox(
            "Tech Support",
            ["No internet service", "No", "Yes"]
        )

        tv = st.selectbox(
            "Streaming TV",
            ["No internet service", "No", "Yes"]
        )

        movies = st.selectbox(
            "Streaming Movies",
            ["No internet service", "No", "Yes"]
        )

        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        monthly = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=70.0
        )

        total = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=840.0
        )

    return {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": device,
        "TechSupport": support,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total
    }


def ecommerce_inputs():

    st.subheader("🛒 E-Commerce Customer Details")

    col1, col2 = st.columns(2)

    categories = ["Beauty", "Clothing", "Electronics", "Home", "Sports"]

    with col1:

        age = st.number_input("Age", 18, 100, 35)

        gender = st.selectbox("Gender", ["Female", "Male", "Other"])

        country = st.selectbox(
            "Country",
            ["Canada", "Germany", "India", "Pakistan", "UK", "USA"]
        )

        account_age = st.number_input(
            "Days Since Signup", 0, 5000, 730
        )

        recency = st.number_input(
            "Days Since Last Purchase", 0, 5000, 90
        )

        frequency = st.number_input(
            "Purchase Frequency", 1, 100, 20
        )

    with col2:

        cancellations = st.number_input(
            "Cancelled Orders", 0, 20, 0
        )

        preferred = st.selectbox("Preferred Category", categories)

        category = st.selectbox("Latest Order Category", categories)

        unit_price = st.number_input(
            "Unit Price", min_value=0.0, value=100.0
        )

        quantity = st.number_input("Quantity", 1, 100, 2)

    return {
        "age": age,
        "cancellations_count": cancellations,
        "unit_price": unit_price,
        "quantity": quantity,
        "purchase_frequency": frequency,
        "account_age_days": account_age,
        "days_since_last_purchase": recency,
        "country": country,
        "gender": gender,
        "preferred_category": preferred,
        "category": category
    }


# ==========================================
# DISPLAY PREDICTION
# ==========================================

def display_prediction(
    sector, customer, models,
    preprocessors, explainers, feature_names
):

    input_df = pd.DataFrame([customer])

    processed = preprocessors[sector].transform(input_df)

    model = models[sector]

    prediction = int(model.predict(processed)[0])

    probabilities = model.predict_proba(processed)[0]

    classes = list(model.classes_)

    churn_index = classes.index(1)

    probability = float(
        probabilities[churn_index] * 100
    )

    st.divider()

    st.header("📊 Prediction Results")

    col1, col2, col3 = st.columns(3)

    status = (
        "Likely to Churn"
        if prediction == 1
        else "Likely to Stay"
    )

    with col1:
        st.metric("Prediction", status)

    with col2:
        st.metric(
            "Churn Probability",
            f"{probability:.2f}%"
        )

    with col3:
        st.metric(
            "Retention Probability",
            f"{100-probability:.2f}%"
        )

    if prediction == 1:

        st.error("⚠️ Customer is at risk of leaving.")

        st.info(
            "Recommendation: Contact the customer, "
            "understand their concerns, and consider "
            "personalized retention offers."
        )

    else:

        st.success("✅ Customer is likely to stay.")

        st.info(
            "Recommendation: Maintain customer engagement "
            "and continue providing quality services."
        )

    # Probability visualization

    probability_df = pd.DataFrame({
        "Customer Status": ["Churn", "Stay"],
        "Probability": [
            probability,
            100 - probability
        ]
    })

    st.subheader("Customer Probability Analysis")

    fig = px.bar(
        probability_df,
        x="Customer Status",
        y="Probability",
        color="Customer Status",
        text_auto=".2f",
        title="Churn vs Retention Probability",
        range_y=[0, 100]
    )

    st.plotly_chart(fig, use_container_width=True)

    # SHAP explanation

    st.divider()

    st.header("🧠 SHAP Explainable AI")

    with st.spinner("Generating individual SHAP explanation..."):

        shap_df = explain_customer(
            sector,
            processed,
            explainers,
            feature_names
        )

    st.write(
        "The following features explain the model's "
        "prediction for this individual customer."
    )

    shap_chart = shap_df.sort_values(
        "SHAP Value",
        ascending=True
    )

    fig = px.bar(
        shap_chart,
        x="SHAP Value",
        y="Feature",
        orientation="h",
        color="SHAP Value",
        color_continuous_scale="RdYlGn_r",
        title="Individual Customer SHAP Contributions"
    )

    fig.add_vline(x=0, line_dash="dash")

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Top SHAP Factors")

    display_df = shap_df.copy()

    display_df["SHAP Value"] = display_df[
        "SHAP Value"
    ].round(5)

    display_df["Impact"] = display_df[
        "Impact"
    ].round(5)

    st.dataframe(
        display_df[
            ["Feature", "SHAP Value", "Effect"]
        ],
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Positive SHAP values increase the model's "
        "churn probability; negative values decrease it. "
        "This interpretation assumes class 1 is the churn class."
    )


# ==========================================
# MAIN DASHBOARD
# ==========================================

st.markdown(
    '<div class="main-title">📊 Multi-Sector Customer Churn Prediction</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Hybrid Ensemble Machine Learning | Explainable AI | Customer Retention</div>',
    unsafe_allow_html=True
)

st.divider()

# Load models

try:

    with st.spinner("Loading ML models and SHAP explainers..."):

        models, preprocessors, explainers, feature_names = load_models()

    st.success("ML models and SHAP explainers loaded successfully!")

except Exception as error:

    st.error(f"Model loading failed: {error}")

    st.stop()


# Select sector

sector_choice = st.selectbox(
    "Select Business Sector",
    ["Bank", "Telecom", "E-Commerce"]
)

sector = sector_choice.lower().replace("-", "")

if sector not in models:
    st.warning(
        "E-commerce model files are missing. Run train_ecommerce.py "
        "and commit the two files it creates in the models folder."
    )
    st.stop()

st.divider()

st.header(f"{sector_choice} Customer Churn Analysis")

with st.form("customer_form"):

    if sector == "bank":
        customer = bank_inputs()

    elif sector == "telecom":
        customer = telecom_inputs()

    else:
        customer = ecommerce_inputs()

    submitted = st.form_submit_button(
        "🚀 Predict Customer Churn",
        use_container_width=True
    )

if submitted:

    try:

        with st.spinner("Analyzing customer data..."):

            display_prediction(
                sector,
                customer,
                models,
                preprocessors,
                explainers,
                feature_names
            )

    except Exception as error:

        st.error(f"Prediction failed: {error}")

        st.exception(error)

else:

    st.info(
        "Enter customer details and click Predict Customer Churn "
        "to view the prediction and SHAP explanation."
    )

st.divider()

st.caption(
    "Multi-Sector Customer Churn Prediction | "
    "Hybrid Ensemble ML + SHAP Explainable AI"
)
