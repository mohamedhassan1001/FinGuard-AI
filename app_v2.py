import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from datetime import datetime

# =====================================
# APPLICATION CONFIGURATION
# =====================================

st.set_page_config(
    page_title="FinGuard AI V2",
    page_icon="🛡️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

# =====================================
# LOAD AI MODEL
# =====================================

@st.cache_resource
def load_model():
    return joblib.load(
        BASE_DIR / "FinGuardAI_Final_model.pkl"
    )

bundle = load_model()

model = bundle["model"]
threshold = bundle["threshold"]
features = bundle["features"]
categories = bundle["categories"]

# =====================================
# LOAD ANALYTICS DATA
# =====================================

@st.cache_data
def load_data():
    return pd.read_csv(
        BASE_DIR / "data" / "fraudTrain.csv",
        usecols=[
            "amt",
            "category",
            "gender",
            "job",
            "is_fraud"
        ]
    )

# =====================================
# DISPLAY GRAPHS
# =====================================

def show_graph(filename):
    path = BASE_DIR / filename

    if path.exists():
        st.image(str(path), use_container_width=True)
    else:
        st.warning(f"Missing graph: {filename}")

# =====================================
# SIDEBAR
# =====================================

st.sidebar.title("🛡️ FinGuard AI")
st.sidebar.caption("Intelligent Financial Security")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Fraud Scanner",
        "Data Analytics",
        "Model Comparison",
        "Performance Analysis",
        "Responsible AI"
    ]
)

st.sidebar.divider()
st.sidebar.success("AI Model Online")
st.sidebar.write("Version: 2.0")
st.sidebar.write(f"Threshold: {threshold:.2f}")
st.sidebar.caption("FinGuard AI ")

# =====================================
# DASHBOARD
# =====================================

if page == "Dashboard":

    st.title("🛡️ FinGuard AI")
    st.subheader("Credit Card Fraud Detection System")

    st.write(
        "An educational financial security system "
        "powered by machine learning."
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Transactions", "1,852,394")
    c2.metric("Accuracy", "99.79%")
    c3.metric("Precision", "78.13%")
    c4.metric("F1-Score", "70.73%")

    st.divider()

    st.subheader("Dataset Overview")

    c1, c2, c3 = st.columns(3)

    c1.metric("Training Samples", "1,296,675")
    c2.metric("Testing Samples", "555,719")
    c3.metric("Fraudulent Transactions", "9,651")

    st.subheader("Model Performance")

    performance = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score"
        ],
        "Percentage": [
            99.79,
            78.13,
            64.62,
            70.73
        ]
    })

    st.bar_chart(
        performance.set_index("Metric")
    )

    st.subheader("Model Information")

    st.write("Algorithm: Random Forest")
    st.write("Decision Trees: 50")
    st.write("Prediction Features: 7")
    st.write("Classification: Binary")
    st.write(f"Decision Threshold: {threshold:.2f}")

# =====================================
# FRAUD SCANNER
# =====================================

elif page == "Fraud Scanner":

    st.title("🔍 AI Transaction Scanner")

    st.info(
        "Enter hypothetical transaction information "
        "to generate an AI prediction."
    )

    with st.form("transaction_form"):

        st.subheader("Transaction Information")

        c1, c2 = st.columns(2)

        with c1:

            amount = st.number_input(
                "Transaction Amount ($)",
                min_value=0.01,
                value=100.0,
                step=10.0
            )

            category = st.selectbox(
                "Merchant Category",
                categories
            )

            transaction_date = st.date_input(
                "Transaction Date"
            )

        with c2:

            transaction_time = st.time_input(
                "Transaction Time"
            )

            city_pop = st.number_input(
                "Customer City Population",
                min_value=1,
                value=100000,
                step=1000
            )

            distance = st.number_input(
                "Customer-to-Merchant Distance (km)",
                min_value=0.0,
                value=50.0,
                step=1.0
            )

        submitted = st.form_submit_button(
            "Analyze Transaction",
            type="primary",
            use_container_width=True
        )

    if submitted:

        timestamp = datetime.combine(
            transaction_date,
            transaction_time
        )

        transaction = pd.DataFrame([{
            "amt": amount,
            "category": category,
            "hour": timestamp.hour,
            "day_of_week": timestamp.weekday(),
            "month": timestamp.month,
            "city_pop": city_pop,
            "distance_km": distance
        }])

        transaction = transaction[features]

        with st.spinner("Analyzing transaction..."):

            fraud_score = float(
                model.predict_proba(transaction)[0][1]
            )

            prediction = int(
                fraud_score >= threshold
            )

        st.divider()
        st.subheader("AI Analysis Results")

        if prediction == 1:

            st.error("⚠️ SUSPICIOUS TRANSACTION")

            st.write(
                "The model flagged this transaction "
                "for further review."
            )

        else:

            st.success("✓ NOT FLAGGED")

            st.write(
                "The transaction score is below "
                "the classification threshold."
            )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Fraud Model Score",
            f"{fraud_score * 100:.2f}%"
        )

        c2.metric(
            "Decision Threshold",
            f"{threshold * 100:.0f}%"
        )

        c3.metric(
            "Predicted Class",
            prediction
        )

        st.progress(fraud_score)

        with st.expander("View AI Input Features"):
            st.dataframe(
                transaction,
                hide_index=True
            )

        st.caption(
            "Model scores are not calibrated "
            "real-world fraud probabilities. "
            "A prediction does not establish actual fraud."
        )

# =====================================
# DATA ANALYTICS
# =====================================

elif page == "Data Analytics":

    st.title("📊 Data Analytics")

    df = load_data()

    st.subheader("Training Dataset Distribution")

    distribution = df["is_fraud"].value_counts()

    distribution = distribution.rename(
        index={
            0: "Legitimate",
            1: "Fraudulent"
        }
    )

    st.bar_chart(distribution)

    st.subheader("Merchant Category Distribution")

    st.bar_chart(
        df["category"].value_counts()
    )

    st.divider()

    st.subheader("Customer Demographic Analysis")

    st.info(
        "Gender and occupation are used for "
        "academic dataset analysis only, "
        "not individual fraud predictions."
    )

    c1, c2 = st.columns(2)

    with c1:

        st.write("Gender Distribution")

        st.bar_chart(
            df["gender"].value_counts()
        )

    with c2:

        st.write("Top 10 Occupations")

        st.bar_chart(
            df["job"].value_counts().head(10)
        )

    st.subheader("Transaction Amount Statistics")

    st.dataframe(
        df.groupby("is_fraud")["amt"].describe()
    )

# =====================================
# MODEL COMPARISON
# =====================================

elif page == "Model Comparison":

    st.title("📈 Model Comparison")

    comparison = pd.DataFrame({
        "Metric": [
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score"
        ],
        "Original V2": [
            98.11,
            14.43,
            79.16,
            24.41
        ],
        "Optimized V2": [
            99.79,
            78.13,
            64.62,
            70.73
        ]
    })

    st.dataframe(
        comparison,
        hide_index=True
    )

    st.bar_chart(
        comparison.set_index("Metric")
    )

    st.success(
        "Optimization significantly improved "
        "precision and F1-score."
    )

    st.warning(
        "The optimized model has lower recall "
        "and misses some fraudulent transactions."
    )

# =====================================
# PERFORMANCE ANALYSIS
# =====================================

elif page == "Performance Analysis":

    st.title("📉 Performance Analysis")

    st.subheader("Final Confusion Matrix")

    show_graph("final_confusion_matrix.png")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("True Negative", "553,186")
    c2.metric("False Positive", "388")
    c3.metric("False Negative", "759")
    c4.metric("True Positive", "1,386")

    st.divider()

    st.subheader("Threshold Optimization")

    show_graph("threshold_optimization.png")

    st.write(
        "The threshold was selected using "
        "validation F1-score."
    )

# =====================================
# RESPONSIBLE AI
# =====================================

elif page == "Responsible AI":

    st.title("🛡️ Responsible AI")

    st.subheader("Privacy")

    st.write(
        "The final prediction model does not "
        "require customer names, credit card numbers "
        "or street addresses."
    )

    st.subheader("Fairness")

    st.write(
        "Gender, occupation and age were excluded "
        "from the final prediction model."
    )

    st.write(
        "Removing these features does not guarantee "
        "fairness. Further evaluation is required."
    )

    st.subheader("Model Limitations")

    st.write(
        "- Trained on simulated financial data.\n"
        "- Some fraudulent transactions are missed.\n"
        "- Legitimate transactions may be flagged.\n"
        "- Model scores are not calibrated probabilities.\n"
        "- Not validated for real banking operations."
    )

    st.warning(
        "This application is an academic prototype, "
        "not a production banking system."
    )

# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "FinGuard AI V2 | Artificial Intelligence "
    "| Machine Learning | Financial Security"
)
