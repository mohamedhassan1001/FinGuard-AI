
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Application configuration
st.set_page_config(
    page_title="FinGuard AI",
    page_icon="🛡️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent

# Load trained AI model
@st.cache_resource
def load_model():
    return joblib.load(
        BASE_DIR / "FinGuardAI_model.pkl"
    )

model = load_model()

# Display saved graphs
def show_graph(filename):
    path = BASE_DIR / filename

    if path.exists():
        st.image(str(path), use_container_width=True)
    else:
        st.warning(f"Graph not found: {filename}")

# Sidebar navigation
st.sidebar.title("🛡️ FinGuard AI")
st.sidebar.caption("Intelligent Financial Security")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Fraud Scanner",
        "Data Analytics",
        "Model Comparison",
        "Performance Analysis"
    ]
)

st.sidebar.divider()
st.sidebar.success("AI Model Loaded")
st.sidebar.caption("Version 1.0.0")
st.sidebar.caption("Artificial Intelligence Course Project")


# =====================================
# PAGE 1: DASHBOARD
# =====================================

if page == "Dashboard":

    st.title("🛡️ FinGuard AI")
    st.subheader("Credit Card Fraud Detection System")

    st.write(
        "An intelligent financial security prototype "
        "powered by supervised machine learning."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Transactions", "284,807")
    col2.metric("Model Accuracy", "99.93%")
    col3.metric("Fraud Recall", "81.63%")
    col4.metric("F1-Score", "79.21%")

    st.divider()

    st.subheader("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Legitimate", "284,315")
    col2.metric("Fraudulent", "492")
    col3.metric("Fraud Percentage", "0.173%")

    show_graph("transaction_distribution.png")

    st.divider()

    st.subheader("AI Model Information")

    st.write("Algorithm: Random Forest")
    st.write("Decision Trees: 50")
    st.write("Input Features: 30")
    st.write("Learning Type: Supervised Learning")
    st.write("Classification: Binary Classification")

    st.success("FinGuard AI is ready for analysis")


# =====================================
# PAGE 2: FRAUD SCANNER
# =====================================

elif page == "Fraud Scanner":

    st.title("🔍 Transaction Scanner")

    st.write(
        "Select a transaction and let FinGuard AI "
        "analyze its financial features."
    )

    samples = {
        "Transaction A": ("legitimate_sample.csv", 0),
        "Transaction B": ("fraud_sample.csv", 1)
    }

    selected = st.selectbox(
        "Select a transaction",
        list(samples.keys())
    )

    filename, actual_class = samples[selected]

    path = BASE_DIR / "data" / filename

    if not path.exists():
        st.error(f"Missing demonstration file: {filename}")
        st.stop()

    sample = pd.read_csv(path)

    col1, col2 = st.columns(2)

    col1.metric(
        "Transaction Amount",
        f"{sample['Amount'].iloc[0]:.2f}"
    )

    col2.metric("Input Features", sample.shape[1])

    with st.expander("View Transaction Features"):
        st.dataframe(sample)

    if st.button("Analyze Transaction", type="primary"):

        with st.spinner("Analyzing transaction..."):

            prediction = model.predict(sample)[0]

            fraud_score = model.predict_proba(
                sample
            )[0][1]

        st.divider()
        st.subheader("AI Analysis Results")

        if prediction == 1:
            st.error("SUSPICIOUS TRANSACTION")
        else:
            st.success("LEGITIMATE TRANSACTION")

        col1, col2 = st.columns(2)

        col1.metric(
            "Fraud Score",
            f"{fraud_score * 100:.2f}%"
        )

        col2.metric(
            "Legitimate Score",
            f"{(1 - fraud_score) * 100:.2f}%"
        )

        st.progress(float(fraud_score))

        st.caption(
            "Model scores are not guaranteed "
            "real-world fraud probabilities."
        )

        with st.expander("Reveal Actual Classification"):

            if actual_class == 1:
                st.write("Actual Class: Fraudulent")
            else:
                st.write("Actual Class: Legitimate")

            if prediction == actual_class:
                st.success("Correct AI Prediction")
            else:
                st.warning("Incorrect AI Prediction")


# =====================================
# PAGE 3: DATA ANALYTICS
# =====================================

elif page == "Data Analytics":

    st.title("📊 Data Analytics")

    st.subheader("Transaction Distribution")

    show_graph("transaction_distribution.png")

    st.info(
        "Only 0.173% of transactions are fraudulent. "
        "This creates a class imbalance problem."
    )

    st.divider()

    st.subheader("Transaction Amount Distribution")

    show_graph("amount_distribution.png")

    st.divider()

    st.subheader("Dataset Features")

    st.write("Time: Seconds since the first transaction")
    st.write("V1–V28: Anonymized PCA features")
    st.write("Amount: Transaction amount")
    st.write("Class: Legitimate (0) or Fraudulent (1)")


# =====================================
# PAGE 4: MODEL COMPARISON
# =====================================

elif page == "Model Comparison":

    st.title("📈 Machine Learning Comparison")

    results = pd.DataFrame({
        "Model": [
            "Logistic Regression",
            "Random Forest"
        ],
        "Accuracy": [97.55, 99.93],
        "Precision": [6.10, 76.92],
        "Recall": [91.84, 81.63],
        "F1-Score": [11.44, 79.21]
    })

    st.dataframe(
        results,
        hide_index=True,
        use_container_width=True
    )

    show_graph("model_comparison.png")

    st.success("Selected Model: Random Forest")

    st.write(
        "Random Forest provides a better balance "
        "between precision and recall."
    )

    st.warning(
        "Logistic Regression detects more fraud, "
        "but generates substantially more false alarms."
    )


# =====================================
# PAGE 5: PERFORMANCE ANALYSIS
# =====================================

elif page == "Performance Analysis":

    st.title("📉 Model Performance Analysis")

    st.subheader("Confusion Matrices")

    col1, col2 = st.columns(2)

    with col1:
        st.write("Logistic Regression")
        show_graph("logistic_confusion_matrix.png")

    with col2:
        st.write("Random Forest")
        show_graph("random_forest_confusion_matrix.png")

    st.divider()

    st.subheader("ROC Curve")

    show_graph("roc_curve.png")

    st.divider()

    st.subheader("Precision-Recall Curve")

    show_graph("precision_recall_curve.png")

    st.divider()

    st.subheader("Feature Importance")

    show_graph("feature_importance.png")

    st.info(
        "Feature importance shows which features "
        "contributed most to the Random Forest model "
        "overall."
    )

# Footer
st.divider()
st.caption(
    "FinGuard AI | Machine Learning & Financial Security"
)
