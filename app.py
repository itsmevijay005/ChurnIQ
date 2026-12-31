
import streamlit as st
import pandas as pd
import plotly.express as px
import joblib

from pathlib import Path

from src.preprocessing import load_dataset, clean_dataset
from src.recommendations import generate_recommendations


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "churn_model.pkl"
DATASET_PATH = BASE_DIR / "data" / "customer_churn.csv"

THRESHOLD_PATH = BASE_DIR / "models" / "best_threshold.txt"

IMPORTANCE_PATH = BASE_DIR / "models" / "feature_importance.csv"

SHAP_DIR = BASE_DIR / "models" / "shap"


# SHAP OUTPUT FILES
SHAP_IMPORTANCE_PATH = SHAP_DIR / "shap_feature_importance.csv"
SHAP_GLOBAL_PATH = SHAP_DIR / "shap_global_importance.png"
SHAP_SUMMARY_PATH = SHAP_DIR / "shap_summary.png"
SHAP_CUSTOMER_PATH = SHAP_DIR / "shap_customer_explanation.png"

# Advanced SHAP output files
CUSTOMER_SHAP_CSV = SHAP_DIR / "customer_shap_explanation.csv"
SHAP_GLOBAL_HTML = SHAP_DIR / "shap_global_importance.html"
SHAP_IMPACT_HTML = SHAP_DIR / "shap_impact_analysis.html"


# ==================================================
# 2. LOAD PREDICTION THRESHOLD
# ==================================================

def load_threshold():

    if not THRESHOLD_PATH.exists():
        return 0.50

    try:
        threshold = float(
            THRESHOLD_PATH.read_text().strip()
        )

        if 0 < threshold < 1:
            return threshold

    except (ValueError, OSError):
        pass

    return 0.50


CHURN_THRESHOLD = load_threshold()


# ==================================================
# 3. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="ChurnIQ | Customer Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ==================================================
# 4. CUSTOM CSS
# ==================================================

st.markdown("""
<style>

.main {
    background-color: #0E1117;
}

[data-testid="stMetric"] {
    background-color: #1E293B;
    padding: 20px;
    border-radius: 12px;
    border: 1px solid #334155;
}

[data-testid="stMetricLabel"] {
    color: #CBD5E1;
}

[data-testid="stMetricValue"] {
    color: #FFFFFF;
}

h1, h2, h3 {
    color: #FFFFFF;
}

.stButton button {
    border-radius: 8px;
    font-weight: bold;
}

</style>
""", unsafe_allow_html=True)


# ==================================================
# 5. LOAD TRAINED MODEL
# ==================================================

@st.cache_resource
def load_trained_model():

    if not MODEL_PATH.exists():
        return None

    try:
        return joblib.load(MODEL_PATH)

    except Exception as e:
        st.error(f"Model loading error: {e}")
        return None


# ==================================================
# 6. LOAD CUSTOMER DATASET
# ==================================================

@st.cache_data
def load_customer_data():

    if not DATASET_PATH.exists():
        return None

    try:

        data = load_dataset(str(DATASET_PATH))

        if data is not None:
            data = clean_dataset(data)

        return data

    except Exception as e:
        st.error(f"Dataset loading error: {e}")
        return None


# ==================================================
# 7. LOAD FEATURE IMPORTANCE
# ==================================================

@st.cache_data
def load_feature_importance():

    if not IMPORTANCE_PATH.exists():
        return None

    try:

        importance_df = pd.read_csv(IMPORTANCE_PATH)

        required_columns = [
            "Feature",
            "Importance",
            "Standard Deviation"
        ]

        if not all(
            column in importance_df.columns
            for column in required_columns
        ):
            return None

        return importance_df.sort_values(
            by="Importance",
            ascending=False
        )

    except Exception:
        return None


# ==================================================
# 8. LOAD SHAP IMPORTANCE
# ==================================================

@st.cache_data
def load_shap_importance():

    if not SHAP_IMPORTANCE_PATH.exists():
        return None

    try:

        shap_df = pd.read_csv(SHAP_IMPORTANCE_PATH)

        required_columns = [
            "Feature",
            "Mean Absolute SHAP"
        ]

        if not all(
            column in shap_df.columns
            for column in required_columns
        ):
            return None

        return shap_df.sort_values(
            by="Mean Absolute SHAP",
            ascending=False
        )

    except Exception:
        return None


# ==================================================
# 9. LOAD CUSTOMER SHAP EXPLANATION
# ==================================================

@st.cache_data
def load_customer_shap():

    if not CUSTOMER_SHAP_CSV.exists():
        return None

    try:
        return pd.read_csv(CUSTOMER_SHAP_CSV)

    except Exception:
        return None


# ==================================================
# 10. LOAD APPLICATION DATA
# ==================================================

model = load_trained_model()

df = load_customer_data()

importance_df = load_feature_importance()

shap_importance_df = load_shap_importance()

customer_shap_df = load_customer_shap()


# ==================================================
# 11. SIDEBAR NAVIGATION
# ==================================================

st.sidebar.title("📊 ChurnIQ")

st.sidebar.write(
    "Customer Intelligence Platform"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Churn Analysis",
        "Customer Prediction",
        "Feature Importance",
        "Model Explainability"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "ChurnIQ | Customer Intelligence Platform"
)

st.sidebar.caption(
    "Built with Python, Scikit-learn, SHAP & Streamlit"
)


# ==================================================
# 12. VALIDATE MODEL AND DATA
# ==================================================

if model is None:

    st.error(
        "Trained model not found. "
        "Run python -m src.train_model first."
    )

    st.stop()


if df is None:

    st.error("Customer dataset could not be loaded.")

    st.stop()


if "Churn" not in df.columns:

    st.error("Churn target column is missing.")

    st.stop()


if df.empty:

    st.error("Customer dataset is empty.")

    st.stop()


# ==================================================
# 13. DASHBOARD PAGE
# ==================================================

if page == "Dashboard":

    st.title("📊 ChurnIQ Dashboard")

    st.write(
        "Customer Churn Intelligence and Retention Analytics"
    )

    st.caption(
        "Monitor customer retention and understand churn patterns."
    )

    total_customers = len(df)

    churned_customers = int(
        (df["Churn"] == 1).sum()
    )

    retained_customers = (
        total_customers - churned_customers
    )

    churn_rate = (
        churned_customers / total_customers
    ) * 100

    retention_rate = 100 - churn_rate

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Customers",
        f"{total_customers:,}"
    )

    col2.metric(
        "Churned Customers",
        f"{churned_customers:,}"
    )

    col3.metric(
        "Retained Customers",
        f"{retained_customers:,}"
    )

    col4.metric(
        "Churn Rate",
        f"{churn_rate:.2f}%"
    )

    st.divider()

    st.subheader("Customer Churn Distribution")

    churn_counts = (
        df["Churn"]
        .value_counts()
        .reindex([0, 1], fill_value=0)
        .reset_index()
    )

    churn_counts.columns = [
        "Churn",
        "Customers"
    ]

    churn_counts["Status"] = churn_counts["Churn"].map({
        0: "Retained",
        1: "Churned"
    })

    fig = px.pie(
        churn_counts,
        names="Status",
        values="Customers",
        hole=0.5,
        title="Retained vs Churned Customers",
        color="Status",
        color_discrete_map={
            "Retained": "#22C55E",
            "Churned": "#EF4444"
        }
    )

    st.plotly_chart(fig, width="stretch")

    st.subheader("Churn by Contract Type")

    contract_data = (
        df.groupby("Contract")["Churn"]
        .mean()
        .reset_index()
    )

    contract_data["Churn"] *= 100

    contract_data.columns = [
        "Contract",
        "Churn Rate"
    ]

    fig2 = px.bar(
        contract_data,
        x="Contract",
        y="Churn Rate",
        text_auto=".2f",
        title="Churn Rate by Contract Type",
        color="Churn Rate",
        color_continuous_scale="Reds"
    )

    st.plotly_chart(fig2, width="stretch")

    st.subheader("Customer Retention Overview")

    col1, col2 = st.columns(2)

    col1.metric(
        "Retention Rate",
        f"{retention_rate:.2f}%"
    )

    col2.metric(
        "Churned Customers",
        f"{churned_customers:,}"
    )


# ==================================================
# 14. CUSTOMER CHURN ANALYSIS PAGE
# ==================================================

elif page == "Churn Analysis":

    st.title("📈 Customer Churn Analysis")

    st.write(
        "Explore customer behaviour and identify factors "
        "that contribute to customer churn."
    )

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Churn by Customer Tenure")

        tenure_data = (
            df.groupby("tenure")["Churn"]
            .mean()
            .reset_index()
        )

        tenure_data["Churn"] *= 100

        fig = px.line(
            tenure_data,
            x="tenure",
            y="Churn",
            markers=True,
            title="Tenure vs Churn Rate",
            labels={
                "tenure": "Tenure (Months)",
                "Churn": "Churn Rate (%)"
            }
        )

        st.plotly_chart(fig, width="stretch")

    with col2:

        st.subheader("Monthly Charges Analysis")

        fig2 = px.histogram(
            df,
            x="MonthlyCharges",
            color="Churn",
            nbins=30,
            title="Monthly Charges Distribution"
        )

        st.plotly_chart(fig2, width="stretch")

    st.divider()

    st.subheader("Churn by Payment Method")

    payment_data = (
        df.groupby("PaymentMethod")["Churn"]
        .mean()
        .reset_index()
    )

    payment_data["Churn"] *= 100

    fig3 = px.bar(
        payment_data,
        x="PaymentMethod",
        y="Churn",
        text_auto=".2f",
        title="Payment Method vs Churn Rate",
        labels={
            "PaymentMethod": "Payment Method",
            "Churn": "Churn Rate (%)"
        },
        color="Churn",
        color_continuous_scale="Reds"
    )

    st.plotly_chart(fig3, width="stretch")

    st.subheader("Churn by Internet Service")

    internet_data = (
        df.groupby("InternetService")["Churn"]
        .mean()
        .reset_index()
    )

    internet_data["Churn"] *= 100

    fig4 = px.bar(
        internet_data,
        x="InternetService",
        y="Churn",
        text_auto=".2f",
        title="Internet Service vs Churn Rate",
        color="Churn",
        color_continuous_scale="Oranges"
    )

    st.plotly_chart(fig4, width="stretch")


# ==================================================
# 15. CUSTOMER PREDICTION PAGE
# ==================================================

elif page == "Customer Prediction":

    st.title("🔍 Customer Churn Prediction")

    st.write(
        "Enter customer information to predict "
        "the likelihood of customer churn."
    )

    st.info(
        f"Prediction threshold: {CHURN_THRESHOLD:.2f}"
    )

    with st.form("customer_form"):

        col1, col2, col3 = st.columns(3)

        with col1:

            gender = st.selectbox(
                "Gender",
                ["Male", "Female"]
            )

            senior = st.selectbox(
                "Senior Citizen",
                [0, 1]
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
                min_value=0,
                max_value=72,
                value=12
            )

            phone = st.selectbox(
                "Phone Service",
                ["Yes", "No"]
            )

        with col2:

            multiple = st.selectbox(
                "Multiple Lines",
                [
                    "Yes",
                    "No",
                    "No phone service"
                ]
            )

            internet = st.selectbox(
                "Internet Service",
                [
                    "DSL",
                    "Fiber optic",
                    "No"
                ]
            )

            security = st.selectbox(
                "Online Security",
                [
                    "Yes",
                    "No",
                    "No internet service"
                ]
            )

            backup = st.selectbox(
                "Online Backup",
                [
                    "Yes",
                    "No",
                    "No internet service"
                ]
            )

            protection = st.selectbox(
                "Device Protection",
                [
                    "Yes",
                    "No",
                    "No internet service"
                ]
            )

            support = st.selectbox(
                "Tech Support",
                [
                    "Yes",
                    "No",
                    "No internet service"
                ]
            )

        with col3:

            tv = st.selectbox(
                "Streaming TV",
                [
                    "Yes",
                    "No",
                    "No internet service"
                ]
            )

            movies = st.selectbox(
                "Streaming Movies",
                [
                    "Yes",
                    "No",
                    "No internet service"
                ]
            )

            contract = st.selectbox(
                "Contract",
                [
                    "Month-to-month",
                    "One year",
                    "Two year"
                ]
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

        submitted = st.form_submit_button(
            "Predict Customer Churn",
            width="stretch"
        )

    if submitted:

        customer_data = {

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
            "DeviceProtection": protection,
            "TechSupport": support,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total

        }

        try:

            customer_df = pd.DataFrame(
                [customer_data]
            )

            probability = float(
                model.predict_proba(customer_df)[0][1]
            )

            prediction = int(
                probability >= CHURN_THRESHOLD
            )

            probability_percentage = probability * 100

            prediction_result = {
                "prediction": prediction,
                "churn_probability": round(
                    probability_percentage, 2
                )
            }

            st.session_state["last_customer_data"] = customer_data
            st.session_state["last_churn_probability"] = probability
            st.session_state["last_prediction"] = prediction

            st.divider()

            st.subheader("Prediction Results")

            col1, col2 = st.columns(2)

            col1.metric(
                "Churn Probability",
                f"{probability_percentage:.2f}%"
            )

            if prediction == 1:
                col2.error("Customer Likely to Churn")
            else:
                col2.success("Customer Likely to Stay")

            st.progress(probability)

            if probability >= 0.70:
                risk = "High Risk"
            elif probability >= CHURN_THRESHOLD:
                risk = "Medium Risk"
            else:
                risk = "Low Risk"

            st.subheader("Customer Risk Level")

            if risk == "High Risk":
                st.error(risk)
            elif risk == "Medium Risk":
                st.warning(risk)
            else:
                st.success(risk)

            st.divider()

            st.subheader("💡 Retention Recommendations")

            result = generate_recommendations(
                customer_data,
                prediction_result
            )

            recommendations = result.get(
                "recommendations", []
            )

            if recommendations:
                for item in recommendations:
                    st.info(item)
            else:
                st.write(
                    "No specific recommendations available."
                )

            st.divider()

            st.subheader("📥 Download Prediction Report")

            report_data = customer_data.copy()

            report_data.update({

                "Churn Probability (%)":
                    round(probability_percentage, 2),

                "Prediction":
                    "Likely to Churn" if prediction == 1
                    else "Likely to Stay",

                "Risk Level": risk,

                "Threshold": CHURN_THRESHOLD

            })

            report_df = pd.DataFrame([report_data])

            st.download_button(
                label="Download Customer Report",
                data=report_df.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="churn_prediction_report.csv",
                mime="text/csv",
                width="stretch"
            )

        except Exception as e:

            st.error(
                f"Prediction failed: {str(e)}"
            )


# ==================================================
# 16. ADVANCED FEATURE IMPORTANCE PAGE
# ==================================================

elif page == "Feature Importance":

    st.title("🎯 Advanced Feature Importance")

    st.write(
        "Understand which customer attributes have the "
        "strongest influence on ChurnIQ model predictions."
    )

    st.caption(
        "Analysis technique: Permutation Importance | "
        "Evaluation metric: F1 Score"
    )

    if importance_df is None:

        st.warning(
            "Feature importance results are not available."
        )

        st.code(
            "python -m src.feature_importance",
            language="bash"
        )

    else:

        positive_features = importance_df[
            importance_df["Importance"] > 0
        ]

        top_feature = importance_df.iloc[0]

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Features",
            len(importance_df)
        )

        col2.metric(
            "Top Feature",
            top_feature["Feature"]
        )

        col3.metric(
            "Top Importance Score",
            f"{top_feature['Importance']:.5f}"
        )

        st.divider()

        st.subheader(
            "📊 Top Important Customer Features"
        )

        top_n = st.slider(
            "Select number of features",
            min_value=5,
            max_value=min(15, len(importance_df)),
            value=min(10, len(importance_df))
        )

        chart_data = importance_df.head(top_n).copy()

        chart_data = chart_data.sort_values(
            by="Importance",
            ascending=True
        )

        fig = px.bar(
            chart_data,
            x="Importance",
            y="Feature",
            orientation="h",
            error_x="Standard Deviation",
            title="Customer Churn Feature Importance",
            labels={
                "Importance": "F1 Score Decrease",
                "Feature": "Customer Feature"
            },
            color="Importance",
            color_continuous_scale="Blues",
            hover_data={
                "Standard Deviation": ":.5f"
            }
        )

        fig.update_layout(
            template="plotly_dark",
            height=600
        )

        st.plotly_chart(fig, width="stretch")

        st.divider()

        st.subheader("🔍 Feature Importance Insights")

        st.write(
            f"The most influential feature is "
            f"**{top_feature['Feature']}**, with an importance "
            f"score of {top_feature['Importance']:.5f}."
        )

        st.write(
            "Positive importance means shuffling that feature "
            "reduced the model's F1 score. Negative importance "
            "means shuffling it did not reduce the score "
            "in this evaluation."
        )

        st.divider()

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Positive Importance")

            st.metric(
                "Features",
                len(positive_features)
            )

        with col2:

            negative_features = importance_df[
                importance_df["Importance"] <= 0
            ]

            st.subheader("Zero or Negative Importance")

            st.metric(
                "Features",
                len(negative_features)
            )

        st.divider()

        st.subheader(
            "📋 Complete Feature Importance Ranking"
        )

        st.dataframe(
            importance_df,
            width="stretch",
            hide_index=True
        )

        st.download_button(
            label="Download Feature Importance Report",
            data=importance_df.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="churniq_feature_importance.csv",
            mime="text/csv",
            width="stretch"
        )

        with st.expander(
            "What is Permutation Importance?"
        ):

            st.write(
                """
                Permutation Importance measures how much a
                machine-learning model's performance decreases
                when the values of one feature are randomly
                shuffled.

                A larger positive score means the model relies
                more heavily on that feature for its predictions.

                These scores represent model dependence, not
                proof that a feature causes customer churn.
                """
            )


# ==================================================
# 17. ADVANCED SHAP MODEL EXPLAINABILITY PAGE
# ==================================================

elif page == "Model Explainability":

    st.title("🧠 ChurnIQ - Advanced Model Explainability")

    st.write(
        "Understand how customer features influence "
        "ChurnIQ's machine-learning predictions using SHAP."
    )

    st.info(
        "SHAP explains how individual features contribute "
        "to model predictions. It explains model behaviour, "
        "not cause and effect."
    )

    if not SHAP_DIR.exists():

        st.warning(
            "SHAP analysis results are not available."
        )

        st.code(
            "python -m src.shap_analysis",
            language="bash"
        )

    else:

        # ------------------------------------------
        # SHAP SUMMARY METRICS
        # ------------------------------------------

        st.subheader("📊 SHAP Analysis Overview")

        if (
            shap_importance_df is not None
            and not shap_importance_df.empty
        ):

            top_shap_feature = shap_importance_df.iloc[0]

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Total Features",
                len(shap_importance_df)
            )

            col2.metric(
                "Top SHAP Feature",
                str(top_shap_feature["Feature"])
            )

            col3.metric(
                "Mean Absolute SHAP",
                f"{top_shap_feature['Mean Absolute SHAP']:.5f}"
            )

            st.divider()

            st.subheader("SHAP Feature Importance Ranking")

            st.dataframe(
                shap_importance_df,
                width="stretch",
                hide_index=True
            )

            st.download_button(
                label="Download SHAP Importance CSV",
                data=shap_importance_df.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="churniq_shap_importance.csv",
                mime="text/csv",
                width="stretch"
            )

        else:

            st.warning(
                "SHAP feature importance CSV was not found. "
                "Run the SHAP analysis script."
            )

        st.divider()

        # ------------------------------------------
        # GLOBAL SHAP IMPORTANCE
        # ------------------------------------------

        st.subheader("🌍 Global SHAP Feature Importance")

        if SHAP_GLOBAL_PATH.exists():

            st.image(
                str(SHAP_GLOBAL_PATH),
                caption="Global SHAP Feature Importance",
                width="stretch"
            )

        else:

            st.warning(
                "Global SHAP importance image not found."
            )

        # Interactive HTML report
        if SHAP_GLOBAL_HTML.exists():

            with st.expander(
                "Open Interactive Global SHAP Report"
            ):

                st.components.v1.html(
                    SHAP_GLOBAL_HTML.read_text(
                        encoding="utf-8"
                    ),
                    height=650,
                    scrolling=True
                )

                st.download_button(
                    "Download Global SHAP HTML",
                    data=SHAP_GLOBAL_HTML.read_bytes(),
                    file_name="shap_global_importance.html",
                    mime="text/html"
                )

        st.divider()

        # ------------------------------------------
        # SHAP SUMMARY PLOT
        # ------------------------------------------

        st.subheader("📈 SHAP Summary Plot")

        if SHAP_SUMMARY_PATH.exists():

            st.image(
                str(SHAP_SUMMARY_PATH),
                caption="SHAP Summary Beeswarm Plot",
                width="stretch"
            )

            st.caption(
                "The summary plot shows how feature values "
                "influence predictions across the customer sample."
            )

        else:

            st.warning(
                "SHAP summary plot not found."
            )

        st.divider()

        # ------------------------------------------
        # INDIVIDUAL CUSTOMER EXPLANATION
        # ------------------------------------------

        st.subheader("👤 Individual Customer Explanation")

        if SHAP_CUSTOMER_PATH.exists():

            st.image(
                str(SHAP_CUSTOMER_PATH),
                caption="SHAP Waterfall Explanation",
                width="stretch"
            )

            st.caption(
                "This is the individual customer explanation "
                "saved by the SHAP analysis script. It represents "
                "the customer selected by that script, not "
                "automatically the latest prediction form input."
            )

        else:

            st.warning(
                "Individual customer SHAP image not found."
            )

        # Customer explanation CSV
        if customer_shap_df is not None:

            st.subheader(
                "📋 Individual Customer SHAP Contributions"
            )

            st.dataframe(
                customer_shap_df,
                width="stretch",
                hide_index=True
            )

            st.download_button(
                label="Download Customer SHAP Explanation",
                data=customer_shap_df.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="customer_shap_explanation.csv",
                mime="text/csv"
            )

        else:

            st.info(
                "Customer SHAP explanation CSV is not available."
            )

        st.divider()

        # ------------------------------------------
        # SHAP IMPACT ANALYSIS
        # ------------------------------------------

        st.subheader("📉 SHAP Impact Analysis")

        if SHAP_IMPACT_HTML.exists():

            st.components.v1.html(
                SHAP_IMPACT_HTML.read_text(
                    encoding="utf-8"
                ),
                height=700,
                scrolling=True
            )

            st.download_button(
                label="Download SHAP Impact Analysis",
                data=SHAP_IMPACT_HTML.read_bytes(),
                file_name="shap_impact_analysis.html",
                mime="text/html"
            )

        else:

            st.warning(
                "SHAP impact analysis HTML file not found."
            )

        st.divider()

        # ------------------------------------------
        # INTERPRETATION
        # ------------------------------------------

        st.subheader("🔍 How to Interpret SHAP Values")

        st.markdown(
            """
            - **Positive SHAP value:** Pushes the prediction
              towards customer churn.

            - **Negative SHAP value:** Pushes the prediction
              towards customer retention.

            - **Larger absolute value:** Indicates a stronger
              contribution to the model prediction.

            - **SHAP value near zero:** Indicates a smaller
              contribution.
            """
        )

        with st.expander("What is SHAP?"):

            st.write(
                """
                SHAP stands for SHapley Additive exPlanations.

                It uses a game-theory-based approach to explain
                how individual input features contribute to a
                machine-learning prediction.

                ChurnIQ uses SHAP to understand both global
                feature importance and individual predictions.

                SHAP explains model behaviour. It does not prove
                that a particular feature causes customer churn.
                """
            )


# ==================================================
# 18. APPLICATION FOOTER
# ==================================================

st.divider()

st.caption(
    "© ChurnIQ | Customer Intelligence Platform"
)

st.caption(
    "Developed using Python, Pandas, Scikit-learn, "
    "Plotly, SHAP and Streamlit."
)
