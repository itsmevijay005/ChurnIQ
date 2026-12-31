
import joblib
import shap
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path
from sklearn.model_selection import train_test_split

from src.preprocessing import load_dataset, clean_dataset


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "data" / "customer_churn.csv"
MODEL_PATH = BASE_DIR / "models" / "churn_model.pkl"

OUTPUT_DIR = BASE_DIR / "models" / "shap"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATA AND MODEL
# ==========================================

def load_data_and_model():

    print("\nLoading customer dataset...")

    df = load_dataset(str(DATASET_PATH))

    if df is None:
        raise FileNotFoundError("Dataset not found!")

    df = clean_dataset(df)

    X = df.drop(columns=["Churn"])
    y = df["Churn"].astype(int)

    print("Dataset loaded:", X.shape)

    print("\nLoading trained model...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained model not found!")

    model = joblib.load(MODEL_PATH)

    print("Model loaded successfully!")

    return X, y, model


# ==========================================
# 3. CLEAN FEATURE NAMES
# ==========================================

def make_readable_name(feature):

    name = str(feature)

    # Remove preprocessing prefixes
    if name.startswith("numerical__"):
        name = name.replace("numerical__", "", 1)

    elif name.startswith("categorical__"):
        name = name.replace("categorical__", "", 1)

    # Convert technical names into readable labels
    name = name.replace("_", " ")

    return name.strip().title()


# ==========================================
# 4. CREATE SHAP EXPLAINER
# ==========================================

def create_shap_explainer(model, X):

    print("\nPreparing SHAP explainer...")

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]

    X_transformed = preprocessor.transform(X)

    feature_names = preprocessor.get_feature_names_out()

    if hasattr(X_transformed, "toarray"):
        X_transformed = X_transformed.toarray()

    readable_names = [
        make_readable_name(name)
        for name in feature_names
    ]

    X_transformed = pd.DataFrame(
        X_transformed,
        columns=readable_names
    )

    background = X_transformed.sample(
        n=min(100, len(X_transformed)),
        random_state=42
    )

    explainer = shap.Explainer(
        classifier.predict_proba,
        background
    )

    print("SHAP explainer created!")

    return explainer, X_transformed


# ==========================================
# 5. CALCULATE SHAP VALUES
# ==========================================

def calculate_shap_values(explainer, X_transformed):

    print("\nCalculating SHAP values...")

    sample = X_transformed.sample(
        n=min(300, len(X_transformed)),
        random_state=42
    )

    shap_values = explainer(sample)

    # Select probability output for churn (class 1)
    churn_explanation = shap_values[:, :, 1]

    print("SHAP calculation completed!")

    return sample, churn_explanation


# ==========================================
# 6. GLOBAL FEATURE IMPORTANCE
# ==========================================

def create_global_importance(shap_values):

    print("\nCreating global feature importance...")

    mean_importance = abs(
        shap_values.values
    ).mean(axis=0)

    importance_df = pd.DataFrame({

        "Feature": shap_values.feature_names,

        "Mean Absolute SHAP": mean_importance

    })

    importance_df = importance_df.sort_values(
        by="Mean Absolute SHAP",
        ascending=False
    )

    importance_df.to_csv(
        OUTPUT_DIR / "shap_feature_importance.csv",
        index=False
    )

    # Static SHAP chart
    plt.figure(figsize=(11, 8))

    shap.plots.bar(
        shap_values,
        max_display=15,
        show=False
    )

    plt.title("ChurnIQ - Global Feature Importance")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "shap_global_importance.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Interactive Plotly chart
    top_features = importance_df.head(15).sort_values(
        by="Mean Absolute SHAP"
    )

    fig = px.bar(
        top_features,
        x="Mean Absolute SHAP",
        y="Feature",
        orientation="h",
        title="ChurnIQ - Interactive Global Feature Importance",
        labels={
            "Mean Absolute SHAP": "Mean Absolute SHAP Value",
            "Feature": "Customer Features"
        },
        color="Mean Absolute SHAP",
        color_continuous_scale="Plasma"
    )

    fig.update_layout(
        template="plotly_white",
        height=650,
        yaxis_title="",
        coloraxis_showscale=False
    )

    fig.write_html(
        str(OUTPUT_DIR / "shap_global_importance.html")
    )

    print("\nTop 15 SHAP features:")

    print(
        importance_df.head(15).to_string(index=False)
    )

    return importance_df


# ==========================================
# 7. SHAP SUMMARY PLOT
# ==========================================

def create_summary_plot(shap_values):

    print("\nCreating SHAP summary plot...")

    shap.plots.beeswarm(
        shap_values,
        max_display=15,
        show=False
    )

    plt.title("ChurnIQ - SHAP Summary Analysis")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "shap_summary.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Summary plot saved!")


# ==========================================
# 8. INTERACTIVE SHAP IMPACT CHART
# ==========================================

def create_interactive_impact_chart(
    sample,
    shap_values
):

    print("\nCreating interactive SHAP impact chart...")

    shap_df = pd.DataFrame(
        shap_values.values,
        columns=shap_values.feature_names
    )

    impact_df = pd.DataFrame({

        "Feature": shap_values.feature_names,

        "Mean SHAP Impact": shap_values.values.mean(axis=0),

        "Mean Absolute Impact": abs(
            shap_values.values
        ).mean(axis=0)

    })

    impact_df = impact_df.sort_values(
        by="Mean Absolute Impact",
        ascending=False
    ).head(15)

    # Positive values increase predicted churn probability.
    # Negative values decrease predicted churn probability.
    impact_df["Impact Direction"] = impact_df[
        "Mean SHAP Impact"
    ].apply(
        lambda value: "Increases churn" if value > 0
        else "Decreases churn" if value < 0
        else "Neutral"
    )

    fig = px.bar(
        impact_df.sort_values("Mean SHAP Impact"),
        x="Mean SHAP Impact",
        y="Feature",
        orientation="h",
        color="Impact Direction",
        color_discrete_map={
            "Increases churn": "#e74c3c",
            "Decreases churn": "#2ecc71",
            "Neutral": "#95a5a6"
        },
        title="ChurnIQ - Features Increasing or Decreasing Churn"
    )

    fig.update_layout(
        template="plotly_white",
        height=650,
        xaxis_title="Average SHAP Value",
        yaxis_title=""
    )

    fig.write_html(
        str(OUTPUT_DIR / "shap_impact_analysis.html")
    )

    print("Interactive impact chart saved!")


# ==========================================
# 9. INDIVIDUAL CUSTOMER EXPLANATION
# ==========================================

def create_customer_explanation(
    sample,
    shap_values,
    customer_index=0
):

    print("\nCreating individual customer explanation...")

    customer_explanation = shap_values[
        customer_index
    ]

    # Waterfall chart
    shap.plots.waterfall(
        customer_explanation,
        max_display=15,
        show=False
    )

    plt.title("ChurnIQ - Individual Customer Explanation")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "shap_customer_explanation.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Individual customer's SHAP contribution report
    customer_df = pd.DataFrame({

        "Feature": shap_values.feature_names,

        "Customer Value": sample.iloc[
            customer_index
        ].values,

        "SHAP Impact": customer_explanation.values

    })

    customer_df["Impact Direction"] = customer_df[
        "SHAP Impact"
    ].apply(
        lambda value: "Increases churn" if value > 0
        else "Decreases churn" if value < 0
        else "Neutral"
    )

    customer_df = customer_df.sort_values(
        by="SHAP Impact",
        key=abs,
        ascending=False
    )

    customer_df.to_csv(
        OUTPUT_DIR / "customer_shap_explanation.csv",
        index=False
    )

    print("\nIndividual customer explanation:")

    print(customer_df.head(10).to_string(index=False))

    print("Individual explanation saved!")


# ==========================================
# 10. MAIN EXECUTION
# ==========================================

def main():

    print("\n" + "=" * 55)

    print("       CHURNIQ ADVANCED SHAP ANALYSIS")

    print("=" * 55)

    try:

        X, y, model = load_data_and_model()

        explainer, X_transformed = create_shap_explainer(
            model,
            X
        )

        sample, shap_values = calculate_shap_values(
            explainer,
            X_transformed
        )

        importance_df = create_global_importance(
            shap_values
        )

        create_summary_plot(
            shap_values
        )

        create_interactive_impact_chart(
            sample,
            shap_values
        )

        create_customer_explanation(
            sample,
            shap_values
        )

        print("\n" + "=" * 55)

        print("CHURNIQ ADVANCED SHAP ANALYSIS COMPLETED!")

        print("=" * 55)

        print("\nGenerated files:")

        for file in sorted(OUTPUT_DIR.iterdir()):
            if file.is_file():
                print(file.name)

    except Exception as e:

        print("\nSHAP analysis failed!")

        print("Error:", str(e))

        raise


if __name__ == "__main__":

    main()
