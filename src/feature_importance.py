
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import plotly.express as px

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance

from src.preprocessing import load_dataset, clean_dataset


# ------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "data" / "customer_churn.csv"
MODEL_PATH = BASE_DIR / "models" / "churn_model.pkl"

OUTPUT_CSV = BASE_DIR / "models" / "feature_importance.csv"
OUTPUT_PNG = BASE_DIR / "models" / "feature_importance.png"
OUTPUT_HTML = BASE_DIR / "models" / "feature_importance.html"


# ------------------------------------------
# 2. FEATURE IMPORTANCE ANALYSIS
# ------------------------------------------

def feature_importance():

    print("\n" + "=" * 55)
    print("       CHURNIQ FEATURE IMPORTANCE ANALYSIS")
    print("=" * 55)

    # Load dataset
    print("\nLoading customer dataset...")

    df = load_dataset(str(DATASET_PATH))

    if df is None:
        print("Dataset not found!")
        return

    df = clean_dataset(df)

    print("Dataset loaded successfully!")
    print("Dataset shape:", df.shape)

    # Separate features and target
    X = df.drop(columns=["Churn"])
    y = df["Churn"].astype(int)

    # IMPORTANT:
    # This split must match the untouched test split
    # used when training your saved model.
    #
    # This example assumes a 70/15/15 split:
    # 70% training, 15% validation, 15% final test.

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.15,
        random_state=42,
        stratify=y
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.1764705882,
        random_state=42,
        stratify=y_train_val
    )

    print("\nTraining data:", X_train.shape)
    print("Validation data:", X_val.shape)
    print("Test data:", X_test.shape)

    # Load trained model
    print("\nLoading trained model...")

    if not MODEL_PATH.exists():
        print("Trained model not found!")
        return

    model = joblib.load(MODEL_PATH)

    print("Model loaded successfully!")

    # Calculate permutation importance
    print("\nCalculating permutation importance...")

    results = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=20,
        random_state=42,
        scoring="f1",
        n_jobs=-1
    )

    # Create importance dataframe
    importance_df = pd.DataFrame({

        "Feature": X.columns,

        "Importance": results.importances_mean,

        "Standard Deviation": results.importances_std

    })

    # Sort by importance
    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    ).reset_index(drop=True)

    importance_df["Rank"] = (
        importance_df.index + 1
    )

    importance_df = importance_df[
        [
            "Rank",
            "Feature",
            "Importance",
            "Standard Deviation"
        ]
    ]

    # Save CSV
    importance_df.to_csv(
        OUTPUT_CSV,
        index=False
    )

    # Display top 15 features
    print("\n" + "=" * 55)
    print("       TOP 15 IMPORTANT CUSTOMER FEATURES")
    print("=" * 55)

    print(
        importance_df.head(15).round(5).to_string(index=False)
    )

    # --------------------------------------
    # 3. CREATE MATPLOTLIB VISUALIZATION
    # --------------------------------------

    top_features = importance_df.head(15).sort_values(
        by="Importance",
        ascending=True
    )

    plt.figure(figsize=(11, 8))

    plt.barh(
        top_features["Feature"],
        top_features["Importance"],
        xerr=top_features["Standard Deviation"],
        capsize=3
    )

    plt.title(
        "ChurnIQ - Top 15 Customer Churn Features",
        fontsize=15,
        fontweight="bold"
    )

    plt.xlabel(
        "Permutation Importance (F1 Score Decrease)"
    )

    plt.ylabel("Customer Features")

    plt.grid(
        axis="x",
        linestyle="--",
        alpha=0.4
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT_PNG,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # --------------------------------------
    # 4. CREATE INTERACTIVE PLOTLY CHART
    # --------------------------------------

    plot_data = importance_df.head(15).sort_values(
        by="Importance",
        ascending=True
    )

    fig = px.bar(
        plot_data,
        x="Importance",
        y="Feature",
        orientation="h",
        error_x="Standard Deviation",
        title="ChurnIQ - Interactive Feature Importance",
        labels={
            "Importance": "F1 Score Decrease",
            "Feature": "Customer Feature"
        },
        hover_data={
            "Rank": True,
            "Standard Deviation": ":.5f",
            "Importance": ":.5f"
        }
    )

    fig.update_layout(
        template="plotly_dark",
        height=650,
        xaxis_title="Permutation Importance",
        yaxis_title="Customer Features"
    )

    fig.write_html(
        str(OUTPUT_HTML)
    )

    # --------------------------------------
    # 5. FINAL OUTPUT
    # --------------------------------------

    print("\n" + "=" * 55)
    print("       FEATURE IMPORTANCE COMPLETED")
    print("=" * 55)

    print("\nFiles saved successfully:")

    print("CSV:", OUTPUT_CSV)
    print("PNG:", OUTPUT_PNG)
    print("HTML:", OUTPUT_HTML)

    print("\nTop feature:", importance_df.iloc[0]["Feature"])

    print("\nYou can now use these results in ChurnIQ!")


# ------------------------------------------
# 6. RUN PROGRAM
# ------------------------------------------

if __name__ == "__main__":

    feature_importance()
