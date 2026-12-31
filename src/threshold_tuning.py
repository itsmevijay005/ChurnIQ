
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)

from src.preprocessing import load_dataset, clean_dataset


def tune_threshold():

    print("\n========== CHURNIQ THRESHOLD OPTIMIZATION ==========")

    # Load dataset
    df = load_dataset("data/customer_churn.csv")

    if df is None:
        return

    df = clean_dataset(df)

    # Separate features and target
    X = df.drop(columns=["Churn"])
    y = df["Churn"].astype(int)

    # Split dataset (same split used during training)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Load trained model
    model = joblib.load("models/churn_model.pkl")

    # Get churn probabilities
    probabilities = model.predict_proba(X_test)[:, 1]

    # Test different thresholds
    thresholds = [
        0.30, 0.35, 0.40, 0.45,
        0.50, 0.55, 0.60, 0.65, 0.70
    ]

    results = []

    for threshold in thresholds:

        predictions = (probabilities >= threshold).astype(int)

        precision = precision_score(
            y_test, predictions, zero_division=0
        )

        recall = recall_score(
            y_test, predictions, zero_division=0
        )

        f1 = f1_score(
            y_test, predictions, zero_division=0
        )

        accuracy = accuracy_score(y_test, predictions)

        results.append({
            "Threshold": threshold,
            "Accuracy": round(accuracy, 4),
            "Precision": round(precision, 4),
            "Recall": round(recall, 4),
            "F1 Score": round(f1, 4)
        })

    # Display comparison
    results_df = pd.DataFrame(results)

    print("\nTHRESHOLD COMPARISON")
    print(results_df.to_string(index=False))

    # Find highest F1 threshold
    best_result = results_df.loc[
        results_df["F1 Score"].idxmax()
    ]

    print("\n========== BEST THRESHOLD ==========")

    print("Best Threshold:", best_result["Threshold"])
    print("Best F1 Score:", best_result["F1 Score"])
    print("Precision:", best_result["Precision"])
    print("Recall:", best_result["Recall"])

    # Save results
    results_df.to_csv(
        "models/threshold_results.csv",
        index=False
    )

    print("\nThreshold optimization completed!")
    print("Results saved: models/threshold_results.csv")


if __name__ == "__main__":
    tune_threshold()
