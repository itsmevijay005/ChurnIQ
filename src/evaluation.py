import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

from sklearn.model_selection import train_test_split

from src.preprocessing import load_dataset, clean_dataset


def evaluate_model():

    print("\n========== CHURNIQ MODEL EVALUATION ==========")

    # Load dataset
    df = load_dataset("data/customer_churn.csv")

    if df is None:
        return

    df = clean_dataset(df)

    X = df.drop(columns=["Churn"])
    y = df["Churn"].astype(int)

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Load trained model
    model = joblib.load("models/churn_model.pkl")

    # Predictions
    y_pred = model.predict(X_test)

    y_probability = model.predict_proba(X_test)[:, 1]

    # Evaluation metrics
    print("\nAccuracy:", round(accuracy_score(y_test, y_pred), 4))

    print("Precision:", round(precision_score(y_test, y_pred), 4))

    print("Recall:", round(recall_score(y_test, y_pred), 4))

    print("F1 Score:", round(f1_score(y_test, y_pred), 4))

    print("ROC-AUC:", round(roc_auc_score(y_test, y_probability), 4))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))


if __name__ == "__main__":
    evaluate_model()