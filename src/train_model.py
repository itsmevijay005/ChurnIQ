
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)

from src.preprocessing import (
    load_dataset,
    clean_dataset,
    create_preprocessor
)


# ------------------------------------------
# 1. PROJECT PATHS
# ------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "data" / "customer_churn.csv"
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "churn_model.pkl"
COMPARISON_PATH = MODEL_DIR / "model_comparison.csv"
THRESHOLD_PATH = MODEL_DIR / "best_threshold.txt"


# ------------------------------------------
# 2. CREATE MACHINE LEARNING MODELS
# ------------------------------------------

def create_models():

    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ),

        "Decision Tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),

        "Extra Trees": ExtraTreesClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    }


# ------------------------------------------
# 3. EVALUATE MODEL
# ------------------------------------------

def evaluate_model(model, X, y, threshold=0.50):

    probabilities = model.predict_proba(X)[:, 1]

    predictions = (probabilities >= threshold).astype(int)

    return {
        "Accuracy": accuracy_score(y, predictions),
        "Precision": precision_score(
            y, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y, probabilities)
    }


# ------------------------------------------
# 4. FIND BEST THRESHOLD
# ------------------------------------------

def find_best_threshold(model, X_val, y_val):

    probabilities = model.predict_proba(X_val)[:, 1]

    best_threshold = 0.50
    best_f1 = -1

    print("\nVALIDATION THRESHOLD COMPARISON")

    print("-" * 65)

    print(
        f"{'Threshold':<15}"
        f"{'Precision':<15}"
        f"{'Recall':<15}"
        f"{'F1 Score':<15}"
    )

    for threshold in np.arange(0.30, 0.71, 0.05):

        predictions = (
            probabilities >= threshold
        ).astype(int)

        precision = precision_score(
            y_val, predictions, zero_division=0
        )

        recall = recall_score(
            y_val, predictions, zero_division=0
        )

        f1 = f1_score(
            y_val, predictions, zero_division=0
        )

        print(
            f"{threshold:<15.2f}"
            f"{precision:<15.4f}"
            f"{recall:<15.4f}"
            f"{f1:<15.4f}"
        )

        if f1 > best_f1:

            best_f1 = f1
            best_threshold = float(threshold)

    print("\nBest Validation Threshold:", round(best_threshold, 2))
    print("Best Validation F1 Score:", round(best_f1, 4))

    return best_threshold


# ------------------------------------------
# 5. TRAIN AND COMPARE MODELS
# ------------------------------------------

def train_models(
    X_train,
    X_val,
    y_train,
    y_val,
    preprocessor
):

    models = create_models()

    results = {}

    best_model = None
    best_name = ""
    best_score = -1

    for name, classifier in models.items():

        print("\n" + "=" * 55)
        print("Training:", name)
        print("=" * 55)

        pipeline = Pipeline(steps=[
            ("preprocessor", clone(preprocessor)),
            ("classifier", classifier)
        ])

        pipeline.fit(X_train, y_train)

        print("Training completed!")

        # Use validation data for model selection
        metrics = evaluate_model(
            pipeline,
            X_val,
            y_val,
            threshold=0.50
        )

        results[name] = metrics

        print("\nValidation Results:")

        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

        if metrics["F1 Score"] > best_score:

            best_score = metrics["F1 Score"]
            best_model = pipeline
            best_name = name

    return results, best_model, best_name, best_score


# ------------------------------------------
# 6. DISPLAY MODEL COMPARISON
# ------------------------------------------

def display_comparison(results):

    print("\n" + "=" * 75)
    print("CHURNIQ VALIDATION MODEL COMPARISON")
    print("=" * 75)

    results_df = pd.DataFrame.from_dict(
        results,
        orient="index"
    )

    results_df.index.name = "Model"

    results_df = results_df.sort_values(
        by="F1 Score",
        ascending=False
    )

    print(results_df.round(4).to_string())

    return results_df


# ------------------------------------------
# 7. SAVE BEST MODEL AND THRESHOLD
# ------------------------------------------

def save_model(model, model_name, threshold):

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    joblib.dump(model, MODEL_PATH)

    with open(THRESHOLD_PATH, "w") as file:
        file.write(str(threshold))

    print("\nBEST MODEL INFORMATION")
    print("-" * 55)

    print("Best Model:", model_name)
    print("Selected Threshold:", round(threshold, 2))

    print("\nModel saved:", MODEL_PATH)
    print("Threshold saved:", THRESHOLD_PATH)


# ------------------------------------------
# 8. FINAL TEST EVALUATION
# ------------------------------------------

def final_test_evaluation(
    model,
    X_test,
    y_test,
    threshold
):

    print("\n" + "=" * 65)
    print("CHURNIQ FINAL TEST RESULTS")
    print("=" * 65)

    metrics = evaluate_model(
        model,
        X_test,
        y_test,
        threshold
    )

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    print("Confusion Matrix:")

    print(confusion_matrix(y_test, predictions))

    return metrics


# ------------------------------------------
# 9. SAVE COMPARISON REPORT
# ------------------------------------------

def save_comparison(results_df, test_metrics):

    MODEL_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results_df.to_csv(COMPARISON_PATH)

    test_df = pd.DataFrame(
        [test_metrics],
        index=["Best Model - Final Test"]
    )

    test_df.index.name = "Model"

    test_path = MODEL_DIR / "final_test_results.csv"

    test_df.to_csv(test_path)

    print("\nValidation comparison saved:", COMPARISON_PATH)
    print("Final test results saved:", test_path)


# ------------------------------------------
# 10. MAIN EXECUTION
# ------------------------------------------

def main():

    print("\n")
    print("=" * 60)
    print("          CHURNIQ MODEL TRAINING")
    print("=" * 60)

    # Load dataset
    print("\nLoading dataset...")

    df = load_dataset(str(DATASET_PATH))

    if df is None:
        print("Dataset not found!")
        return

    # Clean dataset
    df = clean_dataset(df)

    if df is None or "Churn" not in df.columns:
        print("Dataset cleaning failed or Churn column is missing!")
        return

    print("Cleaned dataset shape:", df.shape)

    # Separate features and target
    X = df.drop(columns=["Churn"])
    y = df["Churn"]

    # First split: 70% training, 30% remaining
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=42,
        stratify=y
    )

    # Second split: 15% validation, 15% testing
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=42,
        stratify=y_temp
    )

    print("\nDATASET SPLIT")
    print("-" * 40)
    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))
    print("Testing samples:", len(X_test))

    # Create preprocessor using training data columns
    preprocessor = create_preprocessor(X_train)

    # Train and compare models
    results, best_model, best_name, best_score = train_models(
        X_train,
        X_val,
        y_train,
        y_val,
        preprocessor
    )

    if best_model is None:
        print("Model training failed!")
        return

    # Display validation comparison
    results_df = display_comparison(results)

    # Tune threshold using validation data only
    best_threshold = find_best_threshold(
        best_model,
        X_val,
        y_val
    )

    # Evaluate once on untouched test data
    test_metrics = final_test_evaluation(
        best_model,
        X_test,
        y_test,
        best_threshold
    )

    # Save model and threshold
    save_model(
        best_model,
        best_name,
        best_threshold
    )

    # Save reports
    save_comparison(
        results_df,
        test_metrics
    )

    print("\n" + "=" * 60)
    print("CHURNIQ MODEL TRAINING COMPLETED!")
    print("=" * 60)


# ------------------------------------------
# 11. RUN PROGRAM
# ------------------------------------------

if __name__ == "__main__":
    main()
