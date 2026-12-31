
import joblib
import pandas as pd

MODEL_PATH = "models/churn_model.pkl"

THRESHOLD = 0.55


def predict_churn(customer_data):

    # Load trained model
    model = joblib.load(MODEL_PATH)

    # Convert customer input into DataFrame
    customer_df = pd.DataFrame([customer_data])

    # Predict churn probability
    probability = model.predict_proba(customer_df)[0][1]

    # Apply optimized threshold
    prediction = int(probability >= THRESHOLD)

    print("\n========== CHURNIQ PREDICTION ==========")

    print("Churn Probability:", round(probability * 100, 2), "%")

    print("Prediction:", "Likely to Churn" if prediction == 1 else "Likely to Stay")

    print("Risk Level:", 
          "High Risk" if probability >= THRESHOLD else "Low Risk")

    return {
        "prediction": prediction,
        "probability": probability,
        "risk_level": "High Risk" if probability >= THRESHOLD else "Low Risk"
    }


if __name__ == "__main__":

    sample_customer = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 1,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 70.0,
        "TotalCharges": 70.0
    }

    predict_churn(sample_customer)
