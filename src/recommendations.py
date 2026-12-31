
def generate_recommendations(customer_data, prediction_result):

    recommendations = []

    churn_probability = prediction_result["churn_probability"]

    # 1. Churn risk analysis
    if churn_probability >= 70:
        risk_level = "High Risk"

        recommendations.append(
            "Offer a special discount to retain the customer."
        )

        recommendations.append(
            "Contact the customer through a retention specialist."
        )

    elif churn_probability >= 40:
        risk_level = "Medium Risk"

        recommendations.append(
            "Provide personalized offers and loyalty benefits."
        )

        recommendations.append(
            "Send customer satisfaction feedback surveys."
        )

    else:
        risk_level = "Low Risk"

        recommendations.append(
            "Continue regular customer engagement."
        )

    # 2. Contract analysis
    if customer_data.get("Contract") == "Month-to-month":

        recommendations.append(
            "Encourage the customer to switch to a yearly contract."
        )

    # 3. Tenure analysis
    if customer_data.get("tenure", 0) < 12:

        recommendations.append(
            "Provide onboarding support and first-year benefits."
        )

    # 4. Monthly charges analysis
    if customer_data.get("MonthlyCharges", 0) > 70:

        recommendations.append(
            "Offer a suitable lower-cost subscription plan."
        )

    # 5. Technical support analysis
    if customer_data.get("TechSupport") == "No":

        recommendations.append(
            "Offer technical support assistance."
        )

    return {
        "risk_level": risk_level,
        "recommendations": recommendations
    }


# ------------------------------------------
# TEST RECOMMENDATIONS
# ------------------------------------------

if __name__ == "__main__":

    sample_customer = {
        "Contract": "Month-to-month",
        "tenure": 1,
        "MonthlyCharges": 85,
        "TechSupport": "No"
    }

    prediction_result = {
        "churn_probability": 80.21
    }

    result = generate_recommendations(
        sample_customer,
        prediction_result
    )

    print("\n========== CUSTOMER RETENTION REPORT ==========")

    print("Risk Level:", result["risk_level"])

    print("\nRecommended Actions:")

    for recommendation in result["recommendations"]:
        print("-", recommendation)
