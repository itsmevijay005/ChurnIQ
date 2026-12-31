# 🚀 ChurnIQ – Customer Churn Prediction & Explainability Platform

An AI-powered Customer Churn Prediction and Explainability Platform built using Python and Streamlit. ChurnIQ helps businesses identify customers who are likely to leave their services by using machine learning models and explainable AI techniques.

## 🌐 Live Demo

🔗 **Live Application:** https://churniq-platform.streamlit.app/

💻 **GitHub Repository:** https://github.com/itsmevijay005/ChurnIQ

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-red?logo=streamlit)](https://churniq-platform.streamlit.app/)
[![GitHub](https://img.shields.io/badge/GitHub-Repository-black?logo=github)](https://github.com/itsmevijay005/ChurnIQ)
[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Framework-Streamlit-FF4B4B?logo=streamlit)](https://streamlit.io/)

---

## 📌 Project Overview

Customer churn is one of the major challenges faced by subscription-based businesses. Losing customers can negatively affect revenue, customer relationships, and business growth.

**ChurnIQ** uses machine learning to analyze customer information, predict potential customer churn, and provide insights into the factors influencing customer decisions.

The platform provides an interactive dashboard where users can explore customer data, analyze churn patterns, predict individual customer churn, understand important features, and interpret model predictions using SHAP explainability.

## 🎯 Project Objectives

- Predict whether a customer is likely to leave a service.
- Analyze customer churn patterns and behavior.
- Identify the major factors influencing customer churn.
- Compare machine learning models.
- Provide understandable predictions using Explainable AI.
- Support data-driven customer retention strategies.

---

## ✨ Key Features

### 1. 📊 Dashboard
- Overall customer statistics.
- Total customers and churned customers.
- Customer retention and churn rate.
- Interactive visualizations.
- Overview of customer behavior.

### 2. 📉 Churn Analysis
- Analyze customer churn patterns.
- Explore customer demographics and service usage.
- Compare churn across different customer categories.
- Visualize important churn trends.

### 3. 🤖 Customer Prediction
- Enter individual customer details.
- Predict whether a customer is likely to churn.
- Display churn probability.
- Identify potential high-risk customers.

### 4. 📈 Feature Importance
- Identify the most influential customer attributes.
- Analyze which features contribute to churn prediction.
- Use permutation importance to understand model behavior.
- Visualize important features.

### 5. 🧠 Model Explainability (SHAP)
- Explain machine learning predictions.
- Understand how individual features influence predictions.
- Visualize global feature importance.
- Explore individual customer explanations.
- Improve model transparency and interpretability.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Streamlit | Interactive web application |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Machine learning and preprocessing |
| Joblib | Model serialization |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Plotly | Interactive charts |
| SHAP | Explainable AI |

---

## 📂 Dataset

**Dataset:** Telco Customer Churn Dataset

The project uses customer information from a telecommunications dataset.

Dataset statistics:

| Description | Value |
|---|---:|
| Total Customers | 7,043 |
| Churned Customers | 1,869 |
| Retained Customers | 5,174 |
| Churn Rate | 26.54% |

The dataset contains customer information such as:

- Customer demographics
- Tenure
- Contract type
- Monthly charges
- Total charges
- Internet services
- Payment methods
- Additional subscribed services
- Customer churn status

**Target Variable:** `Churn`

- `Yes` – Customer has churned.
- `No` – Customer has been retained.

---

## ⚙️ Machine Learning Workflow

The project follows a complete machine learning workflow:

1. **Data Collection:** Load the Telco Customer Churn dataset.
2. **Data Cleaning:** Handle missing values, duplicates, and incorrect data types.
3. **Data Preprocessing:** Separate numerical and categorical features.
4. **Feature Engineering:** Apply suitable transformations to input features.
5. **Model Training:** Train and compare multiple classification algorithms.
6. **Model Evaluation:** Evaluate models using classification metrics.
7. **Model Selection:** Select the best-performing model based on the evaluation process.
8. **Model Saving:** Save the trained model using Joblib.
9. **Prediction:** Generate predictions for customer information.
10. **Explainability:** Use SHAP and feature importance techniques to understand model behavior.
11. **Deployment:** Deploy the interactive application using Streamlit Community Cloud.

### Machine Learning Algorithms

The project includes the following classification algorithms:

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Extra Trees Classifier

### Model Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC Score
- Confusion Matrix
- Classification Report

---

## 🔍 Explainable AI

ChurnIQ integrates **SHAP (SHapley Additive exPlanations)** to make machine learning predictions easier to understand.

SHAP helps explain:

- Which customer features influence predictions.
- How individual features contribute to churn risk.
- Which features have the greatest overall impact.
- Why a particular customer may be predicted as likely to churn.

The platform also uses permutation feature importance to analyze the contribution of different input features.

---

## 📁 Project Structure

```text
ChurnIQ/
│
├── assets/
│
├── components/
│
├── data/
│
├── models/
│
├── src/
│
├── app.py
│
├── requirements.txt
│
├── README.md
│
└── .gitignore
```

### Important Files and Directories

| File / Folder | Description |
|---|---|
| `app.py` | Main Streamlit application |
| `src/` | Machine learning and supporting modules |
| `components/` | Application components |
| `data/` | Dataset files |
| `models/` | Saved machine learning models and outputs |
| `assets/` | Images and other application resources |
| `requirements.txt` | Python dependencies |
| `.gitignore` | Files excluded from Git tracking |
| `README.md` | Project documentation |

---

## 💻 Installation and Setup

Follow these steps to run ChurnIQ on your local machine.

### Step 1: Clone the Repository

```bash
git clone https://github.com/itsmevijay005/ChurnIQ.git
```

### Step 2: Open the Project Directory

```bash
cd ChurnIQ
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

**Windows:**

```bash
venv\Scripts\activate
```

**Linux / macOS:**

```bash
source venv/bin/activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

Default local address:

```text
http://localhost:8501
```

---

## 📦 Requirements

The project uses the following Python libraries:

```text
streamlit
pandas
numpy
scikit-learn
joblib
matplotlib
seaborn
plotly
shap
```

Install all dependencies using:

```bash
pip install -r requirements.txt
```

---

## ☁️ Deployment

The application is deployed using **Streamlit Community Cloud**.

Deployment configuration:

- **Repository:** itsmevijay005/ChurnIQ
- **Branch:** main
- **Main file:** app.py
- **Platform:** Streamlit Community Cloud

🔗 **Access the deployed application:**  
https://churniq-platform.streamlit.app/

---

## 🚀 Future Enhancements

- Add real-time customer churn monitoring.
- Support uploading custom customer datasets.
- Improve prediction performance through hyperparameter tuning.
- Add automated customer retention recommendations.
- Integrate a database for storing customer prediction history.
- Add user authentication and role-based access.
- Implement advanced model monitoring and reporting.

---

## 👨‍💻 Author

**VIJAY SAI GUNA PAGOTI**

B.Tech – Computer Science and Engineering

**Technical Interests:**
- Python Programming
- Machine Learning
- Artificial Intelligence
- Data Science
- Full-Stack Development
- Explainable AI

🔗 **GitHub:** https://github.com/itsmevijay005

🔗 **LinkedIn:** https://www.linkedin.com/in/vijay-pagoti-20b03a2b4/

🔗 **Portfolio:** https://vijay-fresher-portfolio.vercel.app/

---

## ⭐ Support

If you find this project useful, consider giving the repository a ⭐ on GitHub.

**ChurnIQ – Predicting Customer Churn. Understanding Every Prediction.**
