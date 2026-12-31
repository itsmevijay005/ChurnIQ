
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer


# ------------------------------------------
# 1. LOAD DATASET
# ------------------------------------------

def load_dataset(file_path):

    try:
        df = pd.read_csv(file_path)
        print("Dataset loaded successfully!")
        return df

    except FileNotFoundError:
        print("Dataset file not found.")
        return None


# ------------------------------------------
# 2. DATA INSPECTION
# ------------------------------------------

def inspect_dataset(df):

    print("\n========== CHURNIQ DATA REPORT ==========")

    print("\nDataset Shape:", df.shape)

    print("\nColumn Data Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Records:", df.duplicated().sum())

    print("\nChurn Distribution:")
    print(df["Churn"].value_counts())

    print("\nChurn Percentage:")
    print(
        (df["Churn"].value_counts(normalize=True) * 100).round(2)
    )


# ------------------------------------------
# 3. DATA CLEANING
# ------------------------------------------

def clean_dataset(df):

    df = df.copy()

    # Remove duplicate records
    df = df.drop_duplicates()

    # Remove unnecessary customer ID
    df = df.drop(columns=["customerID"], errors="ignore")

    # Convert empty strings into missing values
    df = df.replace(r"^\s*$", np.nan, regex=True)

    # Convert TotalCharges into numeric
    df["TotalCharges"] = pd.to_numeric(
        df["TotalCharges"], errors="coerce"
    )

    # Convert target variable
    df["Churn"] = df["Churn"].map({
        "Yes": 1,
        "No": 0
    })

    # Remove rows with missing target
    df = df.dropna(subset=["Churn"])

    print("\nData cleaning completed!")
    print("Cleaned dataset shape:", df.shape)

    return df


# ------------------------------------------
# 4. CREATE PREPROCESSING PIPELINE
# ------------------------------------------

def create_preprocessor(X):

    numerical_columns = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    # Numerical preprocessing
    numerical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    # Combine both pipelines
    preprocessor = ColumnTransformer(
        transformers=[
            ("numerical", numerical_pipeline, numerical_columns),
            ("categorical", categorical_pipeline, categorical_columns)
        ]
    )

    return preprocessor


# ------------------------------------------
# 5. PREPARE TRAINING AND TESTING DATA
# ------------------------------------------

def prepare_data(df):

    # Clean dataset
    df = clean_dataset(df)

    # Separate features and target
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

    # Create preprocessing pipeline
    preprocessor = create_preprocessor(X_train)

    print("\n========== PREPROCESSING REPORT ==========")

    print("Training records:", X_train.shape[0])
    print("Testing records:", X_test.shape[0])

    print("Input features:", X.shape[1])

    print("\nTraining target distribution:")
    print(y_train.value_counts(normalize=True).round(3))

    print("\nPreprocessing pipeline created successfully!")

    return X_train, X_test, y_train, y_test, preprocessor


# ------------------------------------------
# 6. MAIN EXECUTION
# ------------------------------------------

if __name__ == "__main__":

    dataset_path = "data/customer_churn.csv"

    df = load_dataset(dataset_path)

    if df is not None:

        inspect_dataset(df)

        X_train, X_test, y_train, y_test, preprocessor = (
            prepare_data(df)
        )
