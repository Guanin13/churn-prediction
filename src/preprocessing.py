import pandas as pd


def clean_uploaded_telco_data(
    df: pd.DataFrame,
    expected_columns: list[str]
) -> pd.DataFrame:
    """
    Clean raw uploaded Telco data to match training features.

    Steps:
    - Drop customerID
    - Drop tenure == 0
    - Fix TotalCharges
    - Create NumServices
    - Binary encode 2-category columns
    - One-hot encode multi-category columns
    - Align columns to training schema
    """

    df = df.copy()

    # ------------------
    # Drop customerID
    # ------------------
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])
    
    if "Churn" in df.columns:
        df = df.drop(columns=["Churn"])

    # ------------------
    # Drop tenure == 0
    # ------------------
    if "tenure" in df.columns:
        df = df[df["tenure"] > 0].copy()

    # ------------------
    # Fix TotalCharges
    # ------------------
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"].astype(str).str.strip(),
            errors="coerce"
        )

    # ------------------
    # NumServices
    # ------------------
    service_yesno_cols = [
        "PhoneService",
        "MultipleLines",
        "OnlineBackup",
        "DeviceProtection",
        "StreamingTV",
        "StreamingMovies",
        "OnlineSecurity",
        "TechSupport",
    ]

    df["NumServices"] = 0
    for col in service_yesno_cols:
        if col in df.columns:
            df["NumServices"] += (df[col] == "Yes").astype(int)

    # InternetService != "No" counts as having internet
    if "InternetService" in df.columns:
        df["NumServices"] += (df["InternetService"] != "No").astype(int)

    # ------------------
    # Binary encoding
    # ------------------
    binary_maps = {
        "gender": {"Male": 1, "Female": 0},
        "Partner": {"Yes": 1, "No": 0},
        "Dependents": {"Yes": 1, "No": 0},
        "PhoneService": {"Yes": 1, "No": 0},
        "PaperlessBilling": {"Yes": 1, "No": 0},
    }

    for col, mapping in binary_maps.items():
        if col in df.columns:
            df[col] = df[col].map(mapping)

    # ------------------
    # One-hot encoding
    # ------------------
    multi_cat_cols = [
        "MultipleLines",
        "InternetService",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
        "Contract",
        "PaymentMethod",
    ]

    df = pd.get_dummies(
        df,
        columns=[c for c in multi_cat_cols if c in df.columns],
        drop_first=True
    )

    # ------------------
    # Align columns to training schema
    # ------------------
    for col in expected_columns:
        if col not in df.columns:
            df[col] = 0

    df = df[expected_columns]

    return df
