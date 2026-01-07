# 📉 Telco Customer Churn Prediction

This project predicts whether a telecom customer is likely to churn using machine learning.  
It includes data preprocessing, model training, and a **Streamlit web app** for interactive predictions.

---

## 🚀 Project Overview
Customer churn is a major challenge in the telecommunications industry.  
This project uses historical customer data to identify customers who are at risk of leaving, enabling businesses to take proactive retention actions.

---

## ✨ Key Features
- End-to-end churn prediction pipeline  
- Feature engineering and encoding  
- Tuned **Random Forest** model  
- Interactive **Streamlit app** for CSV uploads  

---

## 📁 Project Structure

```text
churn-prediction/
├── artifacts/
│   ├── best_rf.joblib
│   └── expected_columns.joblib
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
│   ├── 01_data_validation.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_feature_engineering.ipynb
│   └── 04_modeling.ipynb
├── src/
│   ├── app.py
│   └── preprocessing.py
├── requirements.txt
└── README.md
```
---

## 🤖 Model
- **Algorithm:** Random Forest Classifier  
- **Evaluation:** Stratified K-Fold Cross-Validation  
- **Key Metric:** Recall (to prioritise identifying churn customers)  
- **ROC-AUC:** ~0.84  

The trained model is saved using `joblib` and reused directly in the Streamlit app.

---

## 🧹 Data Preprocessing
The preprocessing logic includes:
- Dropping invalid records (e.g. `tenure = 0`)
- Creating a `NumServices` feature
- Binary encoding for two-category variables
- One-hot encoding for multi-category variables
- Feature alignment using a saved schema (`expected_columns.joblib`)  
  → ensures consistent predictions during deployment

---

## 🌐 Streamlit App
The Streamlit app allows users to:
- Upload raw Telco customer CSV files  
- Automatically clean and preprocess the data  
- Generate churn probabilities and predictions  
- Download prediction results
