# Customer Churn Prediction — Streamlit App

This package contains a Streamlit application that can train a churn classification model from a CSV dataset and provide interactive predictions.

## Files
- `app.py` — Streamlit dashboard and prediction interface
- `requirements.txt` — Python dependencies

## Deploy with your GitHub repository
1. Extract this ZIP file.
2. Upload `app.py` and `requirements.txt` to the root of your `Customer-Churn-Prediction` GitHub repository.
3. Ensure your churn dataset CSV is also in the repository root, or upload it through the app's sidebar after deployment.
4. In Streamlit Community Cloud, select your repository and branch.
5. Set **Main file path** to `app.py`.
6. Deploy.

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Dataset
The app supports a CSV uploaded in the sidebar. It also automatically looks for common filenames such as `Churn_Modelling.csv`, `customer_churn.csv`, `Customer_Churn.csv`, and `Telco-Customer-Churn.csv`.

After loading the dataset, select the target column and input features. The app trains a Random Forest classifier using a preprocessing pipeline for numerical and categorical columns. It reports accuracy, precision, recall, F1-score and a confusion matrix.

## Important
This is a generic deployment-ready app template because the exact contents of the linked GitHub repository could not be verified here. Confirm the target column and feature set match your notebook before using the results in a portfolio or report. The app retrains from the CSV on startup/session; it does not load a previously trained model artifact.
