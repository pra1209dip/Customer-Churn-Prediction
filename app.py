import streamlit as st
import pandas as pd
import numpy as np

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

st.set_page_config(page_title="Customer Churn Prediction", page_icon="📉", layout="wide")

st.title("📉 Customer Churn Prediction")
st.write("Explore customer data, train a classification model, and estimate whether a customer may leave.")

st.sidebar.header("Dataset")
uploaded = st.sidebar.file_uploader("Upload a customer churn CSV file", type=["csv"])

@st.cache_data
def read_csv(file_bytes):
    import io
    return pd.read_csv(io.BytesIO(file_bytes))

df = None
if uploaded is not None:
    try:
        df = read_csv(uploaded.getvalue())
    except Exception as e:
        st.error(f"Could not read the uploaded CSV: {e}")
        st.stop()
else:
    # Try common dataset filenames when the CSV is committed beside app.py.
    for filename in ["Churn_Modelling.csv", "customer_churn.csv", "Customer_Churn.csv", "Telco-Customer-Churn.csv"]:
        try:
            df = pd.read_csv(filename)
            st.sidebar.success(f"Loaded {filename}")
            break
        except FileNotFoundError:
            pass

if df is None:
    st.info("Upload your customer churn dataset (CSV) in the sidebar to begin. If your dataset is in the GitHub repository, place it beside app.py.")
    st.stop()

df = df.drop_duplicates().copy()
st.subheader("Dataset overview")
a, b, c = st.columns(3)
a.metric("Records", f"{len(df):,}")
b.metric("Columns", f"{df.shape[1]:,}")
c.metric("Duplicate rows removed", "—")

with st.expander("Preview dataset"):
    st.dataframe(df.head(20), use_container_width=True)

# Identify a likely target column but let the user choose.
likely_targets = [c for c in df.columns if c.lower().strip() in
                  ["exited", "churn", "churned", "customer_churn", "attrition", "target"]]
default_target = likely_targets[0] if likely_targets else df.columns[-1]
target = st.selectbox("Select the target column (the column that indicates churn)", df.columns,
                      index=list(df.columns).index(default_target))

if df[target].nunique(dropna=True) < 2:
    st.error("The selected target column must contain at least two classes.")
    st.stop()

# Remove common identifier fields from model inputs.
identifier_names = {"rownumber", "customerid", "customer_id", "surname", "id"}
candidate_features = [c for c in df.columns if c != target and c.lower().replace(" ", "").replace("-", "_") not in identifier_names]
features = st.multiselect("Select input features", candidate_features, default=candidate_features)

if not features:
    st.warning("Select at least one input feature.")
    st.stop()

data = df[features + [target]].dropna(subset=[target]).copy()
X = data[features]
y = data[target]

# Convert two-class targets to readable labels internally; retain original labels for display.
if y.nunique() > 20:
    st.error("The selected target appears to have too many unique values for a churn classification task. Select a binary or categorical churn column.")
    st.stop()

if st.button("Train prediction model", type="primary"):
    with st.spinner("Training the model and evaluating it on a hold-out test set..."):
        numeric_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()
        categorical_features = [c for c in X.columns if c not in numeric_features]

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])
        transformers = []
        if numeric_features:
            transformers.append(("numeric", numeric_pipeline, numeric_features))
        if categorical_features:
            transformers.append(("categorical", categorical_pipeline, categorical_features))

        preprocessor = ColumnTransformer(transformers=transformers)
        model = Pipeline([
            ("preprocessing", preprocessor),
            ("classifier", RandomForestClassifier(n_estimators=250, random_state=42,
                                                   class_weight="balanced"))
        ])

        stratify = y if y.value_counts().min() >= 2 else None
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=stratify
            )
            model.fit(X_train, y_train)
            predictions = model.predict(X_test)
            average = "binary" if y.nunique() == 2 and set(pd.Series(y).dropna().unique()).issubset({0, 1}) else "weighted"
            acc = accuracy_score(y_test, predictions)
            prec = precision_score(y_test, predictions, average=average, zero_division=0)
            rec = recall_score(y_test, predictions, average=average, zero_division=0)
            f1 = f1_score(y_test, predictions, average=average, zero_division=0)

            st.session_state["churn_model"] = model
            st.session_state["churn_features"] = features
            st.session_state["churn_target"] = target
            st.session_state["churn_metrics"] = (acc, prec, rec, f1)
            st.session_state["churn_labels"] = list(model.classes_)
            st.session_state["churn_cm"] = confusion_matrix(y_test, predictions, labels=model.classes_)
            st.session_state["churn_ready"] = True
        except Exception as e:
            st.error(f"Model training failed: {e}")
            st.stop()

if st.session_state.get("churn_ready", False):
    st.divider()
    st.subheader("Model performance")
    acc, prec, rec, f1 = st.session_state["churn_metrics"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy", f"{acc:.3f}")
    m2.metric("Precision", f"{prec:.3f}")
    m3.metric("Recall", f"{rec:.3f}")
    m4.metric("F1-score", f"{f1:.3f}")

    labels = st.session_state["churn_labels"]
    cm = pd.DataFrame(st.session_state["churn_cm"],
                      index=[f"Actual: {x}" for x in labels],
                      columns=[f"Predicted: {x}" for x in labels])
    st.caption("Confusion matrix")
    st.dataframe(cm, use_container_width=True)

    st.divider()
    st.subheader("Predict churn for a customer")
    model = st.session_state["churn_model"]
    chosen_features = st.session_state["churn_features"]
    inputs = {}
    left, right = st.columns(2)
    for i, col in enumerate(chosen_features):
        target_col = left if i % 2 == 0 else right
        series = X[col] if col in X.columns else df[col]
        if pd.api.types.is_numeric_dtype(series):
            med = float(pd.to_numeric(series, errors="coerce").median())
            lo = float(pd.to_numeric(series, errors="coerce").min())
            hi = float(pd.to_numeric(series, errors="coerce").max())
            if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
                inputs[col] = target_col.number_input(col, value=med)
            else:
                inputs[col] = target_col.number_input(col, min_value=lo, max_value=hi, value=min(max(med, lo), hi))
        else:
            options = sorted(series.dropna().astype(str).unique().tolist())
            if not options:
                inputs[col] = target_col.text_input(col, "")
            else:
                inputs[col] = target_col.selectbox(col, options)

    if st.button("Predict customer churn", type="primary", key="predict_customer"):
        row = pd.DataFrame([inputs], columns=chosen_features)
        result = model.predict(row)[0]
        st.success(f"Predicted class: {result}")
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(row)[0]
            prob_table = pd.DataFrame({"Class": model.classes_, "Probability": probabilities})
            st.write("Prediction probabilities")
            st.dataframe(prob_table, use_container_width=True)
            st.bar_chart(prob_table.set_index("Class"))

st.caption("Educational project only. Model performance depends on the uploaded dataset and should be validated before real business use.")
