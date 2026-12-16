import os
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="Domestic Trade ML Comparison",
    layout="wide",
)

st.title("Domestic Trade Statistics — Model Performance Comparison")

DEFAULT_CSV = "Domestic_Trade_Statistics_80pct_v2.csv"

uploaded_file = st.file_uploader("Upload CSV dataset", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
elif os.path.exists(DEFAULT_CSV):
    df = pd.read_csv(DEFAULT_CSV)
else:
    st.error(f"Could not find '{DEFAULT_CSV}'. Please upload a CSV file.")
    st.stop()

# Clean any accidental summary rows (e.g., rows where Year or Mode of Transport is missing)
df = df.dropna(subset=["Mode of Transport", "Commodity Category", "Quantity (MT)", "Value (USD)"]).copy()
df["Quantity (MT)"] = pd.to_numeric(df["Quantity (MT)"], errors="coerce")
df["Value (USD)"] = pd.to_numeric(df["Value (USD)"], errors="coerce")
df = df.dropna(subset=["Quantity (MT)", "Value (USD)"]).copy()

# Create target column: High Value Shipment (>= $3,000,000)
threshold = st.sidebar.number_input(
    "High Value Threshold (USD)",
    min_value=500000,
    max_value=10000000,
    value=3000000,
    step=250000,
)
df["High Value Shipment"] = (df["Value (USD)"] >= threshold).astype(int)

available_features = [
    col for col in df.columns
    if col not in ["Trade ID", "High Value Shipment"]
]

default_features = [
    c for c in [
        "Mode of Transport",
        "Commodity Category",
        "Origin Region",
        "Destination Region",
        "Quantity (MT)",
    ]
    if c in available_features
]

selected_features = st.multiselect(
    "Select Features",
    options=available_features,
    default=default_features,
)

if not selected_features:
    st.warning("Please select at least one feature to train the models.")
    st.stop()

test_split_pct = st.slider("Test Split %", min_value=10, max_value=40, value=25, step=5)
test_size = test_split_pct / 100.0

X = df[selected_features]
y = df["High Value Shipment"]

cat_cols = [c for c in selected_features if df[c].dtype == "object" or str(df[c].dtype) == "category"]
num_cols = [c for c in selected_features if c not in cat_cols]

transformers = []
if cat_cols:
    transformers.append(("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols))
if num_cols:
    transformers.append(("num", StandardScaler(), num_cols))

preprocessor = ColumnTransformer(transformers=transformers)

stratify_arg = y if y.value_counts().min() >= 2 else None
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=42, stratify=stratify_arg
)

models = {
    "Random Forest": RandomForestClassifier(n_estimators=150, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
}

results = []
for model_name, clf in models.items():
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", clf),
    ])
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    results.append({
        "Model": model_name,
        "Accuracy": round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
    })

results_df = pd.DataFrame(results)

st.subheader("Model Performance Comparison Matrix")
st.dataframe(
    results_df.style.format({
        "Accuracy": "{:.4f}",
        "Precision": "{:.4f}",
        "Recall": "{:.4f}",
    }),
    use_container_width=True,
    hide_index=True,
)

melted_df = results_df.melt(
    id_vars="Model",
    value_vars=["Accuracy", "Precision", "Recall"],
    var_name="Metric",
    value_name="Score",
)

st.subheader("Model Comparison Across Evaluation Metrics")
fig = px.bar(
    melted_df,
    x="Metric",
    y="Score",
    color="Model",
    barmode="group",
    range_y=[0, 1.05],
)
st.plotly_chart(fig, use_container_width=True)

with st.expander("Preview Dataset"):
    st.dataframe(df.head(25), use_container_width=True)
