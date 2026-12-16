import os
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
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


def clean_numeric_series(series: pd.Series) -> pd.Series:
    """Strip currency signs, commas, and whitespace before converting to float."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    cleaned = (
        series.astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(cleaned, errors="coerce")


def load_dataset(uploaded) -> pd.DataFrame:
    if uploaded is not None:
        return pd.read_csv(uploaded)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(base_dir, "Domestic_Trade_Statistics(1).csv"),
        os.path.join(os.getcwd(), "Domestic_Trade_Statistics(1).csv"),
        os.path.join(base_dir, "Domestic_Trade_Statistics_80pct_v2.csv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return pd.read_csv(path)

    st.error(
        "Could not find `Domestic_Trade_Statistics(1).csv` in the repository folder. "
        "Please upload it to your GitHub repo or use the file uploader above."
    )
    st.stop()


uploaded_file = st.file_uploader("Upload CSV dataset", type=["csv"])
df = load_dataset(uploaded_file)

# Clean all known numeric columns (handles strings like '14,250.50' and '$1,850,000')
for col in ["Year", "Quantity (MT)", "Value (USD)"]:
    if col in df.columns:
        df[col] = clean_numeric_series(df[col])

required_cols = ["Mode of Transport", "Commodity Category", "Quantity (MT)", "Value (USD)"]
missing_required = [c for c in required_cols if c not in df.columns]
if missing_required:
    st.error(f"Missing expected columns: {', '.join(missing_required)}")
    st.stop()

df = df.dropna(subset=required_cols).copy()

# Sidebar target configuration
threshold = st.sidebar.number_input(
    "High Value Threshold (USD)",
    min_value=500000,
    max_value=10000000,
    value=3000000,
    step=250000,
)
df["High Value Shipment"] = (df["Value (USD)"] >= threshold).astype(int)

if df["High Value Shipment"].nunique() < 2:
    st.warning(
        "All rows fall into a single class at this threshold. "
        "Adjust the High Value Threshold in the sidebar so both 0 and 1 classes exist."
    )
    st.stop()

available_features = [
    col for col in df.columns
    if col not in ["Trade ID", "Value (USD)", "High Value Shipment"]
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

X = df[selected_features].copy()
y = df["High Value Shipment"].copy()

# Strictly separate numeric vs categorical columns and enforce clean dtypes
num_cols = []
cat_cols = []
for col in selected_features:
    converted = clean_numeric_series(X[col])
    if pd.api.types.is_numeric_dtype(X[col]) or converted.notna().mean() > 0.9:
        X[col] = converted.astype(float)
        num_cols.append(col)
    else:
        X[col] = X[col].fillna("Unknown").astype(str)
        cat_cols.append(col)

transformers = []
if cat_cols:
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    transformers.append(("cat", cat_pipe, cat_cols))

if num_cols:
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    transformers.append(("num", num_pipe, num_cols))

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
