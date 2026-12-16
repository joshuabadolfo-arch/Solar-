import os
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(
    page_title="Domestic Trade Analytics & ML Suite",
    layout="wide",
)

st.title("Domestic Trade Statistics — Analytics & ML Web App")
st.caption(
    "Includes Descriptive Analytics, Predictive Analytics, Model Comparison Matrix, and ROC Curve Analysis."
)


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
        "Could not find `Domestic_Trade_Statistics(1).csv`. "
        "Please place it in the app folder/GitHub repo or upload a CSV file above."
    )
    st.stop()


uploaded_file = st.file_uploader("Upload CSV dataset", type=["csv"])
df = load_dataset(uploaded_file)

for col in ["Year", "Quantity (MT)", "Value (USD)"]:
    if col in df.columns:
        df[col] = clean_numeric_series(df[col])

required_cols = ["Mode of Transport", "Commodity Category", "Quantity (MT)", "Value (USD)"]
missing_required = [c for c in required_cols if c not in df.columns]
if missing_required:
    st.error(f"Missing required columns: {', '.join(missing_required)}")
    st.stop()

df = df.dropna(subset=required_cols).copy()

# Sidebar controls
st.sidebar.header("Model & Target Settings")
threshold = st.sidebar.number_input(
    "High Value Threshold (USD)",
    min_value=500000,
    max_value=10000000,
    value=3000000,
    step=250000,
)
test_split_pct = st.sidebar.slider("Test Split %", min_value=10, max_value=40, value=25, step=5)
test_size = test_split_pct / 100.0

df["High Value Shipment"] = (df["Value (USD)"] >= threshold).astype(int)

if df["High Value Shipment"].nunique() < 2:
    st.warning("Adjust the High Value Threshold so both classes (0 and 1) are present.")
    st.stop()

# Navigation tabs
tab_desc, tab_pred, tab_comp, tab_roc = st.tabs([
    "1. Descriptive Analytics",
    "2. Predictive Analytics",
    "3. Comparison Matrix",
    "4. ROC Curve & Matrix",
])

# ---------------------------------------------------------------------------
# TAB 1: DESCRIPTIVE ANALYTICS
# ---------------------------------------------------------------------------
with tab_desc:
    st.subheader("Key Trade Metrics")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Shipments", f"{len(df):,}")
    k2.metric("Total Quantity (MT)", f"{df['Quantity (MT)'].sum():,.2f}")
    k3.metric("Total Value (USD)", f"${df['Value (USD)'].sum():,.0f}")
    k4.metric("High-Value Share", f"{df['High Value Shipment'].mean() * 100:.1f}%")

    c1, c2 = st.columns(2)
    with c1:
        by_mode = (
            df.groupby("Mode of Transport", as_index=False)["Value (USD)"]
            .sum()
            .sort_values("Value (USD)", ascending=False)
        )
        fig_mode = px.bar(
            by_mode,
            x="Mode of Transport",
            y="Value (USD)",
            color="Mode of Transport",
            title="Total Trade Value by Mode of Transport",
        )
        st.plotly_chart(fig_mode, use_container_width=True)

    with c2:
        by_comm = (
            df.groupby("Commodity Category", as_index=False)["Value (USD)"]
            .sum()
            .sort_values("Value (USD)", ascending=True)
        )
        fig_comm = px.bar(
            by_comm,
            x="Value (USD)",
            y="Commodity Category",
            orientation="h",
            title="Total Trade Value by Commodity Category",
        )
        st.plotly_chart(fig_comm, use_container_width=True)

    if "Year" in df.columns and "Quarter" in df.columns:
        df["Period"] = df["Year"].astype(int).astype(str) + " " + df["Quarter"].astype(str)
        by_period = df.groupby("Period", as_index=False)[["Quantity (MT)", "Value (USD)"]].sum()
        fig_trend = px.line(
            by_period,
            x="Period",
            y="Value (USD)",
            markers=True,
            title="Trade Value Trend Over Time",
        )
        st.plotly_chart(fig_trend, use_container_width=True)

    st.subheader("Summary Statistics")
    st.dataframe(
        df[["Quantity (MT)", "Value (USD)", "High Value Shipment"]].describe().T.style.format("{:.2f}"),
        use_container_width=True,
    )

    with st.expander("View Filtered Dataset"):
        st.dataframe(df, use_container_width=True)

# ---------------------------------------------------------------------------
# MODEL TRAINING SHARED BY PREDICTIVE, COMPARISON & ROC TABS
# ---------------------------------------------------------------------------
available_features = [
    col for col in df.columns
    if col not in ["Trade ID", "Value (USD)", "High Value Shipment", "Period"]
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

selected_features = st.sidebar.multiselect(
    "Model Features",
    options=available_features,
    default=default_features,
)

if not selected_features:
    st.error("Please select at least one feature in the sidebar.")
    st.stop()

X = df[selected_features].copy()
y = df["High Value Shipment"].copy()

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
    transformers.append((
        "cat",
        Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]),
        cat_cols,
    ))
if num_cols:
    transformers.append((
        "num",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]),
        num_cols,
    ))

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

fitted_pipes = {}
comparison_rows = []
roc_points = {}
roc_matrix_rows = []

for name, clf in models.items():
    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", clf),
    ])
    pipe.fit(X_train, y_train)
    fitted_pipes[name] = pipe

    y_pred = pipe.predict(X_test)
    y_prob = pipe.predict_proba(X_test)[:, 1]
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    auc_score = roc_auc_score(y_test, y_prob)
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()

    # Youden's J statistic optimal threshold on ROC curve
    j_scores = tpr - fpr
    best_idx = int(np.argmax(j_scores))
    opt_thresh = float(thresholds[best_idx]) if thresholds[best_idx] <= 1.0 else 0.50

    comparison_rows.append({
        "Model": name,
        "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "Precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "F1 Score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "ROC AUC": round(float(auc_score), 4),
    })

    roc_points[name] = (fpr, tpr, auc_score)
    roc_matrix_rows.append({
        "Model": name,
        "ROC AUC": round(float(auc_score), 4),
        "TPR (Recall @ 0.50)": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "FPR (@ 0.50)": round(float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0, 4),
        "Optimal ROC Threshold": round(opt_thresh, 4),
        "TP": int(tp),
        "FP": int(fp),
        "TN": int(tn),
        "FN": int(fn),
    })

comp_df = pd.DataFrame(comparison_rows)
roc_matrix_df = pd.DataFrame(roc_matrix_rows)

# ---------------------------------------------------------------------------
# TAB 2: PREDICTIVE ANALYTICS
# ---------------------------------------------------------------------------
with tab_pred:
    st.subheader("Predict High-Value Shipment")
    selected_model_name = st.selectbox("Choose Prediction Model", list(fitted_pipes.keys()))
    active_pipe = fitted_pipes[selected_model_name]

    input_data = {}
    cols_ui = st.columns(2)
    for idx, col in enumerate(selected_features):
        target_ui = cols_ui[idx % 2]
        if col in num_cols:
            default_val = float(X[col].median())
            input_data[col] = target_ui.number_input(f"{col}", value=default_val)
        else:
            options_list = sorted(X[col].dropna().unique().tolist())
            input_data[col] = target_ui.selectbox(f"{col}", options=options_list)

    if st.button("Predict Shipment Value Class"):
        input_df = pd.DataFrame([input_data])
        for c in num_cols:
            input_df[c] = clean_numeric_series(input_df[c]).astype(float)
        for c in cat_cols:
            input_df[c] = input_df[c].astype(str)

        pred_class = int(active_pipe.predict(input_df)[0])
        pred_prob = float(active_pipe.predict_proba(input_df)[0, 1])

        if pred_class == 1:
            st.success(
                f"Prediction: **High Value Shipment (>= ${threshold:,.0f})** "
                f"— Probability: **{pred_prob * 100:.1f}%**"
            )
        else:
            st.info(
                f"Prediction: **Standard Value Shipment (< ${threshold:,.0f})** "
                f"— High-Value Probability: **{pred_prob * 100:.1f}%**"
            )

# ---------------------------------------------------------------------------
# TAB 3: COMPARISON MATRIX
# ---------------------------------------------------------------------------
with tab_comp:
    st.subheader("Model Performance Comparison Matrix")
    st.dataframe(
        comp_df.style.format({
            "Accuracy": "{:.4f}",
            "Precision": "{:.4f}",
            "Recall": "{:.4f}",
            "F1 Score": "{:.4f}",
            "ROC AUC": "{:.4f}",
        }),
        use_container_width=True,
        hide_index=True,
    )

    melted = comp_df.melt(
        id_vars="Model",
        value_vars=["Accuracy", "Precision", "Recall", "F1 Score", "ROC AUC"],
        var_name="Metric",
        value_name="Score",
    )
    fig_comp = px.bar(
        melted,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        range_y=[0, 1.05],
        title="Model Comparison Across Evaluation Metrics",
    )
    st.plotly_chart(fig_comp, use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 4: ROC CURVE & ROC MATRIX
# ---------------------------------------------------------------------------
with tab_roc:
    st.subheader("ROC Curve Comparison")
    fig_roc = go.Figure()
    for name, (fpr, tpr, auc_score) in roc_points.items():
        fig_roc.add_trace(
            go.Scatter(
                x=fpr,
                y=tpr,
                mode="lines+markers",
                name=f"{name} (AUC = {auc_score:.4f})",
            )
        )
    fig_roc.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Classifier (AUC = 0.5000)",
            line=dict(dash="dash", color="gray"),
        )
    )
    fig_roc.update_layout(
        title="Receiver Operating Characteristic (ROC) Curves",
        xaxis_title="False Positive Rate (1 - Specificity)",
        yaxis_title="True Positive Rate (Sensitivity / Recall)",
        xaxis=dict(range=[0, 1]),
        yaxis=dict(range=[0, 1.05]),
    )
    st.plotly_chart(fig_roc, use_container_width=True)

    st.subheader("ROC & Classification Matrix")
    st.dataframe(
        roc_matrix_df.style.format({
            "ROC AUC": "{:.4f}",
            "TPR (Recall @ 0.50)": "{:.4f}",
            "FPR (@ 0.50)": "{:.4f}",
            "Optimal ROC Threshold": "{:.4f}",
        }),
        use_container_width=True,
        hide_index=True,
    )
