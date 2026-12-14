import io
from pathlib import Path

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
    page_title="Domestic Trade Statistics | Analytics & ML Suite",
    page_icon="📊",
    layout="wide",
)

DATA_CANDIDATES = [
    Path("data/Domestic_Trade_Statistics.csv"),
    Path("data/Domestic_Trade_Statistics.xlsx"),
    Path("Domestic_Trade_Statistics.csv"),
    Path("Domestic_Trade_Statistics.xlsx"),
]


@st.cache_data(show_spinner="Loading Domestic_Trade_Statistics...")
def load_file(file_path: str, mtime: float) -> pd.DataFrame:
    _ = mtime
    path = Path(file_path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path)


@st.cache_data(show_spinner="Reading uploaded file...")
def load_uploaded(file_bytes: bytes, file_name: str) -> pd.DataFrame:
    buffer = io.BytesIO(file_bytes)
    if file_name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(buffer)
    return pd.read_csv(buffer)


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned.columns = [str(c).strip() for c in cleaned.columns]
    for col in cleaned.columns:
        if cleaned[col].dtype == object or pd.api.types.is_string_dtype(cleaned[col]):
            # Strip currency symbols, commas, and whitespace before numeric conversion
            stripped = (
                cleaned[col]
                .astype(str)
                .str.replace(r"[$€£¥,\s]", "", regex=True)
                .str.strip()
            )
            numeric_try = pd.to_numeric(stripped, errors="coerce")
            if numeric_try.notna().mean() > 0.85 and cleaned[col].notna().mean() > 0.5:
                cleaned[col] = numeric_try
    return cleaned


@st.cache_data(show_spinner="Training predictive models & computing ROC metrics...")
def train_and_evaluate_models(
    df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    test_size: float,
    random_state: int,
):
    work_df = df[feature_cols + [target_col]].dropna(subset=[target_col]).copy()

    if len(work_df) < 10:
        raise ValueError(
            f"Only {len(work_df)} non-null rows available for `{target_col}`."
        )

    # Determine binary target:
    # - If numeric with >2 unique values, binarize at median (High vs Low)
    # - Otherwise create binary indicator for the top sorted class vs rest
    if pd.api.types.is_numeric_dtype(work_df[target_col]) and work_df[target_col].nunique() > 2:
        median_val = float(work_df[target_col].median())
        y = (work_df[target_col] >= median_val).astype(int)
        target_note = (
            f"Binary target derived from `{target_col}`: "
            f"**1 = High (>= {median_val:,.2f})**, **0 = Low (< {median_val:,.2f})**"
        )
    else:
        unique_vals = work_df[target_col].dropna().astype(str).unique().tolist()
        if len(unique_vals) < 2:
            raise ValueError(
                f"Target column `{target_col}` needs at least 2 distinct non-null values for classification."
            )
        positive_label = sorted(unique_vals)[-1]
        y = (work_df[target_col].astype(str) == positive_label).astype(int)
        target_note = (
            f"Binary target on `{target_col}`: **1 = '{positive_label}'**, **0 = Other**"
        )

    class_counts = y.value_counts()
    if y.nunique() < 2 or class_counts.min() < 2:
        raise ValueError(
            "Target classes are too imbalanced or only 1 class is present. "
            "Try selecting a target column with more variation (like `Value (USD)` or `Quantity (MT)`) or clearing global filters."
        )

    X = work_df[feature_cols]

    num_features = X.select_dtypes(include="number").columns.tolist()
    cat_features = [c for c in feature_cols if c not in num_features]

    transformers = []
    if num_features:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                num_features,
            )
        )
    if cat_features:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore", max_categories=30)),
                    ]
                ),
                cat_features,
            )
        )

    if not transformers:
        raise ValueError("No usable predictor features found.")

    preprocessor = ColumnTransformer(transformers=transformers)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    if y_train.nunique() < 2 or y_test.nunique() < 2:
        raise ValueError(
            "Train or test split ended up with only one class. Try adjusting the Test Split %."
        )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, max_depth=10, random_state=random_state, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=120, max_depth=4, random_state=random_state
        ),
    }

    comparison_rows = []
    roc_data = {}
    predictions_store = {}
    feature_importance_df = pd.DataFrame()

    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("model", clf)])
        pipe.fit(X_train, y_train)

        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.5).astype(int)

        fpr, tpr, thresholds = roc_curve(y_test, y_prob)
        auc_val = roc_auc_score(y_test, y_prob)

        comparison_rows.append(
            {
                "Model": name,
                "Accuracy": round(accuracy_score(y_test, y_pred), 4),
                "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
                "Recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
                "F1-Score": round(f1_score(y_test, y_pred, zero_division=0), 4),
                "ROC-AUC": round(auc_val, 4),
            }
        )

        roc_data[name] = {
            "fpr": fpr,
            "tpr": tpr,
            "thresholds": thresholds,
            "auc": auc_val,
        }
        predictions_store[name] = {
            "y_test": y_test.to_numpy(),
            "y_prob": y_prob,
        }

        if name == "Random Forest":
            try:
                feat_names = pipe.named_steps["prep"].get_feature_names_out()
                importances = pipe.named_steps["model"].feature_importances_
                feature_importance_df = (
                    pd.DataFrame({"Feature": feat_names, "Importance": importances})
                    .sort_values("Importance", ascending=False)
                    .head(15)
                )
            except Exception:
                pass

    comparison_df = pd.DataFrame(comparison_rows).sort_values("ROC-AUC", ascending=False)
    return comparison_df, roc_data, predictions_store, feature_importance_df, target_note


# --- Header & Data Loading ---
st.title("Domestic Trade Statistics — Analytics & Predictive Suite")
st.caption(
    "Descriptive Analytics • Comparison Matrix • Predictive Modeling • ROC Curve & Confusion Matrix"
)

with st.sidebar:
    st.header("1. Dataset Source")
    uploaded_file = st.file_uploader(
        "Upload Domestic_Trade_Statistics (CSV/Excel)",
        type=["csv", "xlsx", "xls"],
    )

df: pd.DataFrame | None = None
source_label = ""

if uploaded_file is not None:
    df = load_uploaded(uploaded_file.getvalue(), uploaded_file.name)
    source_label = f"Uploaded: `{uploaded_file.name}`"
else:
    for candidate in DATA_CANDIDATES:
        if candidate.exists():
            df = load_file(str(candidate), candidate.stat().st_mtime)
            source_label = f"Repository: `{candidate}`"
            break

if df is None or df.empty:
    st.warning(
        "Place `Domestic_Trade_Statistics.csv` inside a `data/` folder in your GitHub repo, "
        "or upload it via the sidebar to launch the analytics suite."
    )
    st.stop()

df = clean_dataframe(df)

numeric_cols = df.select_dtypes(include="number").columns.tolist()
categorical_cols = [c for c in df.columns if c not in numeric_cols]

# Global Sidebar Filters
with st.sidebar:
    st.header("2. Global Filters")
    filtered_df = df.copy()
    filterable_cats = [c for c in categorical_cols if 1 < df[c].nunique(dropna=True) <= 100]
    for col in filterable_cats[:3]:
        opts = sorted(filtered_df[col].dropna().astype(str).unique().tolist())
        chosen = st.multiselect(f"{col}", options=opts, default=[])
        if chosen:
            filtered_df = filtered_df[filtered_df[col].astype(str).isin(chosen)]

    st.divider()
    st.caption(f"Source: {source_label}")
    st.caption(f"Active rows: **{len(filtered_df):,}** / {len(df):,}")

# Top KPI Bar
k1, k2, k3, k4 = st.columns(4)
k1.metric("Records (Filtered)", f"{len(filtered_df):,}")
k2.metric("Total Features", f"{len(filtered_df.columns)}")
k3.metric("Numeric Metrics", f"{len(numeric_cols)}")
if numeric_cols:
    k4.metric(f"Sum of {numeric_cols[0]}", f"{filtered_df[numeric_cols[0]].sum():,.2f}")
else:
    k4.metric("Categorical Fields", f"{len(categorical_cols)}")

# --- Main Navigation Tabs ---
tab_desc, tab_comp, tab_pred, tab_roc = st.tabs(
    [
        "1. Descriptive Analytics",
        "2. Comparison Matrix",
        "3. Predictive Analytics & Model Matrix",
        "4. ROC Curve & Confusion Matrix",
    ]
)

# ==============================================================================
# TAB 1: DESCRIPTIVE ANALYTICS
# ==============================================================================
with tab_desc:
    st.subheader("Statistical Summary & Data Quality")
    if numeric_cols:
        desc_stats = filtered_df[numeric_cols].describe().T
        desc_stats["missing"] = filtered_df[numeric_cols].isna().sum()
        desc_stats["skewness"] = filtered_df[numeric_cols].skew(numeric_only=True)
        st.dataframe(desc_stats.style.format("{:,.2f}"), use_container_width=True)
    else:
        st.dataframe(filtered_df.describe(include="all").T, use_container_width=True)

    c_left, c_right = st.columns(2)
    with c_left:
        if numeric_cols:
            dist_col = st.selectbox("Select Numeric Variable for Distribution", numeric_cols)
            fig_hist = px.histogram(
                filtered_df,
                x=dist_col,
                nbins=30,
                marginal="box",
                title=f"Distribution & Boxplot: {dist_col}",
            )
            st.plotly_chart(fig_hist, use_container_width=True)

    with c_right:
        if len(numeric_cols) >= 2:
            corr = filtered_df[numeric_cols].corr()
            fig_corr = px.imshow(
                corr,
                text_auto=".2f",
                aspect="auto",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Correlation Matrix (Numeric Features)",
            )
            st.plotly_chart(fig_corr, use_container_width=True)
        elif categorical_cols:
            cat_dist_col = st.selectbox("Select Category Frequency", categorical_cols)
            vc = filtered_df[cat_dist_col].astype(str).value_counts().head(15).reset_index()
            vc.columns = [cat_dist_col, "Count"]
            fig_bar = px.bar(vc, x=cat_dist_col, y="Count", title=f"Top Categories: {cat_dist_col}")
            st.plotly_chart(fig_bar, use_container_width=True)

    with st.expander("Preview Raw / Filtered Dataset"):
        st.dataframe(filtered_df.head(200), use_container_width=True)

# ==============================================================================
# TAB 2: COMPARISON MATRIX
# ==============================================================================
with tab_comp:
    st.subheader("Cross-Dimensional Comparison Matrix")
    if len(categorical_cols) >= 1 and len(numeric_cols) >= 1:
        cm1, cm2, cm3, cm4 = st.columns(4)
        with cm1:
            row_dim = st.selectbox("Row Dimension", categorical_cols, index=0)
        with cm2:
            col_options = ["None (Single Dimension)"] + [c for c in categorical_cols if c != row_dim]
            col_dim = st.selectbox(
                "Column Dimension", col_options, index=1 if len(col_options) > 1 else 0
            )
        with cm3:
            val_metric = st.selectbox("Value Metric", numeric_cols, index=0)
        with cm4:
            agg_func = st.selectbox("Aggregation", ["sum", "mean", "median", "count"], index=0)

        if col_dim == "None (Single Dimension)":
            comp_matrix = (
                filtered_df.groupby(row_dim, dropna=False)[val_metric]
                .agg(["count", "sum", "mean", "median", "std"])
                .sort_values("sum", ascending=False)
            )
            total_sum = comp_matrix["sum"].sum()
            comp_matrix["Share (%)"] = (
                (comp_matrix["sum"] / total_sum) * 100 if total_sum != 0 else 0.0
            )
            st.dataframe(
                comp_matrix.style.background_gradient(
                    cmap="Blues", subset=["sum", "Share (%)"]
                ).format("{:,.2f}"),
                use_container_width=True,
            )
        else:
            pivot_df = pd.pivot_table(
                filtered_df,
                values=val_metric,
                index=row_dim,
                columns=col_dim,
                aggfunc=agg_func,
                fill_value=0,
                margins=True,
                margins_name="Total",
            )
            st.dataframe(
                pivot_df.style.background_gradient(cmap="YlGnBu", axis=None).format("{:,.2f}"),
                use_container_width=True,
            )

            # Heatmap visualization of the comparison matrix (excluding Total row/col)
            plot_pivot = pivot_df.drop(index="Total", errors="ignore").drop(
                columns="Total", errors="ignore"
            )
            fig_heat = px.imshow(
                plot_pivot,
                text_auto=".2s",
                aspect="auto",
                color_continuous_scale="Blues",
                title=f"Comparison Matrix Heatmap: {row_dim} vs {col_dim} ({agg_func} of {val_metric})",
            )
            st.plotly_chart(fig_heat, use_container_width=True)
    else:
        st.info(
            "At least 1 categorical column and 1 numeric column are required to build a Comparison Matrix."
        )

# ==============================================================================
# TAB 3: PREDICTIVE ANALYTICS & MODEL COMPARISON MATRIX
# ==============================================================================
with tab_pred:
    st.subheader("Predictive Modeling & Algorithm Comparison Matrix")
    min_rows_required = 30
    if len(df.columns) < 2 or len(filtered_df) < min_rows_required:
        st.warning(
            f"At least {min_rows_required} rows and 2 columns are needed to train predictive models "
            f"(currently {len(filtered_df)} rows)."
        )
    else:
        p1, p2, p3 = st.columns([2, 2, 1])
        with p1:
            default_target_idx = len(df.columns) - 1
            target_col = st.selectbox(
                "Select Target Variable to Predict", df.columns.tolist(), index=default_target_idx
            )
        with p2:
            available_features = [c for c in df.columns if c != target_col]
            selected_features = st.multiselect(
                "Select Predictor Features",
                options=available_features,
                default=available_features[: min(8, len(available_features))],
            )
        with p3:
            test_split = st.slider("Test Split %", min_value=15, max_value=40, value=25, step=5) / 100.0

        if not selected_features:
            st.info("Select at least one predictor feature to run predictive analytics.")
        else:
            try:
                comparison_df, roc_data, predictions_store, feat_imp_df, target_note = (
                    train_and_evaluate_models(
                        filtered_df,
                        target_col=target_col,
                        feature_cols=selected_features,
                        test_size=test_split,
                        random_state=42,
                    )
                )
                st.info(target_note)

                st.markdown("#### Model Performance Comparison Matrix")
                st.dataframe(
                    comparison_df.style.highlight_max(
                        subset=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
                        color="#d1fae5",
                    ).format(
                        {
                            "Accuracy": "{:.4f}",
                            "Precision": "{:.4f}",
                            "Recall": "{:.4f}",
                            "F1-Score": "{:.4f}",
                            "ROC-AUC": "{:.4f}",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

                col_m1, col_m2 = st.columns(2)
                with col_m1:
                    melted_metrics = comparison_df.melt(
                        id_vars="Model",
                        value_vars=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"],
                        var_name="Metric",
                        value_name="Score",
                    )
                    fig_model_comp = px.bar(
                        melted_metrics,
                        x="Metric",
                        y="Score",
                        color="Model",
                        barmode="group",
                        range_y=[0, 1.05],
                        title="Model Comparison Across Evaluation Metrics",
                    )
                    st.plotly_chart(fig_model_comp, use_container_width=True)

                with col_m2:
                    if not feat_imp_df.empty:
                        fig_imp = px.bar(
                            feat_imp_df.sort_values("Importance", ascending=True),
                            x="Importance",
                            y="Feature",
                            orientation="h",
                            title="Top Drivers / Feature Importance (Random Forest)",
                        )
                        st.plotly_chart(fig_imp, use_container_width=True)

                # Store results in session state for Tab 4
                st.session_state["roc_data"] = roc_data
                st.session_state["predictions_store"] = predictions_store
                st.session_state["target_note"] = target_note
            except Exception as exc:
                st.error(f"Could not train models with current selection: {exc}")

# ==============================================================================
# TAB 4: ROC CURVE & CONFUSION MATRIX
# ==============================================================================
with tab_roc:
    st.subheader("ROC Curve Comparison & Classification Confusion Matrix")

    if "roc_data" not in st.session_state or "predictions_store" not in st.session_state:
        st.info(
            "Configure your target and features in **Tab 3 (Predictive Analytics)** first to generate ROC curves."
        )
    else:
        roc_data = st.session_state["roc_data"]
        predictions_store = st.session_state["predictions_store"]
        st.caption(st.session_state.get("target_note", ""))

        r_left, r_right = st.columns([3, 2])

        with r_left:
            fig_roc = go.Figure()
            for model_name, vals in roc_data.items():
                fig_roc.add_trace(
                    go.Scatter(
                        x=vals["fpr"],
                        y=vals["tpr"],
                        mode="lines",
                        name=f"{model_name} (AUC = {vals['auc']:.4f})",
                        line=dict(width=2.5),
                    )
                )
            fig_roc.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Random Chance (AUC = 0.5000)",
                    line=dict(dash="dash", color="gray"),
                )
            )
            fig_roc.update_layout(
                title="Multi-Model ROC Curve Comparison",
                xaxis_title="False Positive Rate (1 - Specificity)",
                yaxis_title="True Positive Rate (Sensitivity / Recall)",
                xaxis=dict(range=[0, 1]),
                yaxis=dict(range=[0, 1.02]),
                legend=dict(x=0.45, y=0.08),
                height=500,
            )
            st.plotly_chart(fig_roc, use_container_width=True)

        with r_right:
            selected_model = st.selectbox(
                "Inspect Model Confusion Matrix", list(predictions_store.keys())
            )
            threshold = st.slider(
                "Decision Probability Threshold",
                min_value=0.05,
                max_value=0.95,
                value=0.50,
                step=0.05,
            )

            y_true = predictions_store[selected_model]["y_test"]
            y_prob = predictions_store[selected_model]["y_prob"]
            y_pred_thresh = (y_prob >= threshold).astype(int)

            cm = confusion_matrix(y_true, y_pred_thresh, labels=[0, 1])
            cm_labels = ["Negative (0)", "Positive (1)"]

            fig_cm = px.imshow(
                cm,
                x=cm_labels,
                y=cm_labels,
                text_auto=True,
                color_continuous_scale="Blues",
                labels=dict(x="Predicted Class", y="Actual Class", color="Count"),
                title=f"Confusion Matrix — {selected_model} (Threshold = {threshold:.2f})",
            )
            st.plotly_chart(fig_cm, use_container_width=True)

            tn, fp, fn, tp = cm.ravel()
            tpr_val = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            fpr_val = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            st.write(
                f"**TPR (Sensitivity):** `{tpr_val:.3f}` | "
                f"**FPR (1 - Specificity):** `{fpr_val:.3f}` | "
                f"**TP:** `{tp}` • **FP:** `{fp}` • **TN:** `{tn}` • **FN:** `{fn}`"
            )
