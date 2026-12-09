from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="Domestic Trade Statistics Dashboard",
    page_icon="📦",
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
    _ = mtime  # Busts cache when file is updated
    path = Path(file_path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    return df


@st.cache_data(show_spinner="Reading uploaded file...")
def load_uploaded(file_bytes: bytes, file_name: str) -> pd.DataFrame:
    import io

    buffer = io.BytesIO(file_bytes)
    if file_name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(buffer)
    return pd.read_csv(buffer)


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned.columns = [str(col).strip() for col in cleaned.columns]
    # Attempt to parse date/year columns if present
    for col in cleaned.columns:
        lower = col.lower()
        if any(k in lower for k in ("date", "period", "month")):
            try:
                parsed = pd.to_datetime(cleaned[col], errors="coerce")
                if parsed.notna().mean() > 0.7:
                    cleaned[col] = parsed
            except Exception:
                pass
    return cleaned


st.title("Domestic Trade Statistics")
st.caption("Interactive exploration dashboard for **Domestic_Trade_Statistics**")

with st.sidebar:
    st.header("Data Source")
    uploaded_file = st.file_uploader(
        "Upload Domestic_Trade_Statistics (CSV or Excel)",
        type=["csv", "xlsx", "xls"],
        help="Optional if Domestic_Trade_Statistics is already in the repository.",
    )

df: pd.DataFrame | None = None
source_label = ""

if uploaded_file is not None:
    df = load_uploaded(uploaded_file.getvalue(), uploaded_file.name)
    source_label = f"Uploaded file: `{uploaded_file.name}`"
else:
    for candidate in DATA_CANDIDATES:
        if candidate.exists():
            df = load_file(str(candidate), candidate.stat().st_mtime)
            source_label = f"Repository file: `{candidate}`"
            break

if df is None or df.empty:
    st.info(
        "No **Domestic_Trade_Statistics** file found in the repository yet. "
        "Add `Domestic_Trade_Statistics.csv` to a `data/` folder in your repo, or upload a file using the sidebar."
    )
    st.stop()

df = normalize_columns(df)
st.success(f"Loaded **{len(df):,}** rows and **{len(df.columns)}** columns ({source_label}).")

numeric_cols = df.select_dtypes(include="number").columns.tolist()
categorical_cols = [
    c for c in df.columns if c not in numeric_cols and df[c].nunique(dropna=True) <= 200
]

# Sidebar filters
with st.sidebar:
    st.header("Filters")
    filtered_df = df.copy()

    for col in categorical_cols[:4]:
        options = sorted(filtered_df[col].dropna().astype(str).unique().tolist())
        if 1 < len(options) <= 100:
            selected = st.multiselect(f"Filter by {col}", options=options, default=[])
            if selected:
                filtered_df = filtered_df[filtered_df[col].astype(str).isin(selected)]

st.divider()

# Top-level metrics
m1, m2, m3 = st.columns(3)
m1.metric("Filtered Rows", f"{len(filtered_df):,}")
m2.metric("Columns", f"{len(filtered_df.columns)}")
if numeric_cols:
    primary_metric = numeric_cols[0]
    m3.metric(f"Total {primary_metric}", f"{filtered_df[primary_metric].sum():,.2f}")
else:
    m3.metric("Numeric Columns", "0")

# Visualizations
if numeric_cols and categorical_cols:
    st.subheader("Visual Analysis")
    c1, c2 = st.columns(2)

    with c1:
        cat_col = st.selectbox("Category / Dimension", options=categorical_cols, index=0)
    with c2:
        num_col = st.selectbox("Numeric Metric", options=numeric_cols, index=0)

    agg_df = (
        filtered_df.groupby(cat_col, dropna=False)[num_col]
        .sum(numeric_only=True)
        .reset_index()
        .sort_values(num_col, ascending=False)
        .head(20)
    )
    fig = px.bar(
        agg_df,
        x=cat_col,
        y=num_col,
        title=f"Top 20 {cat_col} by {num_col}",
    )
    st.plotly_chart(fig, use_container_width=True)

# Data preview & download
st.subheader("Data Preview")
st.dataframe(filtered_df, use_container_width=True, height=400)

csv_bytes = filtered_df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download Filtered Data as CSV",
    data=csv_bytes,
    file_name="Domestic_Trade_Statistics_filtered.csv",
    mime="text/csv",
)
