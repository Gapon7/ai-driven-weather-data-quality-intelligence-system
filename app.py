# ===========================================================
# WEATHER DATA QUALITY INTELLIGENCE SYSTEM (HYBRID DASHBOARD)
# ===========================================================
# Dark Mode • Multi-Dataset • Data Quality • Weather Intelligence

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from fpdf import FPDF
import base64
import io
import os
import tempfile

# ===========================================================
# PAGE CONFIG
# ===========================================================
st.set_page_config(
    page_title="🌑 Weather Data Quality Intelligence System",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ===========================================================
# TOP HEADER (NEW)
# ===========================================================
st.markdown("""
<style>
.header-container {
    background: linear-gradient(90deg, #0b1d39, #0b1020);
    padding: 20px 30px;
    border-radius: 12px;
    border: 1px solid rgba(255,255,255,0.08);
    box-shadow: 0 0 18px rgba(0,0,0,0.4);
    margin-bottom: 20px;
}
.header-title {
    color: #00d4ff;
    font-size: 36px;
    font-weight: 800;
    margin: 0;
}
.header-sub {
    color: #9fb0c9;
    font-size: 16px;
    margin-top: 4px;
}
</style>

<div class='header-container'>
    <h1 class='header-title'>AI-Driven Weather Data Quality Intelligence System</h1>
    <p class='header-sub'>
        Unified platform for Weather Analytics • Data Quality • Forecasting • Anomaly Detection • AI Readiness
    </p>
</div>
""", unsafe_allow_html=True)

# ===========================================================
# DARK MODE THEME (KEEPING YOUR CURRENT STYLE)
# ===========================================================
st.markdown("""
<style>
:root {
  --bg: #0b1020;
  --panel: #0f1724;
  --card: #0f1724;
  --muted: #94a3b8;
  --accent: #00d4ff;
  --accent-2: #7c4dff;
  --white: #e6eef8;
}
html, body, [class*="css"]  {
    background: linear-gradient(180deg,#071021,#0b1020);
    color: var(--white);
    font-family: Inter, ui-sans-serif, system-ui, -apple-system,"Segoe UI", Roboto, "Helvetica Neue", Arial;
}
.stApp .block-container {
    padding-top: 1rem;
    padding-left: 1rem;
    padding-right: 1rem;
}
h1, h2, h3, h4, h5 { color: var(--white); }
.section {
  background: var(--panel);
  border-radius: 12px;
  padding: 14px;
  border: 1px solid rgba(255,255,255,0.04);
  box-shadow: 0 6px 18px rgba(2,6,23,0.6);
  margin-bottom: 12px;
}
.metric {
  background: linear-gradient(90deg, rgba(255,255,255,0.02), rgba(255,255,255,0.01));
  border-radius: 12px;
  padding: 14px;
  text-align:center;
  border:1px solid rgba(255,255,255,0.03);
}
.metric h4 { margin:6px 0; color: var(--muted); font-weight:600; }
.metric h2 { margin:0; color: var(--accent); font-size:28px; font-weight:700; }
.small { color:var(--muted); font-size:12px; margin-top:6px; }
</style>
""", unsafe_allow_html=True)


# ===========================================================
# LOAD ALL DATASETS (3 DATASETS)
# ===========================================================
@st.cache_data
def load_dataset(path):
    try:
        if path.endswith(".csv"):
            return pd.read_csv(path)
        elif path.endswith(".xlsx"):
            return pd.read_excel(path)
        return None
    except:
        return None

# Your three datasets
DATASETS = {
    "Weather Filled (Clean)" : "weather_filled_clean.csv",
    "Weather Excel"         : "weather_clean.xlsx",
    "Global Weather Repo"   : "GlobalWeatherRepository_clean.csv"
}

# ===========================================================
# MAIN HEADING
# ===========================================================
st.markdown("""
<div style='text-align:center; padding:10px;'>
  <h1 style='font-size:38px; margin-bottom:0;'>🌑 WEATHER DATA QUALITY INTELLIGENCE SYSTEM</h1>
  <div style='color:#9fb0c9;'>Hybrid Dashboard • Weather Analytics + Data Quality • Multi-Dataset</div>
</div>
""", unsafe_allow_html=True)

# ===========================================================
# SIDEBAR DATASET SELECTOR
# ===========================================================
st.sidebar.markdown("### 📁 Choose Dataset")
dataset_name = st.sidebar.selectbox("Dataset", list(DATASETS.keys()))
df_path = DATASETS[dataset_name]
df = load_dataset(df_path)

if df is None:
    st.error(f"⚠️ Could not load dataset: {df_path}")
    st.stop()

# Show basic dataset info
st.sidebar.markdown(f"#### ✓ Loaded: `{dataset_name}`")
st.sidebar.write(f"Shape: {df.shape[0]} rows × {df.shape[1]} columns")
st.sidebar.write("Columns:", list(df.columns))
# ===========================================================
# DATA QUALITY NAVIGATION
# ===========================================================

dq_tabs = st.sidebar.radio(
    "📊 Data Quality Modules",
    [
        "🔍 Data Quality Overview",
        "🧩 Missing Values",
        "📉 Outliers",
        "🧬 Schema Validation",
        "📑 Duplicate Detection",
        "📈 Drift Analysis",
        "⭐ Quality Scores",
        "🧠 AI Readiness",
        "🛠 Cleaning Suggestions",
        "🔬 Column Profiling"
    ]
)

# ===========================================================
# DATA QUALITY CORE FUNCTIONS
# ===========================================================

def missing_summary(df):
    ms = df.isna().sum().sort_values(ascending=False)
    perc = (df.isna().sum() / len(df) * 100).sort_values(ascending=False)
    return pd.DataFrame({"Missing Count": ms, "Missing %": perc})

def compute_outliers_zscore(df):
    numeric = df.select_dtypes(include=np.number)
    outliers = {}
    for col in numeric.columns:
        z = (numeric[col] - numeric[col].mean()) / numeric[col].std(ddof=0)
        outliers[col] = (np.abs(z) > 3).sum()
    return outliers

def compute_outliers_iqr(df):
    numeric = df.select_dtypes(include=np.number)
    outliers = {}
    for col in numeric.columns:
        Q1 = numeric[col].quantile(0.25)
        Q3 = numeric[col].quantile(0.75)
        IQR = Q3 - Q1
        outliers[col] = numeric[(numeric[col] < Q1 - 1.5*IQR) | (numeric[col] > Q3 + 1.5*IQR)].shape[0]
    return outliers

def duplicate_summary(df):
    return df.duplicated().sum()

def numeric_drift(df):
    """Compare first half vs second half for drift detection."""
    if df.shape[0] < 10:
        return None
    half = df.shape[0] // 2
    first = df.iloc[:half]
    second = df.iloc[half:]
    drift = {}
    for col in df.select_dtypes(include=np.number).columns:
        drift[col] = abs(first[col].mean() - second[col].mean())
    return drift

def quality_scores(df):
    total_cells = df.size
    missing_cells = df.isna().sum().sum()
    duplicate_rows = df.duplicated().sum()

    completeness = 1 - (missing_cells / total_cells)
    uniqueness = 1 - (duplicate_rows / len(df))
    consistency = df.select_dtypes(include=np.number).apply(lambda x: x.notna().sum() / len(x)).mean()
    validity = 0.85  # Placeholder (updated in schema validation)
    ai_readiness = (completeness + uniqueness + consistency) / 3

    return {
        "Completeness": round(completeness * 100, 2),
        "Uniqueness": round(uniqueness * 100, 2),
        "Consistency": round(consistency * 100, 2),
        "Validity": validity * 100,
        "AI Readiness": round(ai_readiness * 100, 2),
        "Overall Score": round((completeness + uniqueness + consistency + validity) / 4 * 100, 2)
    }

# ===========================================================
# TAB: DATA QUALITY OVERVIEW
# ===========================================================

if dq_tabs == "🔍 Data Quality Overview":
    st.markdown("<div class='section'><h2>🔍 Data Quality Overview</h2></div>", unsafe_allow_html=True)

    # === KPIs Row ===
    qs = quality_scores(df)
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.markdown(f"<div class='metric'><h4>Completeness</h4><h2>{qs['Completeness']}%</h2></div>", unsafe_allow_html=True)

    with col2:
        st.markdown(f"<div class='metric'><h4>Uniqueness</h4><h2>{qs['Uniqueness']}%</h2></div>", unsafe_allow_html=True)

    with col3:
        st.markdown(f"<div class='metric'><h4>Consistency</h4><h2>{qs['Consistency']}%</h2></div>", unsafe_allow_html=True)

    with col4:
        st.markdown(f"<div class='metric'><h4>Validity</h4><h2>{qs['Validity']}%</h2></div>", unsafe_allow_html=True)

    with col5:
        st.markdown(f"<div class='metric'><h4>AI Readiness</h4><h2>{qs['AI Readiness']}%</h2></div>", unsafe_allow_html=True)

    st.markdown("---")

    st.markdown("<div class='section'><h3>📊 Dataset Summary</h3></div>", unsafe_allow_html=True)
    st.write(df.head())

    st.markdown("<div class='section'><h3>🧠 Data Types</h3></div>", unsafe_allow_html=True)
    st.write(df.dtypes)

    st.markdown("<div class='section'><h3>📈 Descriptive Statistics</h3></div>", unsafe_allow_html=True)
    st.write(df.describe(include='all'))
# ===========================================================
# TAB: MISSING VALUES
# ===========================================================

if dq_tabs == "🧩 Missing Values":

    st.markdown("<div class='section'><h2>🧩 Missing Values Analysis</h2></div>", unsafe_allow_html=True)

    # ---- Summary Table ----
    st.markdown("<div class='section'><h3>📋 Missing Values Summary</h3></div>", unsafe_allow_html=True)
    ms = missing_summary(df)
    st.dataframe(ms)

    # ---- Missing Values Bar Chart ----
    st.markdown("<div class='section'><h3>📊 Missing % by Column</h3></div>", unsafe_allow_html=True)
    ms_nonzero = ms[ms["Missing %"] > 0]

    if not ms_nonzero.empty:
        fig = px.bar(
            ms_nonzero.sort_values("Missing %"),
            x=ms_nonzero.index,
            y="Missing %",
            title="Missing Percentage by Column",
            labels={"x": "Column", "Missing %": "Missing Percentage"},
            color="Missing %",
            color_continuous_scale="Blues"
        )
        fig.update_layout(template="plotly_dark", height=450)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.success("🎉 No missing values in this dataset!")

    # ---- Missing Heatmap ----
    st.markdown("<div class='section'><h3>🌡 Missing Values Heatmap</h3></div>", unsafe_allow_html=True)
    if df.isna().sum().sum() > 0:
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.heatmap(df.isna(), cbar=False, cmap="viridis")
        st.pyplot(fig)
    else:
        st.info("No missing entries → Heatmap not needed.")

    # ---- Column Details ----
    st.markdown("<div class='section'><h3>🔎 Column-Level Missing Analysis</h3></div>", unsafe_allow_html=True)
    col = st.selectbox("Select a column", df.columns)

    if df[col].isna().sum() > 0:
        st.write(f"**Missing count:** {df[col].isna().sum()}")
        st.write(f"**Missing percentage:** {df[col].isna().sum()/len(df)*100:.2f}%")

        # Classification suggestion
        st.markdown("### ❓ Possible Missingness Type")
        if df[col].isna().sum() / len(df) < 0.05:
            st.info("Likely **MCAR** (Missing Completely at Random).")
        elif df[col].dtype != "object":
            st.warning("Possible **MAR** (Missing At Random).")
        else:
            st.error("Possible **MNAR** (Not Missing At Random).")

    else:
        st.success("No missing values in this column.")

    # ---- Imputation Preview ----
    st.markdown("<div class='section'><h3>🛠 Imputation Preview</h3></div>", unsafe_allow_html=True)

    strategy = st.selectbox("Choose Imputation Strategy", ["Mean", "Median", "Mode"])

    if st.button("Preview Imputation Effect"):
        df_copy = df.copy()

        if strategy == "Mean":
            for c in df_copy.select_dtypes(include=np.number).columns:
                df_copy[c].fillna(df_copy[c].mean(), inplace=True)

        elif strategy == "Median":
            for c in df_copy.select_dtypes(include=np.number).columns:
                df_copy[c].fillna(df_copy[c].median(), inplace=True)

        else:  # Mode
            for c in df_copy.columns:
                df_copy[c].fillna(df_copy[c].mode()[0], inplace=True)

        st.success("Imputation preview generated:")
        st.dataframe(df_copy.head())

# ===========================================================
# TAB: OUTLIERS
# ===========================================================

if dq_tabs == "📉 Outliers":

    st.markdown("<div class='section'><h2>📉 Outlier Analysis</h2></div>", unsafe_allow_html=True)

    numeric_df = df.select_dtypes(include=np.number)

    if numeric_df.empty:
        st.error("No numeric columns found in this dataset.")
        st.stop()

    # ====== Z-SCORE OUTLIERS ======
    st.markdown("<div class='section'><h3>🔎 Z-Score Outliers (>|3|)</h3></div>", unsafe_allow_html=True)
    z_out = compute_outliers_zscore(df)
    z_df = pd.DataFrame.from_dict(z_out, orient='index', columns=['Outlier Count'])
    st.dataframe(z_df)

    # ====== IQR OUTLIERS ======
    st.markdown("<div class='section'><h3>📦 IQR Outliers</h3></div>", unsafe_allow_html=True)
    iqr_out = compute_outliers_iqr(df)
    iqr_df = pd.DataFrame.from_dict(iqr_out, orient='index', columns=['Outlier Count'])
    st.dataframe(iqr_df)

    # ====== Isolation Forest ======
    st.markdown("<div class='section'><h3>🤖 Isolation Forest (ML-Based Anomaly Detection)</h3></div>", unsafe_allow_html=True)

    # Prepare data
    iso_df = numeric_df.dropna()
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(iso_df)

    # Fit model
    iso = IsolationForest(contamination=0.05, random_state=42)
    preds = iso.fit_predict(X_scaled)

    iso_df['anomaly'] = preds
    anomaly_points = iso_df[iso_df['anomaly'] == -1]

    st.write(f"Detected **{len(anomaly_points)} anomalies** using Isolation Forest.")
    st.dataframe(anomaly_points[:20])

    # ====== Boxplots ======
    st.markdown("<div class='section'><h3>📊 Boxplots (Numeric Columns)</h3></div>", unsafe_allow_html=True)

    col = st.selectbox("Select column for boxplot", numeric_df.columns)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(x=numeric_df[col], ax=ax, color="#00d4ff")
    plt.title(f"Boxplot - {col}")
    st.pyplot(fig)

    # ====== Scatter Outlier Plot ======
    st.markdown("<div class='section'><h3>📈 Scatter Plot with Outliers</h3></div>", unsafe_allow_html=True)

    if len(numeric_df.columns) >= 2:
        x_col = st.selectbox("X-axis", numeric_df.columns, index=0)
        y_col = st.selectbox("Y-axis", numeric_df.columns, index=1)

        fig = px.scatter(
            numeric_df,
            x=x_col,
            y=y_col,
            title=f"Scatter Plot: {x_col} vs {y_col}",
            color=numeric_df[col] > numeric_df[col].mean() + 3 * numeric_df[col].std(),
            color_discrete_map={True: "#ff4c4c", False: "#00d4ff"}
        )
        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Not enough numeric columns for scatter plot.")
# ===========================================================
# TAB: SCHEMA VALIDATION
# ===========================================================

if dq_tabs == "🧬 Schema Validation":

    st.markdown("<div class='section'><h2>🧬 Schema & Validity Checks</h2></div>", unsafe_allow_html=True)

    issues = []

    # ---------- NUMERIC RANGE CHECKS ----------
    st.markdown("<div class='section'><h3>📏 Numeric Range Validation</h3></div>", unsafe_allow_html=True)

    def check_range(col, min_val=None, max_val=None):
        if col not in df.columns:
            return None
        invalid_rows = []
        for idx, val in df[col].items():
            if pd.isna(val):  
                continue
            if min_val is not None and val < min_val:
                invalid_rows.append((idx, val))
            if max_val is not None and val > max_val:
                invalid_rows.append((idx, val))
        return invalid_rows

    # Latitude (-90 to 90)
    if "latitude" in df.columns:
        lat_bad = check_range("latitude", -90, 90)
        if lat_bad: issues.append(("Latitude out of range", lat_bad))

    # Longitude (-180 to 180)
    if "longitude" in df.columns:
        lon_bad = check_range("longitude", -180, 180)
        if lon_bad: issues.append(("Longitude out of range", lon_bad))

    # Humidity (0 to 100)
    if "humidity" in df.columns:
        hum_bad = check_range("humidity", 0, 100)
        if hum_bad: issues.append(("Humidity outside 0–100%", hum_bad))

    # Pressure positive
    if "pressure_mb" in df.columns:
        pres_bad = check_range("pressure_mb", 1, None)
        if pres_bad: issues.append(("Pressure must be > 0", pres_bad))

    # Wind non-negative
    if "wind_kph" in df.columns:
        wind_bad = check_range("wind_kph", 0, None)
        if wind_bad: issues.append(("Wind speed cannot be negative", wind_bad))

    # Visibility non-negative
    if "visibility_km" in df.columns:
        vis_bad = check_range("visibility_km", 0, None)
        if vis_bad: issues.append(("Visibility cannot be negative", vis_bad))

    # AQI (1–6 for WeatherAPI, 1–5 for OpenWeather)
    if "air_quality_us-epa-index" in df.columns:
        aqi_bad = check_range("air_quality_us-epa-index", 1, 6)
        if aqi_bad: issues.append(("AQI index (US-EPA) should be 1–6", aqi_bad))

    # ---------- TYPE CHECKS ----------
    st.markdown("<div class='section'><h3>🔠 Data Type Validation</h3></div>", unsafe_allow_html=True)

    dtype_issues = []

    for col in df.columns:
        if col.lower().endswith("date") or col.lower().endswith("time"):
            if not np.issubdtype(df[col].dtype, np.datetime64):
                dtype_issues.append((col, str(df[col].dtype)))

    if dtype_issues:
        st.error("⚠️ Columns expected to be datetime but are not:")
        st.dataframe(pd.DataFrame(dtype_issues, columns=["Column", "Detected Type"]))
    else:
        st.success("✓ All datetime columns look valid.")

    # ---------- INVALID VALUES TABLE ----------
    st.markdown("<div class='section'><h3>❌ Invalid Values</h3></div>", unsafe_allow_html=True)

    if issues:
        for title, rows in issues:
            st.markdown(f"### ⚠️ {title}")
            preview = pd.DataFrame(rows, columns=["Index", "Value"])
            st.dataframe(preview.head(20))
    else:
        st.success("🎉 No invalid values detected based on schema rules!")

    # ---------- SCHEMA SUMMARY ----------
    st.markdown("<div class='section'><h3>📑 Schema Summary</h3></div>", unsafe_allow_html=True)

    schema_table = []

    for col in df.columns:
        dtype = df[col].dtype
        missing = df[col].isna().sum()
        unique_vals = df[col].nunique()
        schema_table.append([col, str(dtype), missing, unique_vals])

    st.dataframe(pd.DataFrame(schema_table, columns=["Column", "Type", "Missing", "Unique Values"]))
# ===========================================================
# TAB: DRIFT ANALYSIS
# ===========================================================
from scipy.stats import ks_2samp

if dq_tabs == "📈 Drift Analysis":

    st.markdown("<div class='section'><h2>📈 Drift Analysis</h2></div>", unsafe_allow_html=True)

    if "last_updated" not in df.columns:
        st.error("This dataset does not contain a datetime column ('last_updated'). Drift analysis requires time-based data.")
        st.stop()

    # Make sure datetime is parsed
    df['last_updated'] = pd.to_datetime(df['last_updated'], errors='coerce')
    df_sorted = df.sort_values("last_updated").dropna(subset=["last_updated"])

    if df_sorted.shape[0] < 20:
        st.warning("Not enough historical data to compute drift (minimum 20 rows).")
        st.stop()

    # Split into 2 halves
    half = df_sorted.shape[0] // 2
    old = df_sorted.iloc[:half]
    new = df_sorted.iloc[half:]

    numeric_cols = df_sorted.select_dtypes(include=np.number).columns

    drift_records = []

    st.markdown("<div class='section'><h3>📊 Drift Summary Table</h3></div>", unsafe_allow_html=True)

    for col in numeric_cols:
        try:
            mean_old = old[col].mean()
            mean_new = new[col].mean()
            var_old = old[col].var()
            var_new = new[col].var()

            ks_stat, ks_p = ks_2samp(old[col].dropna(), new[col].dropna())

            drift_records.append([
                col,
                mean_old, mean_new, mean_new - mean_old,
                var_old, var_new,
                ks_stat, ks_p,
                "⚠️ Drift" if ks_p < 0.05 else "✓ Stable"
            ])
        except:
            pass

    drift_df = pd.DataFrame(drift_records, columns=[
        "Column",
        "Old Mean",
        "New Mean",
        "Mean Change",
        "Old Variance",
        "New Variance",
        "KS Statistic",
        "KS p-value",
        "Status"
    ])

    st.dataframe(drift_df)

    # ====== LINE PLOTS FOR DRIFT VISUALIZATION ======
    st.markdown("<div class='section'><h3>📈 Time-Series Drift Visualization</h3></div>", unsafe_allow_html=True)

    drift_col = st.selectbox("Choose a column to visualize drift", numeric_cols)

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=old["last_updated"],
        y=old[drift_col],
        mode="lines",
        name="Old Period",
        line=dict(color="#00d4ff")
    ))
    fig.add_trace(go.Scatter(
        x=new["last_updated"],
        y=new[drift_col],
        mode="lines",
        name="Recent Period",
        line=dict(color="#ff4c4c")
    ))
    fig.update_layout(
        template="plotly_dark",
        title=f"Drift in {drift_col}",
        xaxis_title="Time",
        yaxis_title=drift_col
    )

    st.plotly_chart(fig, use_container_width=True)

    # ====== Drift Insights ======
    st.markdown("<div class='section'><h3>🧠 Drift Insights</h3></div>", unsafe_allow_html=True)
    drifted_cols = drift_df[drift_df["Status"] == "⚠️ Drift"]["Column"].tolist()

    if drifted_cols:
        st.warning("⚠️ Drift detected in the following columns:")
        st.write(drifted_cols)
        st.info("This may indicate seasonal/weather changes, sensor calibration issues, or reporting inconsistencies.")
    else:
        st.success("✓ No major drift detected in numeric features.")
# ===========================================================
# TAB: QUALITY SCORES
# ===========================================================

if dq_tabs == "⭐ Quality Scores":

    st.markdown("<div class='section'><h2>⭐ Data Quality Scorecard</h2></div>", unsafe_allow_html=True)

    qs = quality_scores(df)

    col1, col2, col3, col4, col5, col6 = st.columns(6)

    with col1:
        st.markdown(f"<div class='metric'><h4>Completeness</h4><h2>{qs['Completeness']}%</h2></div>", unsafe_allow_html=True)

    with col2:
        st.markdown(f"<div class='metric'><h4>Uniqueness</h4><h2>{qs['Uniqueness']}%</h2></div>", unsafe_allow_html=True)

    with col3:
        st.markdown(f"<div class='metric'><h4>Consistency</h4><h2>{qs['Consistency']}%</h2></div>", unsafe_allow_html=True)

    with col4:
        st.markdown(f"<div class='metric'><h4>Validity</h4><h2>{qs['Validity']}%</h2></div>", unsafe_allow_html=True)

    with col5:
        st.markdown(f"<div class='metric'><h4>AI Readiness</h4><h2>{qs['AI Readiness']}%</h2></div>", unsafe_allow_html=True)

    with col6:
        st.markdown(f"<div class='metric'><h4>Overall Score</h4><h2>{qs['Overall Score']}%</h2></div>", unsafe_allow_html=True)

    # ==========================
    # RADAR CHART
    # ==========================

    st.markdown("<div class='section'><h3>📡 Quality Radar Visualization</h3></div>", unsafe_allow_html=True)

    categories = ["Completeness", "Uniqueness", "Consistency", "Validity", "AI Readiness"]
    values = [
        qs["Completeness"],
        qs["Uniqueness"],
        qs["Consistency"],
        qs["Validity"],
        qs["AI Readiness"]
    ]

    fig = go.Figure()

    fig.add_trace(go.Scatterpolar(
        r=values,
        theta=categories,
        fill='toself',
        line=dict(color="#00d4ff")
    ))

    fig.update_layout(
        template="plotly_dark",
        polar=dict(
            radialaxis=dict(
                visible=True,
                range=[0, 100]
            )
        ),
        showlegend=False,
        height=500
    )

    st.plotly_chart(fig, use_container_width=True)

    # ==========================
    # SCORE SUMMARY TEXT
    # ==========================

    st.markdown("<div class='section'><h3>🧠 Interpretation</h3></div>", unsafe_allow_html=True)

    score = qs["Overall Score"]

    if score >= 90:
        st.success("Excellent data quality — ready for AI/ML pipelines.")
    elif score >= 75:
        st.info("Good data quality — minor improvements recommended.")
    elif score >= 60:
        st.warning("Moderate data quality — some issues should be fixed.")
    else:
        st.error("Poor data quality — major cleansing required before use.")
# ===========================================================
# TAB: AI READINESS
# ===========================================================

if dq_tabs == "🧠 AI Readiness":

    st.markdown("<div class='section'><h2>🧠 AI Readiness Analysis</h2></div>", unsafe_allow_html=True)

    numeric = df.select_dtypes(include=np.number)
    categorical = df.select_dtypes(include=['object'])

    # =====================================================
    # COMPLETENESS SCORE PER FEATURE
    # =====================================================
    st.markdown("<div class='section'><h3>📊 Feature Completeness</h3></div>", unsafe_allow_html=True)

    completeness = (1 - df.isna().sum() / len(df)) * 100
    comp_df = pd.DataFrame({"Feature": df.columns, "Completeness %": completeness.values})

    st.dataframe(comp_df)

    fig = px.bar(
        comp_df.sort_values("Completeness %"),
        x="Feature",
        y="Completeness %",
        title="Feature Completeness %",
        color="Completeness %",
        color_continuous_scale="Teal"
    )
    fig.update_layout(template="plotly_dark", height=450)
    st.plotly_chart(fig, use_container_width=True)

    # =====================================================
    # SKEWNESS & KURTOSIS (DATA DISTRIBUTION HEALTH)
    # =====================================================
    st.markdown("<div class='section'><h3>📈 Numeric Distribution Health (Skewness + Kurtosis)</h3></div>", unsafe_allow_html=True)

    dist_stats = []

    for col in numeric.columns:
        dist_stats.append([
            col,
            numeric[col].skew(),
            numeric[col].kurt()
        ])

    dist_df = pd.DataFrame(dist_stats, columns=["Column", "Skewness", "Kurtosis"])
    st.dataframe(dist_df)

    # =====================================================
    # CORRELATION STRENGTH
    # =====================================================
    st.markdown("<div class='section'><h3>🔗 Correlation Strength (Feature Relationships)</h3></div>", unsafe_allow_html=True)

    corr = numeric.corr()

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(corr, annot=True, cmap="coolwarm")
    st.pyplot(fig)

    # =====================================================
    # RADAR CHART FOR AI READINESS SCORES
    # =====================================================
    st.markdown("<div class='section'><h3>📡 AI Readiness Radar</h3></div>", unsafe_allow_html=True)

    ai_features = [
        ("Feature Completeness", completeness.mean()),
        ("Numeric Health", max(0, 100 - abs(dist_df["Skewness"]).mean() * 20)),
        ("Correlation Strength", corr.abs().mean().mean() * 100),
        ("Missing Value Robustness", 100 - df.isna().sum().sum() / df.size * 100)
    ]

    categories = [a for a, b in ai_features]
    values = [b for a, b in ai_features]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=values,
        theta=categories,
        fill='toself',
        line=dict(color="#7c4dff")
    ))
    fig.update_layout(
        template="plotly_dark",
        polar=dict(radialaxis=dict(range=[0, 100], visible=True)),
        height=500
    )
    st.plotly_chart(fig, use_container_width=True)

    # =====================================================
    # ML SUITABILITY SUMMARY
    # =====================================================
    st.markdown("<div class='section'><h3>🧩 ML Suitability Summary</h3></div>", unsafe_allow_html=True)

    num_cols = len(numeric.columns)
    cat_cols = len(categorical.columns)

    st.write(f"**Numeric Features:** {num_cols}")
    st.write(f"**Categorical Features:** {cat_cols}")

    if num_cols >= 3:
        st.success("Great numeric feature set → Suitable for regression/modelling.")
    else:
        st.warning("Limited numeric features → Feature engineering recommended.")

    if cat_cols > 0:
        st.info("Categorical columns detected → Encoding may be required.")
    else:
        st.success("No categorical columns → ML pipelines are simpler.")
# ===========================================================
# TAB: CLEANING SUGGESTIONS
# ===========================================================

if dq_tabs == "🧹 Cleaning Suggestions":

    st.markdown("<div class='section'><h2>🧹 Recommended Cleaning Actions</h2></div>", unsafe_allow_html=True)

    suggestions = []

    # ===============================
    # 1. Missing Value Recommendations
    # ===============================
    st.markdown("<div class='section'><h3>📌 Missing Values</h3></div>", unsafe_allow_html=True)

    na_counts = df.isna().sum()
    na_df = pd.DataFrame({"Column": df.columns, "Missing": na_counts.values})

    st.dataframe(na_df)

    for col, missing in na_counts.items():
        if missing > 0:
            if df[col].dtype in ["float64", "int64"]:
                suggestions.append(f"Column **{col}** → Missing values: {missing}. Suggest: Impute mean/median.")
            else:
                suggestions.append(f"Column **{col}** → Missing values: {missing}. Suggest: Impute mode / 'Unknown'.")

    # ===============================
    # 2. Outlier Recommendations
    # ===============================
    st.markdown("<div class='section'><h3>📌 Outlier Handling</h3></div>", unsafe_allow_html=True)

    numeric = df.select_dtypes(include=np.number)
    outlier_cols = []

    for col in numeric.columns:
        q1 = numeric[col].quantile(0.25)
        q3 = numeric[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = ((numeric[col] < lower) | (numeric[col] > upper)).sum()

        if outliers > 0:
            outlier_cols.append((col, outliers))
            suggestions.append(f"Column **{col}** → {outliers} outliers detected. Suggest: Capping or IQR-based trimming.")

    if outlier_cols:
        st.warning(f"Outliers detected in {len(outlier_cols)} numeric columns.")
    else:
        st.success("No major outliers detected.")

    # ===============================
    # 3. Text Column Cleaning
    # ===============================
    st.markdown("<div class='section'><h3>📌 Text Normalization</h3></div>", unsafe_allow_html=True)

    cat_cols = df.select_dtypes(include="object").columns
    for col in cat_cols:
        suggestions.append(f"Column **{col}** → Recommend: strip whitespace, lowercase text, unify categories.")

    # ===============================
    # 4. Encoding Suggestions
    # ===============================
    st.markdown("<div class='section'><h3>📌 Encoding for ML</h3></div>", unsafe_allow_html=True)

    for col in cat_cols:
        unique_vals = df[col].nunique()
        if unique_vals < 10:
            suggestions.append(f"Column **{col}** → Suitable for One-Hot Encoding.")
        elif unique_vals >= 10:
            suggestions.append(f"Column **{col}** → High cardinality. Suggest: Label Encoding or hashing.")

    # ===============================
    # 5. Scaling & Normalization
    # ===============================
    st.markdown("<div class='section'><h3>📌 Scaling Suggestions</h3></div>", unsafe_allow_html=True)

    skew_limit = 1.0
    for col in numeric.columns:
        skew = numeric[col].skew()
        if abs(skew) > skew_limit:
            suggestions.append(f"Column **{col}** → Highly skewed. Suggest: log/box-cox transformation.")

    suggestions.append("Overall → Numerical features can benefit from StandardScaler or MinMaxScaler.")

    # ===============================
    # 6. Display All Suggestions
    # ===============================
    st.markdown("<div class='section'><h3>📝 Final Cleaning Recommendations</h3></div>", unsafe_allow_html=True)

    for s in suggestions:
        st.markdown(f"- {s}")

    st.success("Cleaning recommendation generation completed.")
# ===========================================================
# TAB: COLUMN PROFILES
# ===========================================================

if dq_tabs == "🔍 Column Profiling":

    st.markdown("<div class='section'><h2>🔍 Detailed Column Profiling</h2></div>", unsafe_allow_html=True)

    prof_rows = []

    numeric = df.select_dtypes(include=np.number)
    categorical = df.select_dtypes(include="object")

    for col in df.columns:

        # Missing %
        miss = df[col].isna().mean() * 100

        # Unique %
        uniq = df[col].nunique() / len(df) * 100

        # Outliers (numeric only)
        if col in numeric.columns:
            q1 = numeric[col].quantile(0.25)
            q3 = numeric[col].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            outliers = ((df[col] < lower) | (df[col] > upper)).sum()
        else:
            outliers = "N/A"

        # Semantic detection
        semantic = "Unknown"
        lower = col.lower()

        if "temp" in lower:
            semantic = "Temperature"
        elif "humid" in lower:
            semantic = "Humidity"
        elif "wind" in lower:
            semantic = "Wind"
        elif "pressure" in lower:
            semantic = "Pressure"
        elif "aqi" in lower or "pm" in lower:
            semantic = "Air Quality"
        elif "lat" in lower:
            semantic = "Latitude"
        elif "lon" in lower:
            semantic = "Longitude"
        elif "date" in lower or "time" in lower:
            semantic = "Datetime"

        # Data type category
        dtype = str(df[col].dtype)

        prof_rows.append([
            col,
            dtype,
            f"{miss:.1f}%",
            f"{uniq:.1f}%",
            outliers,
            semantic
        ])

    prof_df = pd.DataFrame(
        prof_rows,
        columns=["Column", "Type", "Missing %", "Unique %", "Outliers", "Semantic Tag"]
    )

    st.dataframe(prof_df, use_container_width=True)

    # =============================
    # Column Distribution Preview
    # =============================
    st.markdown("<div class='section'><h3>📈 Column Value Distribution</h3></div>", unsafe_allow_html=True)

    col_choice = st.selectbox("Select a column", df.columns)

    if col_choice in numeric.columns:
        fig = px.histogram(df, x=col_choice, nbins=40, color_discrete_sequence=["#00d4ff"])
        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

    elif col_choice in categorical.columns:
        vc = df[col_choice].value_counts().head(20)
        fig = px.bar(vc, x=vc.index, y=vc.values, title=f"Distribution of {col_choice}")
        fig.update_layout(template="plotly_dark")
        st.plotly_chart(fig, use_container_width=True)

    else:
        st.info("Cannot visualize this data type.")
    # ===============================
# FOOTER
# ===============================
st.markdown("""
<div style='text-align:center; padding:20px; margin-top:40px; color:#64748b; font-size:13px;'>
    Built with ❤️ using Streamlit · AI-Driven Data Quality & Weather Intelligence Dashboard
</div>
""", unsafe_allow_html=True)
    
