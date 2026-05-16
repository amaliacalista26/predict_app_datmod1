import streamlit as st
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
import joblib
import os

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Prediksi Kerugian Bencana Alam",
    page_icon="🌍",
    layout="centered"
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Sans:wght@300;400;500;600&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }

    .main { background-color: #F7F5F0; }

    .hero {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        border-radius: 16px;
        padding: 40px 36px 32px;
        margin-bottom: 32px;
        color: white;
    }
    .hero h1 {
        font-family: 'DM Serif Display', serif;
        font-size: 2.2rem;
        margin: 0 0 8px 0;
        line-height: 1.2;
        letter-spacing: -0.5px;
    }
    .hero p {
        font-size: 1rem;
        opacity: 0.75;
        margin: 0;
        font-weight: 300;
    }

    .section-label {
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 2px;
        text-transform: uppercase;
        color: #888;
        margin-bottom: 12px;
        margin-top: 28px;
    }

    .result-box {
        background: linear-gradient(135deg, #0f3460, #1a1a2e);
        border-radius: 16px;
        padding: 36px;
        color: white;
        text-align: center;
        margin-top: 28px;
    }
    .result-box .label {
        font-size: 0.75rem;
        letter-spacing: 2px;
        text-transform: uppercase;
        opacity: 0.6;
        margin-bottom: 8px;
    }
    .result-box .value {
        font-family: 'DM Serif Display', serif;
        font-size: 3rem;
        font-weight: 400;
        margin: 0;
        line-height: 1;
    }
    .result-box .unit {
        font-size: 0.9rem;
        opacity: 0.5;
        margin-top: 6px;
    }
    .result-box .category {
        display: inline-block;
        margin-top: 20px;
        padding: 6px 20px;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 600;
        letter-spacing: 0.5px;
    }
    .cat-low    { background: rgba(46, 204, 113, 0.2); color: #2ecc71; border: 1px solid rgba(46,204,113,0.4); }
    .cat-medium { background: rgba(243, 156, 18, 0.2); color: #f39c12; border: 1px solid rgba(243,156,18,0.4); }
    .cat-high   { background: rgba(231, 76, 60, 0.2);  color: #e74c3c; border: 1px solid rgba(231,76,60,0.4); }

    .stSelectbox label, .stNumberInput label, .stSlider label {
        font-size: 0.85rem !important;
        font-weight: 500 !important;
        color: #333 !important;
    }

    div[data-testid="stForm"] {
        background: white;
        border-radius: 16px;
        padding: 28px;
        box-shadow: 0 2px 20px rgba(0,0,0,0.06);
    }

    .stButton > button {
        width: 100%;
        background: linear-gradient(135deg, #0f3460, #1a1a2e) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 14px !important;
        font-size: 1rem !important;
        font-weight: 600 !important;
        font-family: 'DM Sans', sans-serif !important;
        letter-spacing: 0.3px !important;
        margin-top: 12px !important;
        transition: opacity 0.2s !important;
    }
    .stButton > button:hover { opacity: 0.85 !important; }

    .info-card {
        background: white;
        border-radius: 12px;
        padding: 20px 22px;
        margin-top: 20px;
        border-left: 4px solid #0f3460;
        box-shadow: 0 2px 12px rgba(0,0,0,0.05);
    }
    .info-card h4 { margin: 0 0 8px; font-size: 0.9rem; color: #0f3460; }
    .info-card p  { margin: 0; font-size: 0.83rem; color: #555; line-height: 1.5; }

    .disclaimer {
        font-size: 0.75rem;
        color: #999;
        text-align: center;
        margin-top: 40px;
        padding-top: 20px;
        border-top: 1px solid #e8e4dc;
    }
</style>
""", unsafe_allow_html=True)

# ── Disaster types dari dataset ──────────────────────────────────────────────
DISASTER_TYPES = [
    "Animal accident", "Drought", "Earthquake", "Epidemic",
    "Extreme temperature", "Flood", "Fog", "Glacial lake outburst",
    "Impact", "Insect infestation", "Landslide", "Mass movement (dry)",
    "Storm", "Volcanic activity", "Wildfire"
]

CONTINENTS = ["Africa", "Americas", "Asia", "Europe", "Oceania"]

# ── Train & cache model ──────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_and_train():
    try:
        df_raw = pd.read_csv("PureDataset1970_2021.csv")
    except FileNotFoundError:
        return None, None, None, None, None

    df = df_raw.copy()

    # Drop irrelevant columns
    drop_cols = ['Dis No','Seq','Glide','Event Name','Location',
                 'Admin1 Code','Admin2 Code','Geo Locations','Local Time']
    df = df.drop(columns=drop_cols, errors='ignore')

    # Keep rows with target
    df = df.dropna(subset=["Total Damages ('000 US$)"])

    # Convert lat/lon
    df['Latitude']  = pd.to_numeric(df['Latitude'],  errors='coerce')
    df['Longitude'] = pd.to_numeric(df['Longitude'], errors='coerce')

    # Feature engineering
    df['Disaster Duration'] = df['End Year'] - df['Start Year']

    # Fill missing values
    num_cols = df.select_dtypes(include=['int64','float64']).columns
    for c in num_cols:
        df[c] = df[c].fillna(df[c].median())
    cat_cols = df.select_dtypes(include='object').columns
    for c in cat_cols:
        df[c] = df[c].fillna(df[c].mode()[0] if not df[c].mode().empty else 'Unknown')

    # Save raw disaster type categories BEFORE encoding
    disaster_type_categories = sorted(df['Disaster Type'].unique().tolist()) if 'Disaster Type' in df.columns else DISASTER_TYPES

    # Label encode
    le_dict = {}
    for c in df.select_dtypes(include='object').columns:
        le = LabelEncoder()
        df[c] = le.fit_transform(df[c])
        le_dict[c] = le

    # Split X, y
    X = df.drop("Total Damages ('000 US$)", axis=1)
    y = df["Total Damages ('000 US$)"]
    col_names = X.columns.tolist()

    # Scale
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    X_df = pd.DataFrame(X_scaled, columns=col_names)

    X_train, X_test, y_train, y_test = train_test_split(X_df, y, test_size=0.2, random_state=42)

    # Feature importance
    rf_tmp = RandomForestRegressor(n_estimators=100, random_state=42)
    rf_tmp.fit(X_train, y_train)
    fi = pd.Series(rf_tmp.feature_importances_, index=col_names).sort_values(ascending=False)
    top_5 = fi.head(5).index.tolist()

    # One-hot encode Disaster Type
    df_encoded = pd.get_dummies(df, columns=['Disaster Type'], drop_first=True)
    encoded_feat = [c for c in df_encoded.columns if c.startswith('Disaster Type_')]

    X_final = df_encoded[top_5 + encoded_feat]
    y_final = df["Total Damages ('000 US$)"].fillna(0)

    X_tr, X_te, y_tr, y_te = train_test_split(X_final, y_final, test_size=0.2, random_state=42)
    y_tr_log = np.log1p(y_tr)

    # Tuned RF
    best_rf = RandomForestRegressor(
        max_depth=10, min_samples_leaf=5,
        min_samples_split=10, n_estimators=200, random_state=42
    )
    best_rf.fit(X_tr, y_tr_log)

    # Scale for final input use
    final_scaler = MinMaxScaler()
    final_scaler.fit(df[top_5])

    return best_rf, top_5, encoded_feat, final_scaler, le_dict, disaster_type_categories

# ── Hero ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
    <h1>Prediksi Kerugian Ekonomi Bencana Alam</h1>
    <p>Masukkan karakteristik bencana untuk memperkirakan total kerugian ekonomi yang ditimbulkan.</p>
</div>
""", unsafe_allow_html=True)

# ── Load model ────────────────────────────────────────────────────────────────
with st.spinner("Memuat dan melatih model prediksi..."):
    result = load_and_train()

if result[0] is None:
    st.error("File **PureDataset1970_2021.csv** tidak ditemukan. Pastikan file dataset ada di folder yang sama dengan app.py.")
    st.stop()

model, top_5_features, encoded_features, final_scaler, le_dict, disaster_categories = result

# ── Input Form ───────────────────────────────────────────────────────────────
st.markdown('<div class="section-label">Data Bencana</div>', unsafe_allow_html=True)

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        disaster_type = st.selectbox(
            "Jenis Bencana",
            options=disaster_categories,
            help="Pilih jenis bencana yang terjadi"
        )
        total_deaths = st.number_input(
            "Total Korban Jiwa",
            min_value=0, max_value=500000,
            value=100, step=10,
            help="Jumlah total korban meninggal"
        )
        no_injured = st.number_input(
            "Jumlah Luka-Luka",
            min_value=0, max_value=1000000,
            value=500, step=50,
            help="Jumlah korban yang mengalami luka-luka"
        )

    with col2:
        no_affected = st.number_input(
            "Jumlah Terdampak",
            min_value=0, max_value=50000000,
            value=10000, step=1000,
            help="Jumlah orang yang terdampak bencana"
        )
        no_homeless = st.number_input(
            "Jumlah Kehilangan Tempat Tinggal",
            min_value=0, max_value=10000000,
            value=1000, step=100,
            help="Jumlah orang yang kehilangan tempat tinggal"
        )
        dis_mag_value = st.number_input(
            "Magnitudo Bencana",
            min_value=0.0, max_value=10.0,
            value=5.0, step=0.1,
            format="%.1f",
            help="Nilai magnitudo atau keparahan bencana (skala 0-10)"
        )

    st.markdown("---")
    col3, col4 = st.columns(2)
    with col3:
        start_year = st.number_input("Tahun Mulai", min_value=1970, max_value=2030, value=2020)
    with col4:
        end_year   = st.number_input("Tahun Selesai", min_value=1970, max_value=2030, value=2020)

    submitted = st.form_submit_button("Prediksi Kerugian Ekonomi")

# ── Prediction ───────────────────────────────────────────────────────────────
if submitted:
    duration = max(0, end_year - start_year)

    # Build raw input dict matching what the pipeline used after label encoding
    # We need to replicate what happened to the numeric features that ended up in top_5
    # The top_5 features come from the scaled+label-encoded df, so we need to approximate

    # Build a single-row dataframe matching the original numeric columns
    # We'll use the known numeric columns from the dataset
    input_data = {
        'Total Deaths':    total_deaths,
        'No Injured':      no_injured,
        'No Affected':     no_affected,
        'No Homeless':     no_homeless,
        'Total Affected':  no_affected + no_injured + no_homeless,
        'Dis Mag Value':   dis_mag_value,
        'Disaster Duration': duration,
        'Start Year':      start_year,
        'End Year':        end_year,
    }

    # Scale using the final_scaler trained on top_5 features
    # Build input row for top_5 features only
    top5_input = {}
    for feat in top_5_features:
        top5_input[feat] = input_data.get(feat, 0)

    top5_df = pd.DataFrame([top5_input])

    # Scale
    try:
        top5_scaled = final_scaler.transform(top5_df)
        top5_scaled_df = pd.DataFrame(top5_scaled, columns=top_5_features)
    except Exception:
        top5_scaled_df = top5_df / top5_df.max().replace(0, 1)

    # One-hot encode disaster type
    # Map disaster type to encoded columns
    encoded_row = {col: 0 for col in encoded_features}

    # Find matching column
    clean_disaster = disaster_type.replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
    for col in encoded_features:
        col_clean = col.replace("Disaster Type_", "").replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
        if col_clean.lower() == clean_disaster.lower():
            encoded_row[col] = 1
            break

    encoded_df = pd.DataFrame([encoded_row])

    # Final feature vector
    X_pred = pd.concat([top5_scaled_df, encoded_df], axis=1)

    # Ensure all expected columns are present
    for col in top_5_features + encoded_features:
        if col not in X_pred.columns:
            X_pred[col] = 0
    X_pred = X_pred[top_5_features + encoded_features]

    # Predict (log scale)
    log_pred = model.predict(X_pred)[0]
    damage_pred = np.expm1(log_pred)

    # Clamp to sensible range
    damage_pred = max(0, damage_pred)

    # Category
    if damage_pred < 5000:
        cat_label = "Low"
        cat_class = "cat-low"
        cat_desc  = "Kerugian tergolong rendah"
    elif damage_pred < 100000:
        cat_label = "Medium"
        cat_class = "cat-medium"
        cat_desc  = "Kerugian tergolong menengah"
    else:
        cat_label = "High"
        cat_class = "cat-high"
        cat_desc  = "Kerugian tergolong tinggi"

    # Format number
    if damage_pred >= 1_000_000:
        display_val = f"{damage_pred/1_000_000:.2f}M"
    elif damage_pred >= 1_000:
        display_val = f"{damage_pred/1_000:.1f}K"
    else:
        display_val = f"{damage_pred:,.0f}"

    st.markdown(f"""
    <div class="result-box">
        <div class="label">Estimasi Kerugian Ekonomi</div>
        <div class="value">US$ {display_val}</div>
        <div class="unit">dalam ribuan US Dollar (000 US$)</div>
        <div>
            <span class="category {cat_class}">{cat_label} &mdash; {cat_desc}</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Detail breakdown
    st.markdown('<div class="section-label">Detail Prediksi</div>', unsafe_allow_html=True)
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Estimasi (000 US$)", f"{damage_pred:,.0f}")
    col_b.metric("Jenis Bencana", disaster_type)
    col_c.metric("Total Korban", f"{total_deaths + no_injured:,}")

    # Info card
    st.markdown(f"""
    <div class="info-card">
        <h4>Tentang Prediksi Ini</h4>
        <p>
        Model menggunakan Random Forest Regressor yang dilatih pada data historis bencana alam 1970-2021 (14.000+ kejadian global).
        Prediksi dilakukan dalam skala logaritmik lalu dikonversi kembali ke nilai asli.
        Fitur yang paling berpengaruh dalam model adalah: <strong>{', '.join(top_5_features[:3])}</strong>, dan lainnya.
        </p>
    </div>
    """, unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="disclaimer">
    Kelompok 1 &bull; IS411 Data Modeling &bull; Universitas Multimedia Nusantara &bull; 2026<br>
    Prediksi bersifat estimasi berdasarkan data historis. Bukan untuk pengambilan keputusan resmi.
</div>
""", unsafe_allow_html=True)
