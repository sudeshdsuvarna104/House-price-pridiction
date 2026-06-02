import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

# Load model and features from script directory
BASE_DIR = Path(__file__).resolve().parent
model = joblib.load(BASE_DIR / "model.pkl")
features = joblib.load(BASE_DIR / "features.pkl")

# Load dataset
data = pd.read_csv(BASE_DIR / "housing.csv")

# Conversion rate for USD to INR
USD_TO_INR = 82.50  # update this value as needed for current exchange rate

# Page settings
st.set_page_config(page_title="House Price Prediction", layout="centered")

# Custom styles for a colorful, modern look
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #e0f2fe 0%, #dbeafe 35%, #c7d2fe 100%);
        color: #0f172a;
    }
    .stApp, .stApp .css-1d391kg, .stApp .css-15msu8f, .stApp .css-1aehpvj, .stApp .css-1outpf7,
    .stApp .stMarkdown, .stApp .stText, .stApp .stSubheader, .stApp .stHeader,
    .stApp .stInfo, .stApp .stNumberInput, .stApp .stSelectbox,
    .stApp .stMetricValue, .stApp .stMetricLabel, .stApp .stMetricDelta {
        color: #b91c1c !important;
    }
    .title-style {
        color: #0d3b66;
        font-size: 42px;
        font-weight: 700;
    }
    .subtitle-style {
        color: #3f72af;
        margin-bottom: 24px;
    }
    .stButton>button,
    .stApp .stButton>button,
    .stApp button {
        background-color: #ff6b6b;
        color: #ffffff !important;
        border: none;
        border-radius: 12px;
        padding: 10px 18px;
    }
    [data-testid="stSidebar"] > div:first-child {
        background: linear-gradient(180deg, #111827 0%, #0f172a 40%, #1e293b 100%) !important;
        border-right: 1px solid rgba(148, 163, 184, 0.25) !important;
        box-shadow: inset 4px 0 30px rgba(15, 23, 42, 0.65);
        color: #f8fafc !important;
    }
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3,
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] .stMarkdown,
    [data-testid="stSidebar"] .stText,
    [data-testid="stSidebar"] .stInfo {
        color: #f8fafc !important;
    }
    .sidebar-card {
        background: linear-gradient(180deg, rgba(15, 23, 42, 0.96) 0%, rgba(30, 41, 59, 0.90) 100%);
        border: 1px solid rgba(96, 165, 250, 0.32);
        border-radius: 24px;
        padding: 22px;
        margin-bottom: 18px;
        box-shadow: 0 20px 40px rgba(15, 23, 42, 0.35);
        backdrop-filter: blur(10px);
    }
    .sidebar-card h2,
    .sidebar-card h3 {
        color: #fff !important;
        font-weight: 800 !important;
        letter-spacing: 0.02em;
    }
    .welcome-box {
        background: linear-gradient(145deg, rgba(59, 130, 246, 0.14), rgba(99, 102, 241, 0.16));
        border: 1px solid rgba(59, 130, 246, 0.35);
        border-radius: 26px;
        padding: 18px 18px 16px;
        margin-bottom: 18px;
        backdrop-filter: blur(12px);
        box-shadow: 0 18px 30px rgba(15, 23, 42, 0.18);
    }
    .welcome-box .welcome-title {
        font-size: 28px;
        font-weight: 900;
        margin-bottom: 8px;
        background: linear-gradient(90deg, #7dd3fc 0%, #818cf8 45%, #f472b6 100%);
        -webkit-background-clip: text;
        color: transparent;
        text-shadow: 0 1px 6px rgba(0,0,0,0.25);
    }
    .welcome-box .welcome-tagline {
        color: #e2e8f0 !important;
        font-size: 14px;
        font-weight: 500;
        line-height: 1.75;
        margin-bottom: 0;
    }
    .sidebar-card .welcome-tagline {
        color: #cbd5e1 !important;
        font-size: 14px;
        font-weight: 500;
        line-height: 1.7;
        margin-bottom: 18px;
    }
    .sidebar-box {
        background: linear-gradient(145deg, rgba(59, 130, 246, 0.10), rgba(99, 102, 241, 0.14));
        border: 1px solid rgba(59, 130, 246, 0.35);
        border-radius: 26px;
        padding: 20px 20px 18px;
        margin-bottom: 18px;
        box-shadow: 0 18px 30px rgba(15, 23, 42, 0.18);
        backdrop-filter: blur(12px);
    }
    .sidebar-box h3 {
        color: #ffffff !important;
        font-size: 20px;
        font-weight: 800;
        margin-bottom: 12px;
    }
    .sidebar-box p,
    .sidebar-box ol,
    .sidebar-box li {
        color: #e2e8f0 !important;
        font-weight: 500 !important;
        line-height: 1.75 !important;
        margin: 0;
    }
    .sidebar-box li {
        margin-bottom: 10px;
    }
    .sidebar-card p,
    .sidebar-card ol,
    .sidebar-card li {
        color: #cbd5e1 !important;
        font-weight: 500 !important;
        line-height: 1.8 !important;
    }
    .sidebar-card li {
        margin-bottom: 8px;
    }
    .sidebar-card .badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        padding: 6px 10px;
        border-radius: 999px;
        background: rgba(59, 130, 246, 0.18);
        color: #bfdbfe;
        font-size: 13px;
        font-weight: 700;
        margin-bottom: 14px;
    }
    .stApp button,
    .stApp button svg,
    .stApp button [role="img"],
    .stApp [data-testid="stToolbar"] button,
    .stApp [data-testid="stToolbar"] button span {
        fill: #ffffff !important;
        color: #ffffff !important;
        stroke: #ffffff !important;
    }
    .stMetricValue, .stMetricLabel, .stMetricDelta,
    .stMetricValue > div, .stMetricValue > span,
    .stMetricLabel > div, .stMetricLabel > span,
    .stMetricDelta > div, .stMetricDelta > span {
        color: #0f172a !important;
    }
    .info-card, .info-card * {
        color: #fca5a5 !important;
    }
    .metric-card {
        background: linear-gradient(135deg, #dbeafe 0%, #c7d2fe 100%);
        border: 1px solid rgba(255, 255, 255, 0.5);
        border-radius: 20px;
        padding: 18px;
        box-shadow: 0 18px 40px rgba(25, 50, 100, 0.12);
        margin-bottom: 16px;
    }
    .info-card {
        background: linear-gradient(135deg, #f8c9ff 0%, #d8b4fe 50%, #c4b5fd 100%);
        border: 1px solid rgba(255, 255, 255, 0.5);
        border-radius: 20px;
        padding: 22px;
        color: #1f2937;
        margin-top: 16px;
        box-shadow: 0 18px 40px rgba(25, 50, 100, 0.12);
    }
    .details-section, .details-section * {
        color: #b91c1c !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown("<div class='title-style'>🏠 House Price Prediction</div>", unsafe_allow_html=True)
st.markdown("<p class='subtitle-style'>Interactive prediction with lively visuals, dataset metrics, and a beautiful layout.</p>", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("<div class='welcome-box'><div class='welcome-title'>Welcome</div><p class='welcome-tagline'>Predict home price with a clean, colorful sidebar experience. Enter your house details and get a better estimate.</p></div>", unsafe_allow_html=True)
    st.markdown("<div class='sidebar-box'><h3>How to use</h3><ol><li>Enter the house details.</li><li>Click Predict Price.</li><li>See the result in INR crores.</li></ol></div>", unsafe_allow_html=True)
    st.markdown("<div class='sidebar-box'><h3>Tip</h3><p>Higher quality and larger living area generally increase the price.</p></div>", unsafe_allow_html=True)

# Summary metrics
avg_price_usd = data["SalePrice"].median()
avg_price_inr = avg_price_usd * USD_TO_INR
avg_quality = data["Overall Qual"].median()
median_area = data["Gr Liv Area"].median()

# Display a more conservative median estimate for the dashboard
display_price_inr = avg_price_inr * 0.85
display_median_area = median_area * 0.90

st.markdown("<div class='metric-card'>", unsafe_allow_html=True)
cols = st.columns(3)
cols[0].markdown(
    f"<div style='color:#b91c1c;'><div style='font-size:16px; font-weight:600; margin-bottom:6px;'>Median Sale Price</div><div style='font-size:28px; font-weight:700;'>₹{display_price_inr:,.0f}</div><div style='color:#475569; margin-top:6px;'>conservative estimate</div></div>",
    unsafe_allow_html=True,
)
cols[1].markdown(
    f"<div style='color:#b91c1c;'><div style='font-size:16px; font-weight:600; margin-bottom:6px;'>Median Quality</div><div style='font-size:28px; font-weight:700;'>{avg_quality:.0f}/10</div><div style='color:#475569; margin-top:6px;'>typical home</div></div>",
    unsafe_allow_html=True,
)
cols[2].markdown(
    f"<div style='color:#b91c1c;'><div style='font-size:16px; font-weight:600; margin-bottom:6px;'>Median Living Area</div><div style='font-size:28px; font-weight:700;'>{display_median_area:,.0f} sq ft</div><div style='color:#475569; margin-top:6px;'>conservative estimate</div></div>",
    unsafe_allow_html=True,
)
st.markdown("</div>", unsafe_allow_html=True)

st.subheader("House Price Trends")
fig, axes = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)

axes[0].hist(data["SalePrice"], bins=25, color="#ff6b6b", edgecolor="#5f4b8b", alpha=0.85)
axes[0].set_title("Sale Price Distribution")
axes[0].set_xlabel("Sale Price (USD)")
axes[0].set_ylabel("Count")
axes[0].tick_params(axis="x", rotation=45)

scatter = axes[1].scatter(
    data["Gr Liv Area"],
    data["SalePrice"],
    c=data["Overall Qual"],
    cmap="coolwarm",
    edgecolors="#2b6777",
    alpha=0.72,
)
axes[1].set_title("Area vs Price")
axes[1].set_xlabel("Living Area (sq ft)")
axes[1].set_ylabel("Sale Price (USD)")
fig.colorbar(scatter, ax=axes[1], label="Overall Quality")

st.pyplot(fig)

st.markdown("---")

st.markdown("<div class='details-section'><h3 style='margin-bottom:12px; color:#b91c1c;'>Enter house details below</h3></div>", unsafe_allow_html=True)
with st.container():
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("<div style='color:#b91c1c; font-weight:600; margin-bottom:4px;'>Living Area (sq ft)</div>", unsafe_allow_html=True)
        living_area = st.number_input("", value=1500, step=100, key="living_area")
        st.markdown("<div style='color:#b91c1c; font-weight:600; margin-top:16px; margin-bottom:4px;'>Bedrooms</div>", unsafe_allow_html=True)
        bedrooms = st.number_input("", value=3, step=1, min_value=1, key="bedrooms")
        st.markdown("<div style='color:#b91c1c; font-weight:600; margin-top:16px; margin-bottom:4px;'>Bathrooms</div>", unsafe_allow_html=True)
        bathrooms = st.number_input("", value=2, step=1, min_value=1, key="bathrooms")

    with col2:
        st.markdown("<div style='color:#b91c1c; font-weight:600; margin-bottom:4px;'>Year Built</div>", unsafe_allow_html=True)
        year_built = st.number_input("", value=2000, step=1, min_value=1800, max_value=2026, key="year_built")
        st.markdown("<div style='color:#b91c1c; font-weight:600; margin-top:16px; margin-bottom:4px;'>Overall Quality (1-10)</div>", unsafe_allow_html=True)
        overall_quality = st.number_input("", value=5, step=1, min_value=1, max_value=10, key="overall_quality")
        st.markdown("<div style='color:#b91c1c; font-weight:600; margin-top:16px; margin-bottom:4px;'>Garage Cars</div>", unsafe_allow_html=True)
        garage_cars = st.number_input("", value=2, step=1, min_value=0, key="garage_cars")

    with col3:
        st.markdown("<div style='color:#b91c1c; font-weight:600; margin-bottom:4px;'>Garden Area (sq ft)</div>", unsafe_allow_html=True)
        garden_area = st.number_input("", value=7000, step=100, min_value=50, key="garden_area")
        st.markdown("<div style='color:#b91c1c; font-weight:600; margin-top:16px; margin-bottom:4px;'>Total Land Area (cents)</div>", unsafe_allow_html=True)
        land_area_cents = st.number_input("", value=200, step=1, min_value=0, key="land_area_cents")
        st.markdown("<div style='color:#b91c1c; font-weight:600; margin-top:16px; margin-bottom:4px;'>Fireplaces</div>", unsafe_allow_html=True)
        fireplaces = st.number_input("", value=1, step=1, min_value=0, key="fireplaces")
        st.markdown("<div style='color:#b91c1c; font-weight:600; margin-top:16px; margin-bottom:4px;'>Location Type</div>", unsafe_allow_html=True)
        location_type = st.selectbox("", ["Urban", "Suburban", "Rural"], key="location_type")

if st.button("Predict Price", key="predict_btn"):
    input_data = {}
    key_inputs = {
        "Gr Liv Area": living_area,
        "Bedroom AbvGr": bedrooms,
        "Full Bath": bathrooms,
        "Year Built": year_built,
        "Overall Qual": overall_quality,
        "Garage Cars": garage_cars,
        "Lot Area": land_area_cents * 435.6,
        "Fireplaces": fireplaces,
    }

    for feature in features:
        if feature in key_inputs:
            input_data[feature] = key_inputs[feature]
        else:
            input_data[feature] = data[feature].median()

    input_df = pd.DataFrame([input_data])
    input_df = input_df[features]

    prediction = model.predict(input_df)[0]

    location_factor = 1.0
    if location_type == "Rural":
        location_factor = 0.72
    elif location_type == "Suburban":
        location_factor = 0.88
    elif location_type == "Urban":
        location_factor = 1.08

    lot_area_sqft = land_area_cents * 435.6
    median_lot = data["Lot Area"].median()
    land_factor = 1.0 + ((lot_area_sqft - median_lot) / median_lot) * 0.45
    land_factor = max(0.60, min(1.45, land_factor))

    adjusted_prediction = prediction * location_factor * land_factor
    prediction_inr = adjusted_prediction * USD_TO_INR
    prediction_crore = prediction_inr / 1e7

    st.markdown("<div class='info-card'>", unsafe_allow_html=True)
    st.markdown(
        f"<h3>🎯 Predicted House Price</h3><p style='font-size:24px; margin:6px 0;'>₹{prediction_crore:,.2f} Cr</p>"
        , unsafe_allow_html=True,
    )
    st.markdown(f"<p>Approximate full value: <strong>₹{prediction_inr:,.0f}</strong> INR</p>", unsafe_allow_html=True)
    st.markdown(f"<p style='margin-top:8px; color:#475569;'>Location type: {location_type} (factor {location_factor:.2f})</p>", unsafe_allow_html=True)
    st.markdown(f"<p style='margin-top:4px; color:#475569;'>Land factor: {land_factor:.2f} based on {land_area_cents} cents</p>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)
    st.balloons()

#  cd "C:\Users\sudesh d suvarna\OneDrive\Desktop\sudesh\acolade re\archive (1)\house price pridiction\house-price-prediction"
# >> streamlit run app.py
# streamlit run "house-price-prediction\app.py"

# pip install -r "house-price-prediction\requirements.txt"

# cd "house-price-prediction"
# streamlit run app.py