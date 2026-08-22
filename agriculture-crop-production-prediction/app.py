"""
app.py
-------
Streamlit web app for the Coconut Modal Price Prediction project.

Run with:
    streamlit run app.py

The app loads the saved joblib pipeline (models/crop_price_model.joblib)
and lets the user pick a Market, Variety, Grade and Arrival Date to get
a predicted Modal_Price, matching exactly the features the model was
trained on.

NOTE: This file only contains presentation/UI code. All model loading,
feature preparation and prediction logic is unchanged and still lives in
src/predict.py (load_model_and_metadata, predict_price, MODEL_PATH).
"""

import os
import sys
import datetime

import streamlit as st
import pandas as pd

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from predict import load_model_and_metadata, predict_price, MODEL_PATH

# ----------------------------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------------------------
st.set_page_config(
    page_title="Coconut Price Prediction - Goa Mandis",
    page_icon="🥥",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ----------------------------------------------------------------------
# GLOBAL STYLE
# ----------------------------------------------------------------------
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@500;600;700&family=Inter:wght@400;500;600&display=swap');

        html, body, [class*="css"]  {
            font-family: 'Inter', sans-serif;
        }

        h1, h2, h3, h4 {
            font-family: 'Poppins', sans-serif;
        }

        /* App background */
        [data-testid="stAppViewContainer"] {
            background: #FAF9F5;
        }
        [data-testid="stHeader"] {
            background: rgba(0,0,0,0);
        }

        /* Constrain content width & add breathing room */
        .block-container {
            max-width: 1050px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        /* Fade-in animation */
        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(8px); }
            to   { opacity: 1; transform: translateY(0); }
        }
        .fade-in { animation: fadeIn 0.6s ease-in-out; }

        /* Hero */
        .hero {
            text-align: center;
            padding: 2.2rem 1rem 1.6rem 1rem;
        }
        .hero-badge {
            display: inline-block;
            background: #E7F3E4;
            color: #3E7C43;
            font-size: 0.78rem;
            font-weight: 600;
            letter-spacing: 0.03em;
            padding: 0.35rem 0.9rem;
            border-radius: 999px;
            margin-bottom: 1rem;
            text-transform: uppercase;
        }
        .hero h1 {
            font-size: 2.4rem;
            font-weight: 700;
            color: #223324;
            margin-bottom: 0.6rem;
        }
        .hero p {
            font-size: 1.05rem;
            color: #5B6B5D;
            max-width: 620px;
            margin: 0 auto;
            line-height: 1.55;
        }

        /* Card look for containers with border=True */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            border-radius: 18px !important;
            border: 1px solid #EAEAE3 !important;
            box-shadow: 0 6px 24px rgba(60, 90, 60, 0.06);
            background: #FFFFFF;
            transition: box-shadow 0.25s ease, transform 0.25s ease;
        }
        div[data-testid="stVerticalBlockBorderWrapper"]:hover {
            box-shadow: 0 10px 30px rgba(60, 90, 60, 0.10);
        }

        /* Section titles */
        .section-title {
            font-size: 1.5rem;
            font-weight: 700;
            color: #223324;
            text-align: center;
            margin-top: 3rem;
            margin-bottom: 0.4rem;
        }
        .section-subtitle {
            text-align: center;
            color: #6B7A6D;
            font-size: 0.95rem;
            margin-bottom: 2rem;
        }

        /* Generic info card (plain HTML, non-widget sections) */
        .info-card {
            background: #FFFFFF;
            border: 1px solid #EAEAE3;
            border-radius: 16px;
            padding: 1.4rem 1.3rem;
            height: 100%;
            box-shadow: 0 4px 16px rgba(60, 90, 60, 0.05);
            transition: transform 0.2s ease, box-shadow 0.2s ease;
        }
        .info-card:hover {
            transform: translateY(-3px);
            box-shadow: 0 10px 26px rgba(60, 90, 60, 0.10);
        }
        .info-card .icon {
            font-size: 1.6rem;
            margin-bottom: 0.5rem;
            display: block;
        }
        .info-card h4 {
            font-size: 1.02rem;
            margin: 0 0 0.4rem 0;
            color: #223324;
        }
        .info-card p {
            font-size: 0.88rem;
            color: #6B7A6D;
            line-height: 1.5;
            margin: 0;
        }

        /* Workflow */
        .workflow-wrap {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: center;
            gap: 0.6rem;
            margin: 1rem 0 0.5rem 0;
        }
        .workflow-step {
            background: #FFFFFF;
            border: 1px solid #DCEEDD;
            color: #2E4A31;
            font-weight: 600;
            font-size: 0.86rem;
            padding: 0.65rem 1.1rem;
            border-radius: 12px;
            box-shadow: 0 3px 10px rgba(60, 90, 60, 0.06);
            transition: transform 0.2s ease;
        }
        .workflow-step:hover {
            transform: translateY(-2px);
        }
        .workflow-arrow {
            color: #9FB89F;
            font-size: 1.2rem;
        }

        /* Prediction result */
        .result-card {
            background: linear-gradient(135deg, #EFF7EC 0%, #E4F1E1 100%);
            border: 1px solid #CFE7CC;
            border-radius: 16px;
            padding: 1.3rem 1.4rem;
            margin-top: 1rem;
        }
        .result-label {
            color: #4C6350;
            font-size: 0.85rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.03em;
            margin-bottom: 0.2rem;
        }
        .result-value {
            color: #1F3D22;
            font-size: 2rem;
            font-weight: 700;
            font-family: 'Poppins', sans-serif;
        }
        .result-unit {
            color: #5B6B5D;
            font-size: 0.85rem;
            margin-top: 0.15rem;
        }

        /* Buttons */
        .stButton>button {
            background: linear-gradient(135deg, #4F8B52 0%, #3E7C43 100%);
            color: #FFFFFF;
            border: none;
            border-radius: 10px;
            padding: 0.6rem 1.4rem;
            font-weight: 600;
            font-size: 0.95rem;
            width: 100%;
            transition: transform 0.15s ease, box-shadow 0.15s ease;
            box-shadow: 0 4px 14px rgba(62, 124, 67, 0.25);
        }
        .stButton>button:hover {
            transform: translateY(-1px);
            box-shadow: 0 8px 20px rgba(62, 124, 67, 0.32);
            color: #FFFFFF;
        }

        /* Inputs */
        div[data-baseweb="select"] > div, .stDateInput input {
            border-radius: 10px !important;
            border-color: #DDE4D9 !important;
        }

        /* Footer */
        .footer {
            text-align: center;
            margin-top: 3.2rem;
            padding-top: 1.4rem;
            border-top: 1px solid #E7E7DE;
            color: #8A968B;
            font-size: 0.82rem;
            line-height: 1.6;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def card():
    """Small helper so the app still degrades gracefully on older
    Streamlit versions that don't support the `border` kwarg."""
    try:
        return st.container(border=True)
    except TypeError:
        return st.container()


# ----------------------------------------------------------------------
# HERO
# ----------------------------------------------------------------------
st.markdown(
    """
    <div class="hero fade-in">
        <span class="hero-badge">🌱 AI for Agriculture</span>
        <h1>🥥 Agriculture Crop Production Prediction</h1>
        <p>
            An AI/ML-powered decision-support tool that predicts coconut mandi
            prices in Goa using historical agricultural market data — helping
            farmers and traders anticipate prices before they sell.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------
# MODEL LOAD (unchanged logic)
# ----------------------------------------------------------------------
if not os.path.exists(MODEL_PATH):
    st.error(
        "Model file not found. Please run `python src/train_model.py` "
        "from the project root first to train and save the model."
    )
    st.stop()

model, metadata = load_model_and_metadata()

# ----------------------------------------------------------------------
# PREDICTION CARD
# ----------------------------------------------------------------------
with card():
    st.markdown("#### Enter Crop & Market Details")
    st.caption("Fill in the details below to generate an AI-based price prediction.")

    col1, col2 = st.columns(2)
    with col1:
        market = st.selectbox("Market (Mandi)", metadata["market_options"])
        variety = st.selectbox("Variety", metadata["variety_options"])
    with col2:
        grade = st.selectbox("Grade", metadata["grade_options"])
        arrival_date = st.date_input(
            "Arrival Date",
            value=datetime.date(metadata["year_max"], 1, 1),
            min_value=datetime.date(metadata["year_min"], 1, 1),
            max_value=datetime.date(metadata["year_max"] + 1, 12, 31),
        )

    predict_clicked = st.button("🔮 Generate Prediction", type="primary")

    if predict_clicked:
        prediction = predict_price(
            model,
            market=market,
            variety=variety,
            grade=grade,
            year=arrival_date.year,
            month=arrival_date.month,
            day=arrival_date.day,
        )

        st.markdown(
            f"""
            <div class="result-card fade-in">
                <div class="result-label">Predicted Modal Price</div>
                <div class="result-value">₹ {prediction:,.2f}</div>
                <div class="result-unit">per quintal · {market}, {variety} ({grade}) · {arrival_date.strftime('%d %b %Y')}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("<div style='height:0.4rem'></div>", unsafe_allow_html=True)

# ----------------------------------------------------------------------
# HOW THE PREDICTION SYSTEM WORKS
# ----------------------------------------------------------------------
st.markdown('<div class="section-title">How the Prediction System Works</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-subtitle">A brief look at the pipeline behind every prediction</div>',
    unsafe_allow_html=True,
)

h1, h2, h3, h4 = st.columns(4)
with h1:
    st.markdown(
        """
        <div class="info-card fade-in">
            <span class="icon">📥</span>
            <h4>Data Preparation</h4>
            <p>Historical mandi records are cleaned and structured so the model
            learns from consistent, reliable agricultural price data.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with h2:
    st.markdown(
        """
        <div class="info-card fade-in">
            <span class="icon">⚙️</span>
            <h4>Feature Processing</h4>
            <p>Market, variety, grade and date details are encoded and scaled
            into a numerical format the model can understand.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with h3:
    st.markdown(
        """
        <div class="info-card fade-in">
            <span class="icon">🤖</span>
            <h4>ML Model</h4>
            <p>A trained regression model learns the relationship between
            these features and historical mandi prices.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with h4:
    st.markdown(
        """
        <div class="info-card fade-in">
            <span class="icon">📈</span>
            <h4>Prediction</h4>
            <p>The model outputs an estimated Modal Price for the exact
            inputs you provide, in real time.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ----------------------------------------------------------------------
# VISUAL WORKFLOW
# ----------------------------------------------------------------------
st.markdown(
    """
    <div class="workflow-wrap fade-in">
        <div class="workflow-step">📥 Input Data</div>
        <div class="workflow-arrow">→</div>
        <div class="workflow-step">⚙️ Preprocessing</div>
        <div class="workflow-arrow">→</div>
        <div class="workflow-step">🤖 ML Model</div>
        <div class="workflow-arrow">→</div>
        <div class="workflow-step">📈 Prediction</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------
# WHY THIS SYSTEM MATTERS
# ----------------------------------------------------------------------
st.markdown('<div class="section-title">Why This System Matters</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="section-subtitle">Practical value for farmers, traders and policy planners</div>',
    unsafe_allow_html=True,
)

w1, w2, w3, w4 = st.columns(4)
with w1:
    st.markdown(
        """
        <div class="info-card fade-in">
            <span class="icon">🌾</span>
            <h4>Informed Selling</h4>
            <p>Helps farmers anticipate fair prices before bringing produce
            to market.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with w2:
    st.markdown(
        """
        <div class="info-card fade-in">
            <span class="icon">📊</span>
            <h4>Data-Driven Decisions</h4>
            <p>Replaces guesswork with predictions grounded in historical
            market trends.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with w3:
    st.markdown(
        """
        <div class="info-card fade-in">
            <span class="icon">⏱️</span>
            <h4>Time-Saving</h4>
            <p>Instant estimates, no need to manually track past mandi price
            records.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
with w4:
    st.markdown(
        """
        <div class="info-card fade-in">
            <span class="icon">🌍</span>
            <h4>Scalable Approach</h4>
            <p>The same AI approach can extend to other crops and mandis
            with the right data.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ----------------------------------------------------------------------
# SIDEBAR — model info (kept, restyled minimally)
# ----------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ℹ️ About this model")
    st.write(f"**Algorithm:** {metadata['best_model_name']} (tuned)")
    st.write(f"**Test R² score:** {metadata['test_r2']:.3f}")
    st.write(f"**Test MAE:** Rs. {metadata['test_mae']:.0f}")
    st.markdown("---")
    st.caption(
        "Trained on cleaned historical mandi records from "
        f"{metadata['year_min']} to {metadata['year_max']}."
    )
    st.warning(
        "⚠️ Predictions are least reliable for Market + Variety combinations "
        "with little or old data, and for dates far outside the training range."
    )

# ----------------------------------------------------------------------
# FOOTER
# ----------------------------------------------------------------------
st.markdown(
    """
    <div class="footer">
        🥥 Agriculture Crop Production Prediction &nbsp;·&nbsp; AI-Powered Mandi Price Estimation &nbsp;·&nbsp; Goa, India
    </div>
    """,
    unsafe_allow_html=True,
)
