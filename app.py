"""
SentinelReview — AI-Powered E-Commerce Review Intelligence Platform
Streamlit Dashboard | Premium Black & White Glassmorphism UI
Kaggle Dataset: Women's E-Commerce Clothing Reviews
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import re
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from nltk.corpus import stopwords

st.set_page_config(
    page_title="SentinelReview — AI Review Intelligence",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─── PREMIUM BLACK & WHITE GLASSMORPHISM CSS ────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&display=swap');

*, html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
    box-sizing: border-box;
}

/* ── ROOT BACKGROUND ── */
.stApp {
    background: radial-gradient(ellipse at 20% 50%, #0f0f0f 0%, #000000 60%, #0a0a0a 100%);
    min-height: 100vh;
}

/* ── HIDE STREAMLIT CHROME ── */
#MainMenu, footer, header { visibility: hidden; }
.block-container {
    padding: 1.5rem 2rem 2rem 2rem !important;
    max-width: 1280px !important;
}

/* ── SCROLLBAR ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: #0a0a0a; }
::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.15); border-radius: 3px; }

/* ══════════════════════════════════════
   SIDEBAR — Frosted glass dark panel
══════════════════════════════════════ */
section[data-testid="stSidebar"] {
    background: rgba(10, 10, 10, 0.92) !important;
    border-right: 1px solid rgba(255,255,255,0.08) !important;
    backdrop-filter: blur(20px) !important;
    -webkit-backdrop-filter: blur(20px) !important;
}
section[data-testid="stSidebar"] * {
    color: rgba(255,255,255,0.88) !important;
}
section[data-testid="stSidebar"] .stSelectbox label,
section[data-testid="stSidebar"] .stRadio label {
    color: rgba(255,255,255,0.6) !important;
    font-size: 0.75rem !important;
    font-weight: 600 !important;
    letter-spacing: 1.5px !important;
    text-transform: uppercase !important;
}
section[data-testid="stSidebar"] [data-baseweb="select"] > div {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
    border-radius: 10px !important;
    color: white !important;
    backdrop-filter: blur(10px) !important;
}
section[data-testid="stSidebar"] [data-baseweb="select"] > div:hover {
    border-color: rgba(255,255,255,0.35) !important;
}

/* ══════════════════════════════════════
   HERO / PAGE HEADER
══════════════════════════════════════ */
.hero {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 20px;
    padding: 2.5rem 3rem;
    margin-bottom: 1.8rem;
    position: relative;
    overflow: hidden;
    backdrop-filter: blur(30px);
    -webkit-backdrop-filter: blur(30px);
}
.hero::before {
    content: '';
    position: absolute;
    top: -2px; left: -2px; right: -2px; bottom: -2px;
    background: linear-gradient(135deg,
        rgba(255,255,255,0.12) 0%,
        rgba(255,255,255,0.03) 40%,
        rgba(255,255,255,0.0) 60%,
        rgba(255,255,255,0.06) 100%);
    border-radius: 20px;
    z-index: 0;
    pointer-events: none;
}
.hero::after {
    content: '';
    position: absolute;
    top: -80px; right: -80px;
    width: 300px; height: 300px;
    background: radial-gradient(circle, rgba(255,255,255,0.04) 0%, transparent 70%);
    border-radius: 50%;
    pointer-events: none;
}
.hero-inner { position: relative; z-index: 1; }
.hero h1 {
    color: #ffffff !important;
    font-size: 2.4rem !important;
    font-weight: 900 !important;
    letter-spacing: -1px !important;
    margin: 0 0 0.4rem 0 !important;
    line-height: 1.1 !important;
}
.hero p {
    color: rgba(255,255,255,0.55) !important;
    font-size: 0.95rem !important;
    margin: 0.2rem 0 0 0 !important;
    font-weight: 400 !important;
    letter-spacing: 0.3px !important;
}
.hero .badge {
    display: inline-block;
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.15);
    border-radius: 50px;
    padding: 0.3rem 0.9rem;
    font-size: 0.72rem;
    font-weight: 600;
    color: rgba(255,255,255,0.7) !important;
    letter-spacing: 1px;
    text-transform: uppercase;
    margin-right: 0.5rem;
    margin-top: 0.8rem;
}

/* ══════════════════════════════════════
   STAT CARDS
══════════════════════════════════════ */
.stat-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 16px;
    padding: 1.4rem 1.2rem;
    text-align: center;
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    transition: all 0.25s ease;
    position: relative;
    overflow: hidden;
}
.stat-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,0.25), transparent);
}
.stat-card:hover {
    background: rgba(255,255,255,0.07);
    border-color: rgba(255,255,255,0.2);
    transform: translateY(-4px);
    box-shadow: 0 12px 40px rgba(0,0,0,0.6), 0 0 0 1px rgba(255,255,255,0.08);
}
.stat-card .val {
    font-size: 2.1rem;
    font-weight: 900;
    color: #ffffff;
    line-height: 1.1;
    letter-spacing: -1px;
}
.stat-card .lbl {
    font-size: 0.68rem;
    font-weight: 700;
    color: rgba(255,255,255,0.35);
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-top: 0.4rem;
}

/* ══════════════════════════════════════
   SECTION HEADINGS
══════════════════════════════════════ */
.sec-head {
    color: #ffffff !important;
    font-size: 1rem !important;
    font-weight: 700 !important;
    letter-spacing: 2px !important;
    text-transform: uppercase !important;
    margin: 2rem 0 1rem 0 !important;
    padding-bottom: 0.6rem !important;
    border-bottom: 1px solid rgba(255,255,255,0.1) !important;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

/* ══════════════════════════════════════
   GLASS INFO CARDS (notes)
══════════════════════════════════════ */
.glass-note {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 14px;
    padding: 1.2rem 1.5rem;
    color: rgba(255,255,255,0.75) !important;
    font-size: 0.9rem;
    line-height: 1.7;
    margin: 0.8rem 0;
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    position: relative;
    overflow: hidden;
}
.glass-note::before {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 3px; height: 100%;
    background: linear-gradient(180deg, rgba(255,255,255,0.5), rgba(255,255,255,0.05));
    border-radius: 3px 0 0 3px;
}
.glass-note b { color: #ffffff !important; }

/* ══════════════════════════════════════
   WINNER / MODEL CARDS
══════════════════════════════════════ */
.model-card {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 18px;
    padding: 2rem;
    text-align: center;
    backdrop-filter: blur(20px);
    transition: all 0.25s ease;
    position: relative;
    overflow: hidden;
}
.model-card::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent);
}
.model-card.winner {
    border-color: rgba(255,255,255,0.3);
    background: rgba(255,255,255,0.07);
    box-shadow: 0 0 40px rgba(255,255,255,0.05), inset 0 1px 0 rgba(255,255,255,0.15);
}
.model-card:hover {
    transform: translateY(-4px);
    box-shadow: 0 16px 50px rgba(0,0,0,0.7);
}
.model-card .mname {
    font-size: 0.8rem;
    font-weight: 700;
    color: rgba(255,255,255,0.5) !important;
    text-transform: uppercase;
    letter-spacing: 2px;
    margin-bottom: 0.8rem;
}
.model-card .acc {
    font-size: 3.2rem;
    font-weight: 900;
    color: #ffffff;
    letter-spacing: -2px;
    line-height: 1;
}
.model-card .acc-label {
    font-size: 0.72rem;
    color: rgba(255,255,255,0.35);
    margin-top: 0.4rem;
    text-transform: uppercase;
    letter-spacing: 1.5px;
}
.trophy-badge {
    display: inline-block;
    background: rgba(255,255,255,0.1);
    border: 1px solid rgba(255,255,255,0.2);
    border-radius: 50px;
    padding: 0.25rem 0.8rem;
    font-size: 0.7rem;
    font-weight: 700;
    color: #ffffff !important;
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-bottom: 0.8rem;
}

/* ══════════════════════════════════════
   PREDICTION RESULT CARDS
══════════════════════════════════════ */
.pred-pos {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.2);
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    backdrop-filter: blur(20px);
    position: relative;
    overflow: hidden;
}
.pred-pos::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,0.6), transparent);
}
.pred-neg {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 16px;
    padding: 2rem;
    text-align: center;
    backdrop-filter: blur(20px);
    position: relative;
    overflow: hidden;
}
.pred-neg::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, transparent, rgba(255,255,255,0.2), transparent);
}
.pred-label { font-size: 1.8rem; font-weight: 900; color: #ffffff; margin: 0.5rem 0; }
.pred-model { font-size: 0.7rem; font-weight: 700; color: rgba(255,255,255,0.4); text-transform: uppercase; letter-spacing: 2px; }
.pred-conf { font-size: 0.88rem; color: rgba(255,255,255,0.55); margin-top: 0.3rem; }

/* ══════════════════════════════════════
   TABS
══════════════════════════════════════ */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px !important;
    background: rgba(255,255,255,0.03) !important;
    border-radius: 12px !important;
    padding: 4px !important;
    border: 1px solid rgba(255,255,255,0.08) !important;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    border-radius: 8px !important;
    color: rgba(255,255,255,0.45) !important;
    font-weight: 600 !important;
    font-size: 0.82rem !important;
    letter-spacing: 0.5px !important;
    border: none !important;
    padding: 0.5rem 1.2rem !important;
    transition: all 0.2s ease !important;
}
.stTabs [aria-selected="true"] {
    background: rgba(255,255,255,0.1) !important;
    color: #ffffff !important;
    box-shadow: 0 2px 8px rgba(0,0,0,0.4) !important;
}
.stTabs [data-baseweb="tab"]:hover:not([aria-selected="true"]) {
    background: rgba(255,255,255,0.05) !important;
    color: rgba(255,255,255,0.7) !important;
}

/* ══════════════════════════════════════
   BUTTONS
══════════════════════════════════════ */
.stButton > button {
    background: rgba(255,255,255,0.08) !important;
    border: 1px solid rgba(255,255,255,0.18) !important;
    color: #ffffff !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    letter-spacing: 0.5px !important;
    transition: all 0.2s ease !important;
    backdrop-filter: blur(10px) !important;
}
.stButton > button:hover {
    background: rgba(255,255,255,0.15) !important;
    border-color: rgba(255,255,255,0.35) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(0,0,0,0.5) !important;
}
.stButton > button[kind="primary"] {
    background: #ffffff !important;
    color: #000000 !important;
    border-color: #ffffff !important;
    font-weight: 700 !important;
}
.stButton > button[kind="primary"]:hover {
    background: rgba(255,255,255,0.9) !important;
    box-shadow: 0 0 30px rgba(255,255,255,0.2) !important;
}

/* ══════════════════════════════════════
   TEXT INPUTS & TEXTAREAS
══════════════════════════════════════ */
.stTextArea textarea, .stTextInput input {
    background: #111111 !important;
    border: 1px solid rgba(255,255,255,0.2) !important;
    border-radius: 12px !important;
    color: #ffffff !important;
    caret-color: #ffffff !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.95rem !important;
    -webkit-text-fill-color: #ffffff !important;
}
.stTextArea textarea::placeholder, .stTextInput input::placeholder {
    color: rgba(255,255,255,0.3) !important;
    -webkit-text-fill-color: rgba(255,255,255,0.3) !important;
}
.stTextArea textarea:focus, .stTextInput input:focus {
    background: #141414 !important;
    border-color: rgba(255,255,255,0.45) !important;
    box-shadow: 0 0 0 3px rgba(255,255,255,0.06) !important;
    outline: none !important;
}
/* Override Streamlit's internal white background on textarea wrapper */
.stTextArea > div > div {
    background: transparent !important;
}
.stTextArea > div > div > textarea {
    background: #111111 !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}
.stTextArea label, .stTextInput label {
    color: rgba(255,255,255,0.5) !important;
    font-size: 0.75rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 1.5px !important;
}

/* ══════════════════════════════════════
   RADIO BUTTONS
══════════════════════════════════════ */
.stRadio label { color: rgba(255,255,255,0.7) !important; }
.stRadio [data-testid="stMarkdownContainer"] p {
    color: rgba(255,255,255,0.5) !important;
    font-size: 0.75rem !important;
    font-weight: 600 !important;
    text-transform: uppercase !important;
    letter-spacing: 1.5px !important;
}

/* ══════════════════════════════════════
   DATAFRAMES & TABLES
══════════════════════════════════════ */
.stDataFrame {
    border-radius: 12px !important;
    overflow: hidden !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
}
.stDataFrame thead th {
    background: rgba(255,255,255,0.08) !important;
    color: rgba(255,255,255,0.7) !important;
    font-size: 0.72rem !important;
    text-transform: uppercase !important;
    letter-spacing: 1.5px !important;
}

/* ══════════════════════════════════════
   EXPANDER
══════════════════════════════════════ */
.stExpander {
    background: rgba(255,255,255,0.03) !important;
    border: 1px solid rgba(255,255,255,0.1) !important;
    border-radius: 12px !important;
}
.stExpander summary {
    color: rgba(255,255,255,0.65) !important;
    font-weight: 600 !important;
}

/* ══════════════════════════════════════
   ALERTS / INFO / WARNING
══════════════════════════════════════ */
.stAlert {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
    border-radius: 12px !important;
    color: rgba(255,255,255,0.75) !important;
}

/* ══════════════════════════════════════
   PLOTLY CHART WRAPPER
══════════════════════════════════════ */
.stPlotlyChart {
    border-radius: 14px;
    overflow: hidden;
}

/* ══════════════════════════════════════
   SIDEBAR NAV LOGO AREA
══════════════════════════════════════ */
.sidebar-logo {
    text-align: center;
    padding: 1.5rem 0 1rem 0;
    border-bottom: 1px solid rgba(255,255,255,0.08);
    margin-bottom: 1.2rem;
}
.sidebar-logo h2 {
    color: #ffffff !important;
    font-size: 1.25rem !important;
    font-weight: 900 !important;
    margin: 0.5rem 0 0.2rem 0 !important;
    letter-spacing: -0.5px !important;
}
.sidebar-logo p {
    color: rgba(255,255,255,0.38) !important;
    font-size: 0.68rem !important;
    font-weight: 600 !important;
    letter-spacing: 2px !important;
    text-transform: uppercase !important;
    margin: 0 !important;
}

.sidebar-info {
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 12px;
    padding: 1rem 1.1rem;
    margin-top: 1.2rem;
    font-size: 0.75rem;
}
.sidebar-info .info-label {
    color: rgba(255,255,255,0.35) !important;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    font-size: 0.65rem;
    font-weight: 700;
    margin-bottom: 0.5rem;
}
.sidebar-info .info-val {
    color: rgba(255,255,255,0.8) !important;
    font-weight: 500;
    font-size: 0.78rem;
}
</style>
""", unsafe_allow_html=True)

# Plotly default theme (dark, no gridlines, white text)
LAYOUT_BASE = dict(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(family='Inter', color='rgba(255,255,255,0.75)'),
    margin=dict(l=40, r=20, t=30, b=40),
    xaxis=dict(
        gridcolor='rgba(255,255,255,0.06)',
        zerolinecolor='rgba(255,255,255,0.06)',
        linecolor='rgba(255,255,255,0.1)',
        tickfont=dict(color='rgba(255,255,255,0.5)', size=11),
        title_font=dict(color='rgba(255,255,255,0.5)', size=11),
    ),
    yaxis=dict(
        gridcolor='rgba(255,255,255,0.06)',
        zerolinecolor='rgba(255,255,255,0.06)',
        linecolor='rgba(255,255,255,0.1)',
        tickfont=dict(color='rgba(255,255,255,0.5)', size=11),
        title_font=dict(color='rgba(255,255,255,0.5)', size=11),
    ),
    legend=dict(
        bgcolor='rgba(0,0,0,0)',
        bordercolor='rgba(255,255,255,0.1)',
        borderwidth=1,
        font=dict(color='rgba(255,255,255,0.65)', size=11),
    ),
)

def apply_layout(fig, height=380, **kwargs):
    cfg = {**LAYOUT_BASE, 'height': height}
    cfg.update(kwargs)
    fig.update_layout(**cfg)
    return fig

# Monochrome colour sequence
MONO = ['#ffffff', '#b0b0b0', '#6e6e6e', '#3a3a3a', '#1a1a1a']
WHITE = '#ffffff'
LGREY = '#b0b0b0'
MGREY = '#6e6e6e'

# ─── AUTO-TRAIN IF ARTIFACTS MISSING (Streamlit Cloud compatible) ─────────────
import os, subprocess, sys

@st.cache_resource
def load_artifacts():
    with open('models/artifacts.pkl', 'rb') as f:
        return pickle.load(f)

if not os.path.exists('models/artifacts.pkl'):
    with st.spinner("⚙️ First-time setup: Training models... This takes ~3–5 minutes. Please wait."):
        import ssl
        try:
            ssl._create_default_https_context = ssl._create_unverified_context
        except AttributeError:
            pass
        import nltk
        nltk.download('stopwords', quiet=True)
        os.makedirs('models', exist_ok=True)
        result = subprocess.run(
            [sys.executable, 'train_model.py'],
            capture_output=True, text=True
        )
        if result.returncode != 0:
            st.error(f"❌ Training failed:\n```\n{result.stderr[-2000:]}\n```")
            st.stop()
        st.success("✅ Models trained successfully! Loading dashboard...")
        st.rerun()

try:
    A = load_artifacts()
except Exception as e:
    st.error(f"❌ Could not load models: {e}")
    st.stop()

# ─── NORMALIZE COLUMNS ───────────────────────────────────────────────────────
df = A['df'].copy()
df = df.rename(columns={
    'Review Text':    'review_text',
    'Rating':         'rating',
    'Department Name':'category',
    'Recommended IND':'recommended',
})
if 'review_text' not in df.columns:
    st.error("❌ pkl missing 'Review Text' column — re-run train_model.py"); st.stop()
if 'review_length' not in df.columns:
    df['review_length'] = df['review_text'].str.split().str.len()
if 'category' not in df.columns:
    df['category'] = 'Unknown'

STOP = set(stopwords.words('english'))

def preprocess(text):
    text = str(text).lower()
    text = re.sub(r'[^a-z\s]', '', text)
    return ' '.join(w for w in text.split() if w not in STOP and len(w) > 2)

# ─── SIDEBAR ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div class="sidebar-logo">
        <div style="font-size:2rem;">🛡️</div>
        <h2>SentinelReview</h2>
        <p>AI Review Intelligence</p>
    </div>
    """, unsafe_allow_html=True)

    page = st.selectbox("Navigate", [
        "🏠  Home",
        "📊  Data Exploration",
        "🔬  Feature Selection",
        "⚔️  Model Battle",
        "⚙️  Optimization Lab",
        "🔮  Live Predictor",
    ], label_visibility="collapsed")

    st.markdown("""
    <div class="sidebar-info">
        <div class="info-label">Dataset</div>
        <div class="info-val">Kaggle · Women's Clothing</div>
        <div class="info-label" style="margin-top:.7rem;">Reviews</div>
        <div class="info-val">19,818 Verified</div>
        <div class="info-label" style="margin-top:.7rem;">Team</div>
        <div class="info-val">Team 4 · E-Commerce NLP</div>
    </div>
    """, unsafe_allow_html=True)

# helper
def hero(icon, title, subtitle, badges=None):
    badge_html = ""
    if badges:
        badge_html = "".join(f'<span class="badge">{b}</span>' for b in badges)
    st.markdown(f"""
    <div class="hero">
      <div class="hero-inner">
        <h1>{icon}&nbsp; {title}</h1>
        <p>{subtitle}</p>
        <div style="margin-top:.5rem">{badge_html}</div>
      </div>
    </div>""", unsafe_allow_html=True)

def sec(label):
    st.markdown(f'<div class="sec-head">{label}</div>', unsafe_allow_html=True)

def note(text):
    st.markdown(f'<div class="glass-note">{text}</div>', unsafe_allow_html=True)

def stat_card(val, lbl):
    return f'<div class="stat-card"><div class="val">{val}</div><div class="lbl">{lbl}</div></div>'

# ═══════════════════════════════════════════════════════════
# PAGE 1 — HOME
# ═══════════════════════════════════════════════════════════
if page == "🏠  Home":
    hero("🛡️", "SentinelReview",
         "AI-Powered E-Commerce Review Intelligence Platform",
         ["Naive Bayes", "Logistic Regression", "NLP · TF-IDF", "19,818 Reviews"])

    best_acc = max(A['lr_best_metrics']['accuracy'], A['nb_metrics']['accuracy'])
    c1, c2, c3, c4 = st.columns(4)
    for col, val, lbl in [
        (c1, f"{A['n_total']:,}",   "Total Reviews"),
        (c2, f"{A['n_positive']:,}", "Positive (4–5★)"),
        (c3, f"{A['n_negative']:,}", "Negative (1–2★)"),
        (c4, f"{best_acc:.1%}",      "Best Accuracy"),
    ]:
        col.markdown(stat_card(val, lbl), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    sec("🧠 Algorithm Overview")
    col1, col2 = st.columns(2)
    with col1:
        note("""<b>Naive Bayes</b> — Probabilistic classifier built on Bayes' theorem.
        High bias, low variance. Ideal baseline for NLP tasks with sparse features.
        Extremely fast to train and interpret.""")
    with col2:
        note("""<b>Logistic Regression</b> — Linear decision boundary with tunable
        L1/L2 regularization. Achieves superior accuracy via C-parameter optimization,
        5/10-fold cross-validation, and chi-square feature selection.""")

    sec("🔄 NLP Pipeline")
    steps = ['Raw Reviews','Text Cleaning','TF-IDF Vectorization',
             'Feature Selection','NB + LR Training','Regularization Tuning',
             'Cross-Validation','Live Prediction']
    fig = go.Figure()
    for i, s in enumerate(steps):
        fig.add_trace(go.Scatter(
            x=[i], y=[0], mode='markers+text', text=[s],
            textposition='bottom center', showlegend=False,
            marker=dict(size=38, color='rgba(255,255,255,0.08)',
                        line=dict(width=2, color='rgba(255,255,255,0.3)')),
            textfont=dict(size=9.5, color='rgba(255,255,255,0.6)', family='Inter')))
        if i < len(steps) - 1:
            fig.add_annotation(x=i+0.5, y=0, text="→", showarrow=False,
                               font=dict(size=18, color='rgba(255,255,255,0.3)'))
    apply_layout(fig, height=160,
                 xaxis=dict(showgrid=False, showticklabels=False, zeroline=False,
                            range=[-0.6, 7.6], linecolor='rgba(0,0,0,0)'),
                 yaxis=dict(showgrid=False, showticklabels=False, zeroline=False,
                            range=[-0.65, 0.3], linecolor='rgba(0,0,0,0)'),
                 margin=dict(l=10, r=10, t=10, b=70))
    st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════
# PAGE 2 — DATA EXPLORATION
# ═══════════════════════════════════════════════════════════
elif page == "📊  Data Exploration":
    hero("📊", "Data Exploration",
         f"{len(df):,} verified women's clothing reviews from Kaggle · 6 departments · Ratings 1–5★",
         ["Kaggle Dataset", "Real Reviews"])

    c1, c2, c3 = st.columns(3)
    c1.markdown(stat_card(f"{len(df):,}", "Total Reviews"), unsafe_allow_html=True)
    c2.markdown(stat_card(df['category'].nunique(), "Departments"), unsafe_allow_html=True)
    c3.markdown(stat_card(int(df['review_length'].mean()), "Avg Words / Review"), unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    col1, col2 = st.columns(2)
    with col1:
        sec("⭐ Rating Distribution")
        rc = df['rating'].value_counts().sort_index()
        fig = px.bar(x=rc.index, y=rc.values, labels={'x': 'Rating', 'y': 'Count'},
                     color=rc.values, color_continuous_scale=[[0,'#2a2a2a'],[1,'#ffffff']])
        apply_layout(fig, height=320, coloraxis_showscale=False, showlegend=False,
                     xaxis=dict(**LAYOUT_BASE['xaxis'], title='Rating'),
                     yaxis=dict(**LAYOUT_BASE['yaxis'], title='Count'))
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        sec("😊 Sentiment Split")
        sc = df['sentiment'].value_counts()
        fig = px.pie(values=sc.values, names=['Positive', 'Negative'],
                     color_discrete_sequence=['#ffffff', '#3a3a3a'], hole=0.55)
        fig.update_traces(textfont=dict(color='#000000', size=12),
                          marker=dict(line=dict(color='#000000', width=2)))
        apply_layout(fig, height=320,
                     legend=dict(bgcolor='rgba(0,0,0,0)', font=dict(color='rgba(255,255,255,0.6)')))
        st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        sec("🏷️ Reviews by Department")
        cat = df['category'].value_counts().dropna()
        fig = px.bar(x=cat.values, y=cat.index, orientation='h',
                     color=cat.values, color_continuous_scale=[[0,'#2a2a2a'],[1,'#ffffff']])
        apply_layout(fig, height=320, coloraxis_showscale=False, showlegend=False,
                     xaxis=dict(**LAYOUT_BASE['xaxis'], title='Count'),
                     yaxis=dict(**LAYOUT_BASE['yaxis'], title=''))
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        sec("📏 Review Length Distribution")
        fig = px.histogram(df, x='review_length', nbins=50,
                           color_discrete_sequence=[LGREY])
        apply_layout(fig, height=320,
                     xaxis=dict(**LAYOUT_BASE['xaxis'], title='Word Count'),
                     yaxis=dict(**LAYOUT_BASE['yaxis'], title='Reviews'))
        st.plotly_chart(fig, use_container_width=True)

    sec("☁️ Word Clouds")
    wc1, wc2 = st.columns(2)
    n_pos = min(3000, int((df['sentiment'] == 1).sum()))
    n_neg = min(1000, int((df['sentiment'] == 0).sum()))
    with wc1:
        st.markdown("**✅ Positive Reviews**")
        pos_txt = ' '.join(df[df['sentiment'] == 1]['review_text'].sample(n_pos, random_state=42))
        wc = WordCloud(width=560, height=290, background_color='black',
                       colormap='Greys', max_words=80,
                       color_func=lambda *a, **k: "white").generate(pos_txt)
        fig, ax = plt.subplots(figsize=(7, 3.6))
        fig.patch.set_facecolor('#000000')
        ax.set_facecolor('#000000')
        ax.imshow(wc, interpolation='bilinear'); ax.axis('off')
        st.pyplot(fig); plt.close()
    with wc2:
        st.markdown("**❌ Negative Reviews**")
        neg_txt = ' '.join(df[df['sentiment'] == 0]['review_text'].sample(n_neg, random_state=42))
        wc = WordCloud(width=560, height=290, background_color='black',
                       colormap='Greys', max_words=80,
                       color_func=lambda *a, **k: "#888888").generate(neg_txt)
        fig, ax = plt.subplots(figsize=(7, 3.6))
        fig.patch.set_facecolor('#000000')
        ax.set_facecolor('#000000')
        ax.imshow(wc, interpolation='bilinear'); ax.axis('off')
        st.pyplot(fig); plt.close()

    sec("📊 Sentiment by Department")
    cs = df.groupby(['category', 'sentiment']).size().reset_index(name='count')
    cs['Sentiment'] = cs['sentiment'].map({0: 'Negative', 1: 'Positive'})
    fig = px.bar(cs, x='category', y='count', color='Sentiment', barmode='group',
                 color_discrete_map={'Positive': WHITE, 'Negative': MGREY})
    apply_layout(fig, height=370,
                 xaxis=dict(**LAYOUT_BASE['xaxis'], title=''),
                 yaxis=dict(**LAYOUT_BASE['yaxis'], title='Reviews'))
    st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════
# PAGE 3 — FEATURE SELECTION
# ═══════════════════════════════════════════════════════════
elif page == "🔬  Feature Selection":
    hero("🔬", "Feature Selection Lab",
         "Filter Method — Chi-Square Test & Mutual Information Analysis",
         ["Chi-Square", "Mutual Information", "5,000+ Features"])

    note("""<b>Why Feature Selection?</b> TF-IDF produces 5,000+ word features — most are noise.
    Filter methods rank features by their statistical relationship with the target label,
    keeping only the most informative ones and reducing overfitting.""")

    col1, col2 = st.columns(2)
    with col1:
        sec("📊 Chi-Square — Top 20")
        top = A['chi2_df'].head(20)
        fig = px.bar(top, x='chi2_score', y='feature', orientation='h',
                     color='chi2_score', color_continuous_scale=[[0,'#2a2a2a'],[1,'#ffffff']])
        apply_layout(fig, height=520, coloraxis_showscale=False,
                     yaxis=dict(**LAYOUT_BASE['yaxis'], autorange='reversed', title=''),
                     xaxis=dict(**LAYOUT_BASE['xaxis'], title='χ² Score'))
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        sec("📊 Mutual Information — Top 20")
        top2 = A['mi_df'].head(20)
        fig = px.bar(top2, x='mi_score', y='feature', orientation='h',
                     color='mi_score', color_continuous_scale=[[0,'#2a2a2a'],[1,'#ffffff']])
        apply_layout(fig, height=520, coloraxis_showscale=False,
                     yaxis=dict(**LAYOUT_BASE['yaxis'], autorange='reversed', title=''),
                     xaxis=dict(**LAYOUT_BASE['xaxis'], title='MI Score'))
        st.plotly_chart(fig, use_container_width=True)

    sec("📈 Feature Count vs Model Accuracy")
    note("""Experiment: models trained with 100–3,000 top features.
    Too few → underfitting. Too many → noise from irrelevant terms.""")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=A['feature_counts'], y=A['feature_accuracy']['nb'],
                             name='Naive Bayes', mode='lines+markers',
                             line=dict(color=LGREY, width=2.5),
                             marker=dict(size=8, color=LGREY,
                                         line=dict(width=1.5, color='rgba(0,0,0,0.5)'))))
    fig.add_trace(go.Scatter(x=A['feature_counts'], y=A['feature_accuracy']['lr'],
                             name='Logistic Regression', mode='lines+markers',
                             line=dict(color=WHITE, width=2.5),
                             marker=dict(size=8, color=WHITE,
                                         line=dict(width=1.5, color='rgba(0,0,0,0.5)'))))
    apply_layout(fig, height=380,
                 xaxis=dict(**LAYOUT_BASE['xaxis'], title='Number of Features'),
                 yaxis=dict(**LAYOUT_BASE['yaxis'], title='Accuracy'))
    st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════
# PAGE 4 — MODEL BATTLE
# ═══════════════════════════════════════════════════════════
elif page == "⚔️  Model Battle":
    hero("⚔️", "Model Battle Arena",
         "Naive Bayes vs Logistic Regression — Head-to-Head Evaluation",
         ["Confusion Matrix", "ROC Curve", "F1-Score"])

    nbm = A['nb_metrics']; lrm = A['lr_best_metrics']
    nb_wins = nbm['accuracy'] > lrm['accuracy']
    col1, col2 = st.columns(2)

    # Render each card explicitly (loop causes HTML escaping in Streamlit)
    nb_trophy = '<div class="trophy-badge">🏆 Winner</div>' if nb_wins else ''
    nb_cls    = 'winner' if nb_wins else ''
    col1.markdown(f"""
    <div class="model-card {nb_cls}">
        {nb_trophy}
        <div class="mname">Naive Bayes</div>
        <div class="acc">{nbm['accuracy']:.1%}</div>
        <div class="acc-label">Accuracy on Test Set</div>
    </div>""", unsafe_allow_html=True)

    lr_trophy = '<div class="trophy-badge">🏆 Winner</div>' if not nb_wins else ''
    lr_cls    = 'winner' if not nb_wins else ''
    col2.markdown(f"""
    <div class="model-card {lr_cls}">
        {lr_trophy}
        <div class="mname">Logistic Regression (Optimized)</div>
        <div class="acc">{lrm['accuracy']:.1%}</div>
        <div class="acc-label">Accuracy on Test Set</div>
    </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    sec("📊 All Metrics Comparison")
    mnames = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    nb_vals = [nbm['accuracy'], nbm['precision'], nbm['recall'], nbm['f1']]
    lr_vals = [lrm['accuracy'], lrm['precision'], lrm['recall'], lrm['f1']]
    fig = go.Figure()
    fig.add_trace(go.Bar(name='Naive Bayes', x=mnames, y=nb_vals,
                         marker_color=MGREY, marker_line=dict(width=0),
                         text=[f'{v:.3f}' for v in nb_vals], textposition='outside',
                         textfont=dict(color='rgba(255,255,255,0.5)', size=11)))
    fig.add_trace(go.Bar(name='Logistic Regression', x=mnames, y=lr_vals,
                         marker_color=WHITE, marker_line=dict(width=0),
                         text=[f'{v:.3f}' for v in lr_vals], textposition='outside',
                         textfont=dict(color='rgba(255,255,255,0.5)', size=11)))
    apply_layout(fig, height=380, barmode='group',
                 yaxis=dict(**LAYOUT_BASE['yaxis'], range=[0, 1.15], title='Score'),
                 legend=dict(x=0.3, y=1.12, orientation='h',
                             bgcolor='rgba(0,0,0,0)',
                             font=dict(color='rgba(255,255,255,0.6)')))
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)
    with col1:
        sec("🎯 Confusion Matrix — Naive Bayes")
        fig = px.imshow(A['nb_cm'], text_auto=True,
                        color_continuous_scale=[[0,'#0a0a0a'],[1,'#ffffff']],
                        x=['Pred Neg', 'Pred Pos'], y=['Actual Neg', 'Actual Pos'])
        fig.update_traces(textfont=dict(color='rgba(0,0,0,0.8)', size=14))
        apply_layout(fig, height=310, coloraxis_showscale=False,
                     margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        sec("📈 ROC Curves")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=A['nb_roc']['fpr'], y=A['nb_roc']['tpr'],
                                 name=f"Naive Bayes (AUC={A['nb_roc']['auc']:.3f})",
                                 line=dict(color=LGREY, width=2.5)))
        fig.add_trace(go.Scatter(x=A['lr_best_roc']['fpr'], y=A['lr_best_roc']['tpr'],
                                 name=f"LR (AUC={A['lr_best_roc']['auc']:.3f})",
                                 line=dict(color=WHITE, width=2.5)))
        fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name='Random',
                                 line=dict(color='rgba(255,255,255,0.18)', dash='dash', width=1.5),
                                 showlegend=True))
        apply_layout(fig, height=310,
                     xaxis=dict(**LAYOUT_BASE['xaxis'], title='False Positive Rate'),
                     yaxis=dict(**LAYOUT_BASE['yaxis'], title='True Positive Rate'))
        st.plotly_chart(fig, use_container_width=True)

    sec("🔤 Top Sentiment Words — LR Coefficients")
    w1, w2 = st.columns(2)
    with w1:
        st.markdown("**✅ Positive Signal Words**")
        pos = A['lr_top_positive'][:15]
        fig = px.bar(x=[p[1] for p in pos], y=[p[0] for p in pos], orientation='h',
                     color_discrete_sequence=[WHITE])
        apply_layout(fig, height=380,
                     yaxis=dict(**LAYOUT_BASE['yaxis'], autorange='reversed', title=''),
                     xaxis=dict(**LAYOUT_BASE['xaxis'], title='Coefficient Weight'))
        st.plotly_chart(fig, use_container_width=True)
    with w2:
        st.markdown("**❌ Negative Signal Words**")
        neg = A['lr_top_negative'][:15]
        fig = px.bar(x=[abs(p[1]) for p in neg], y=[p[0] for p in neg], orientation='h',
                     color_discrete_sequence=[MGREY])
        apply_layout(fig, height=380,
                     yaxis=dict(**LAYOUT_BASE['yaxis'], autorange='reversed', title=''),
                     xaxis=dict(**LAYOUT_BASE['xaxis'], title='|Coefficient Weight|'))
        st.plotly_chart(fig, use_container_width=True)

# ═══════════════════════════════════════════════════════════
# PAGE 5 — OPTIMIZATION LAB
# ═══════════════════════════════════════════════════════════
elif page == "⚙️  Optimization Lab":
    hero("⚙️", "Optimization Lab",
         f"Best: C={A['best_C']}, Penalty={A['best_penalty'].upper()} · 5-Fold CV · Bias-Variance Analysis",
         ["L1 Lasso", "L2 Ridge", "5-Fold CV", "10-Fold CV"])

    sec("🎚️ Regularization Tuning — L1 vs L2")
    note(f"""<b>Best configuration found:</b> C = {A['best_C']}, Penalty = {A['best_penalty'].upper()}<br>
    Low C = strong regularization (high bias / underfitting). High C = weak regularization (high variance / overfitting).
    The optimal C yields maximum generalisation on held-out data.""")

    rdf = A['reg_df']
    t1, t2 = st.tabs(["📈  L2 — Ridge Regularization", "📈  L1 — Lasso Regularization"])
    for tab, pen in [(t1, 'l2'), (t2, 'l1')]:
        with tab:
            r = rdf[rdf['penalty'] == pen]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=r['C'], y=r['train_accuracy'], name='Training',
                                     mode='lines+markers', line=dict(color=LGREY, width=2.5),
                                     marker=dict(size=8)))
            fig.add_trace(go.Scatter(x=r['C'], y=r['test_accuracy'], name='Test / Validation',
                                     mode='lines+markers', line=dict(color=WHITE, width=2.5),
                                     marker=dict(size=8)))
            apply_layout(fig, height=360,
                         xaxis=dict(**LAYOUT_BASE['xaxis'], type='log',
                                    title='Regularization Strength C  (log scale →)'),
                         yaxis=dict(**LAYOUT_BASE['yaxis'], title='Accuracy'))
            st.plotly_chart(fig, use_container_width=True)

    sec("🔄 Cross-Validation Results")
    cv1, cv2 = st.columns([3, 2])
    with cv1:
        cv_data = pd.DataFrame({
            'Fold':     [f'Fold {i+1}' for i in range(5)] * 2,
            'Accuracy': list(A['nb_cv_5fold']) + list(A['lr_cv_5fold']),
            'Model':    ['Naive Bayes'] * 5 + ['Logistic Regression'] * 5,
        })
        fig = px.bar(cv_data, x='Fold', y='Accuracy', color='Model', barmode='group',
                     color_discrete_map={'Naive Bayes': MGREY, 'Logistic Regression': WHITE})
        apply_layout(fig, height=320, title='5-Fold Stratified Cross-Validation',
                     yaxis=dict(**LAYOUT_BASE['yaxis'], range=[0, 1.12], title='Accuracy'),
                     legend=dict(x=0.02, y=1.08, orientation='h',
                                 bgcolor='rgba(0,0,0,0)',
                                 font=dict(color='rgba(255,255,255,0.6)')))
        st.plotly_chart(fig, use_container_width=True)
    with cv2:
        st.markdown("<br>", unsafe_allow_html=True)
        summary = pd.DataFrame({
            'Metric':         ['5-Fold Mean', '5-Fold Std', '10-Fold Mean', '10-Fold Std'],
            'Naive Bayes':    [f"{A['nb_cv_5fold'].mean():.4f}",  f"{A['nb_cv_5fold'].std():.4f}",
                               f"{A['nb_cv_10fold'].mean():.4f}", f"{A['nb_cv_10fold'].std():.4f}"],
            'Logistic Reg':   [f"{A['lr_cv_5fold'].mean():.4f}",  f"{A['lr_cv_5fold'].std():.4f}",
                               f"{A['lr_cv_10fold'].mean():.4f}", f"{A['lr_cv_10fold'].std():.4f}"],
        })
        st.dataframe(summary, use_container_width=True, hide_index=True)
        note("""<b>Interpretation:</b> Lower Std → more stable model.
        NB shows lower variance. Optimized LR achieves higher mean accuracy with good stability.""")

    sec("📈 Bias-Variance Analysis — Learning Curves")
    lt1, lt2, lt3 = st.tabs([
        "🧠  Naive Bayes (High Bias)",
        "📐  LR + Regularization (Balanced)",
        "⚠️  LR No Regularization (High Variance)"
    ])
    configs = [
        (lt1, 'lc_nb',       '📌 High Bias: both curves plateau below peak — simple model, small gap → low variance.'),
        (lt2, 'lc_lr',       '📌 Balanced: train & validation converge at high accuracy — best generalisation sweet spot!'),
        (lt3, 'lc_lr_noreg', '📌 High Variance: training ≈ 1.0 but validation is lower — model memorises noise (overfitting).'),
    ]
    for tab, key, desc in configs:
        with tab:
            lc = A[key]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=lc['train_sizes'], y=lc['train_mean'], name='Training',
                                     mode='lines', line=dict(color=WHITE, width=2.5)))
            fig.add_trace(go.Scatter(x=lc['train_sizes'], y=lc['val_mean'], name='Validation',
                                     mode='lines', line=dict(color=LGREY, width=2.5)))
            # Shaded confidence bands
            fig.add_trace(go.Scatter(
                x=list(lc['train_sizes']) + list(lc['train_sizes'][::-1]),
                y=list(lc['train_mean'] + lc['train_std']) + list((lc['train_mean'] - lc['train_std'])[::-1]),
                fill='toself', fillcolor='rgba(255,255,255,0.04)',
                line=dict(width=0), showlegend=False))
            fig.add_trace(go.Scatter(
                x=list(lc['train_sizes']) + list(lc['train_sizes'][::-1]),
                y=list(lc['val_mean'] + lc['val_std']) + list((lc['val_mean'] - lc['val_std'])[::-1]),
                fill='toself', fillcolor='rgba(180,180,180,0.04)',
                line=dict(width=0), showlegend=False))
            apply_layout(fig, height=360,
                         xaxis=dict(**LAYOUT_BASE['xaxis'], title='Training Set Size'),
                         yaxis=dict(**LAYOUT_BASE['yaxis'], title='Accuracy'))
            st.plotly_chart(fig, use_container_width=True)
            note(desc)

# ═══════════════════════════════════════════════════════════
# PAGE 6 — LIVE PREDICTOR
# ═══════════════════════════════════════════════════════════
elif page == "🔮  Live Predictor":
    hero("🔮", "Live Sentiment Predictor",
         "Enter any product review — receive real-time AI sentiment classification from both models",
         ["Naive Bayes", "Logistic Regression", "Instant Analysis"])

    txt = st.text_area("Enter a product review for analysis:",
                        height=120,
                        placeholder="e.g. 'This dress is absolutely gorgeous! Fits perfectly and the fabric quality is amazing.'")

    model_choice = st.radio("Select Model:", ["Both Models", "Naive Bayes", "Logistic Regression"],
                            horizontal=True)

    if st.button("🔍  Analyze Sentiment", type="primary", use_container_width=True):
        if txt.strip():
            cleaned = preprocess(txt)
            vec = A['tfidf_vectorizer'].transform([cleaned])
            sel = A['feature_selector'].transform(vec)

            results = {}
            if model_choice in ["Both Models", "Naive Bayes"]:
                p = A['nb_model'].predict(sel)[0]
                c = max(A['nb_model'].predict_proba(sel)[0])
                results['Naive Bayes'] = (p, c)
            if model_choice in ["Both Models", "Logistic Regression"]:
                p = A['lr_best_model'].predict(sel)[0]
                c = max(A['lr_best_model'].predict_proba(sel)[0])
                results['Logistic Regression'] = (p, c)

            cols = st.columns(len(results))
            for i, (mname, (pred, conf)) in enumerate(results.items()):
                lbl   = "POSITIVE ✅" if pred == 1 else "NEGATIVE ❌"
                cls   = "pred-pos" if pred == 1 else "pred-neg"
                cols[i].markdown(f"""<div class="{cls}">
                    <div class="pred-model">{mname}</div>
                    <div class="pred-label">{lbl}</div>
                    <div class="pred-conf">Confidence: {conf:.1%}</div>
                </div>""", unsafe_allow_html=True)

            with st.expander("🔤  View Preprocessed Text"):
                st.code(cleaned, language=None)
        else:
            st.warning("⚠️ Please enter a review before running analysis.")

    sec("📝 Sample Reviews — Click to Test")
    samples = [
        ("✅ Positive", "This blouse is absolutely beautiful! Perfect fit and the fabric quality is amazing. I get compliments every time I wear it. Highly recommend!"),
        ("❌ Negative", "Terrible quality. The stitching came undone after first wash. Size runs very small and customer service was no help. Total waste of money."),
        ("✅ Positive", "Love this dress! Runs true to size, very flattering and comfortable for all day wear. The color is vibrant just like in the photos."),
        ("❌ Negative", "Very disappointed. The material feels cheap and nothing like the description. Returning immediately."),
    ]
    cols = st.columns(2)
    for idx, (label, review) in enumerate(samples):
        if cols[idx % 2].button(f"{label}: {review[:72]}…", key=review[:20], use_container_width=True):
            st.session_state['_sample_review'] = review
            st.rerun()

    if '_sample_review' in st.session_state:
        note(f"💬 <b>Loaded sample:</b> {st.session_state['_sample_review'][:120]}…")
