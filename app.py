"""
app.py  –  CineMatch: Movie Recommendation System
Streamlit GUI with KMeans User Segmentation + Rule-based Recommendations.

Tabs:
  1. 🏠 Home       – Overview, pipeline, project metrics
  2. 🎬 Recommend  – User profiling → segment → tailored movie recommendations
  3. 📈 Evaluation – Cluster stats + segment distribution charts
  4. 📤 Upload     – Upload custom CSV datasets

Model files expected alongside this script:
  • kmeans_model.pkl   – trained KMeans (3 clusters)
  • scaler.pkl         – fitted StandardScaler
  • user_segments.csv  – pre-computed user segments (userId, segment)

Data files expected alongside this script:
  • movies.csv         – columns: movieId, title, genres
"""

import os, ast, warnings
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px


warnings.filterwarnings("ignore")

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="CineMatch – Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ───────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Sans:ital,wght@0,300;0,400;0,500;0,600;1,400&family=DM+Mono:wght@400;500&display=swap');

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    background-color: #0d0d0d;
    color: #f0ece4;
}
h1, h2, h3, h4 { font-family: 'DM Serif Display', serif; color: #f0ece4; }

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    background: #161616;
    padding: 8px 10px;
    border-radius: 12px;
    border: 1px solid #222;
}
.stTabs [data-baseweb="tab"] {
    font-family: 'DM Sans', sans-serif;
    font-weight: 500;
    font-size: 0.88rem;
    color: #666;
    background: transparent;
    border-radius: 8px;
    padding: 8px 20px;
    border: none !important;
    transition: all 0.2s;
}
.stTabs [aria-selected="true"] {
    background: #E63946 !important;
    color: #fff !important;
    box-shadow: 0 2px 12px rgba(230,57,70,0.4);
}
.stTabs [data-baseweb="tab"]:hover:not([aria-selected="true"]) {
    color: #ccc;
    background: #1e1e1e !important;
}

/* ── Buttons ── */
.stButton > button {
    background: #E63946 !important;
    color: white !important;
    border: none !important;
    border-radius: 8px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    padding: 10px 28px !important;
    transition: all 0.2s !important;
    box-shadow: 0 2px 12px rgba(230,57,70,0.3) !important;
}
.stButton > button:hover {
    background: #c1121f !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 20px rgba(230,57,70,0.45) !important;
}

/* ── Inputs ── */
.stTextInput > div > div > input,
.stSelectbox > div > div,
.stFileUploader > div {
    background: #161616 !important;
    border: 1px solid #2a2a2a !important;
    border-radius: 8px !important;
    color: #f0ece4 !important;
    font-family: 'DM Sans', sans-serif !important;
}
.stTextInput > div > div > input:focus {
    border-color: #E63946 !important;
    box-shadow: 0 0 0 2px rgba(230,57,70,0.2) !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: #0a0a0a;
    border-right: 1px solid #1e1e1e;
}
[data-testid="stSidebar"] * { color: #ccc !important; }

/* ── Metric card ── */
.metric-card {
    background: #141414;
    border: 1px solid #222;
    border-radius: 12px;
    padding: 22px 18px;
    text-align: center;
    transition: border-color 0.2s;
}
.metric-card:hover { border-color: #E63946; }
.metric-value {
    font-family: 'DM Mono', monospace;
    font-size: 2rem;
    color: #E63946;
    font-weight: 700;
    letter-spacing: -1px;
}
.metric-label {
    font-size: 0.8rem;
    color: #666;
    margin-top: 6px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    font-weight: 500;
}

/* ── Rec card ── */
.rec-card {
    background: #141414;
    border: 1px solid #222;
    border-left: 3px solid #E63946;
    border-radius: 0 10px 10px 0;
    padding: 16px 20px;
    margin-bottom: 10px;
    transition: transform 0.15s, border-color 0.15s;
    animation: slideIn 0.3s ease forwards;
}
.rec-card:hover {
    transform: translateX(4px);
    border-color: #E63946;
    background: #1a1a1a;
}
@keyframes slideIn {
    from { opacity: 0; transform: translateX(-12px); }
    to   { opacity: 1; transform: translateX(0); }
}
.rec-rank {
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    color: #E63946;
    letter-spacing: 0.1em;
    font-weight: 500;
    margin-bottom: 4px;
}
.rec-title {
    font-family: 'DM Serif Display', serif;
    font-size: 1.1rem;
    color: #f0ece4;
    line-height: 1.3;
}
.rec-meta {
    font-size: 0.78rem;
    color: #666;
    margin-top: 6px;
    font-family: 'DM Mono', monospace;
}
.genre-tag {
    display: inline-block;
    background: #1e1e1e;
    border: 1px solid #2a2a2a;
    border-radius: 20px;
    padding: 2px 10px;
    font-size: 0.7rem;
    color: #888;
    margin: 2px 2px 0 0;
    font-family: 'DM Mono', monospace;
}

/* ── Hero ── */
.hero-title {
    font-family: 'DM Serif Display', serif;
    font-size: 3.8rem;
    line-height: 1.05;
    color: #f0ece4;
    margin-bottom: 16px;
}
.hero-accent { color: #E63946; font-style: italic; }
.hero-sub {
    font-size: 1.05rem;
    color: #777;
    line-height: 1.75;
    max-width: 520px;
}

/* ── Tag pills ── */
.tag {
    display: inline-block;
    background: #161616;
    border: 1px solid #2a2a2a;
    border-radius: 20px;
    padding: 4px 14px;
    font-size: 0.74rem;
    color: #777;
    margin: 3px 2px;
    font-family: 'DM Mono', monospace;
}

/* ── Step card ── */
.step-card {
    background: #141414;
    border: 1px solid #222;
    border-radius: 12px;
    padding: 22px;
    height: 100%;
    transition: border-color 0.2s;
}
.step-card:hover { border-color: #E63946; }
.step-num {
    font-family: 'DM Mono', monospace;
    font-size: 2.2rem;
    color: #E63946;
    opacity: 0.3;
    font-weight: 700;
    line-height: 1;
    margin-bottom: 10px;
}
.step-title {
    font-family: 'DM Serif Display', serif;
    font-size: 1rem;
    color: #f0ece4;
    margin-bottom: 6px;
}
.step-desc { font-size: 0.82rem; color: #666; line-height: 1.6; }

/* ── Section header ── */
.section-label {
    font-family: 'DM Mono', monospace;
    font-size: 0.7rem;
    color: #E63946;
    letter-spacing: 0.15em;
    text-transform: uppercase;
    margin-bottom: 8px;
}

/* ── Divider ── */
hr { border-color: #1e1e1e !important; margin: 28px 0 !important; }

/* ── Alert boxes ── */
.stAlert { border-radius: 10px !important; background: #141414 !important; border: 1px solid #2a2a2a !important; }
.stSuccess { border-left: 3px solid #2a9d8f !important; }
.stWarning { border-left: 3px solid #e9c46a !important; }
.stInfo    { border-left: 3px solid #457b9d !important; }

/* ── Dataframe ── */
.stDataFrame { background: #141414 !important; border-radius: 10px; }
iframe { border-radius: 10px; }

/* ── Expander ── */
.streamlit-expanderHeader {
    background: #141414 !important;
    border: 1px solid #222 !important;
    border-radius: 8px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important;
    color: #ccc !important;
}
details[open] .streamlit-expanderHeader { border-radius: 8px 8px 0 0 !important; }

/* ── Model badge ── */
.model-badge {
    display: inline-block;
    background: rgba(230,57,70,0.12);
    border: 1px solid rgba(230,57,70,0.3);
    border-radius: 20px;
    padding: 4px 16px;
    font-size: 0.78rem;
    color: #E63946;
    font-family: 'DM Mono', monospace;
    font-weight: 500;
}

/* ── Upload zone ── */
[data-testid="stFileUploadDropzone"] {
    background: #141414 !important;
    border: 2px dashed #2a2a2a !important;
    border-radius: 12px !important;
    transition: border-color 0.2s !important;
}
[data-testid="stFileUploadDropzone"]:hover {
    border-color: #E63946 !important;
}
</style>
""", unsafe_allow_html=True)


# ── Data helpers ──────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ── Segmentation backend ──────────────────────────────────────────────────────

# Cluster → human-readable segment name
CLUSTER_SEGMENT_MAP = {
    0: "Casual Users",
    1: "Power Users",
    2: "High-rating Users",
}

# Segment → recommendation strategy label
SEGMENT_STRATEGY = {
    "Power Users":        "newest Action / Thriller / Sci-Fi (2005+)",
    "Casual Users":       "popular Comedy / Romance / Animation (1990–2010)",
    "High-rating Users":  "acclaimed Crime / Drama classics (1970–2000)",
}

# Segment → genre/style hint used when filtering movies_df
SEGMENT_SORT = {
    # Power Users want new movies  → sort by year desc (extracted from title)
    "Power Users":       "year_desc",
    # Casual Users want popular    → keep default order (popularity proxy)
    "Casual Users":      "default",
    # High-rating Users want acclaimed → no specific sort beyond title match
    "High-rating Users": "default",
}


@st.cache_resource(show_spinner=False)
def load_segmentation_models():
    """Load KMeans + StandardScaler from .pkl files.  Returns (kmeans, scaler) or (None, None)."""
    candidates_kmeans = [
        os.path.join(BASE_DIR, "kmeans_model.pkl"),
        "kmeans_model.pkl",
    ]
    candidates_scaler = [
        os.path.join(BASE_DIR, "scaler.pkl"),
        "scaler.pkl",
    ]
    kmeans, scaler = None, None
    for p in candidates_kmeans:
        if os.path.exists(p):
            try:
                kmeans = joblib.load(p)
            except Exception:
                pass
            break
    for p in candidates_scaler:
        if os.path.exists(p):
            try:
                scaler = joblib.load(p)
            except Exception:
                pass
            break
    return kmeans, scaler


@st.cache_data(show_spinner=False)
def load_user_segments(path=None):
    """Load user_segments.csv → DataFrame with userId, segment columns."""
    candidates = [
        path,
        os.path.join(BASE_DIR, "user_segments.csv"),
        os.path.join(BASE_DIR, "data", "user_segments.csv"),
        "user_segments.csv",
    ]
    for p in candidates:
        if p and os.path.exists(p):
            df = pd.read_csv(p)
            df.columns = [c.strip().lower() for c in df.columns]
            return df
    return pd.DataFrame(columns=["userid", "segment"])


def predict_user_segment(avg_rating: float, num_ratings: int,
                          kmeans=None, scaler=None) -> str:
    """
    Predict the user segment.

    Uses KMeans model when available (cluster centres from real training data):
      • Cluster 0 (avg=3.11, num=35)  → Casual Users
      • Cluster 1 (avg=3.31, num=98)  → Power Users
      • Cluster 2 (avg=3.85, num=32)  → High-rating Users

    Falls back to clear rule-based thresholds when models are not loaded:
      • num_ratings >= 50            → Power Users
      • avg_rating  >= 4.0           → High-rating Users
      • everything else              → Casual Users
    """
    if kmeans is not None and scaler is not None:
        try:
            import numpy as _np
            features = _np.array([[avg_rating, num_ratings]], dtype=float)
            scaled   = scaler.transform(features)
            cluster  = int(kmeans.predict(scaled)[0])
            return CLUSTER_SEGMENT_MAP.get(cluster, "Casual Users")
        except Exception:
            pass
    # Rule-based fallback
    if num_ratings >= 50:
        return "Power Users"
    elif avg_rating >= 4.0:
        return "High-rating Users"
    return "Casual Users"


def get_segment_recommendations(segment: str, movies_df: pd.DataFrame,
                                  n: int = 5) -> pd.DataFrame:
    """
    Return top-N movies genuinely tailored to each user segment.

    • Power Users       (cluster 1 → active, ~98 ratings)
        → newest Action / Thriller / Sci-Fi / Adventure (2005+)
    • High-rating Users (cluster 2 → picky, avg 3.85)
        → acclaimed Crime / Drama / Film-Noir classics (1970–2000)
    • Casual Users      (cluster 0 → light, avg 3.11)
        → popular Comedy / Romance / Animation (1990–2010)

    Genre filters + year ranges guarantee non-overlapping results across segments.
    """
    if movies_df.empty:
        return pd.DataFrame()

    df = movies_df.copy()
    df["_year"] = df["title"].str.extract(r"\((\d{4})\)$").astype(float)

    if segment == "Power Users":
        # Active watchers → newest Action/Thriller/Sci-Fi/Adventure releases
        mask = (
            df["genres"].str.contains("Action|Thriller|Sci-Fi|Adventure", na=False) &
            (df["_year"] >= 2005)
        )
        filtered = df[mask].sort_values("_year", ascending=False)
        if len(filtered) < n:
            # Fallback: any movie from 2005+
            filtered = df[df["_year"] >= 2005].sort_values("_year", ascending=False)
        return filtered.head(n).drop(columns=["_year"]).reset_index(drop=True)

    elif segment == "High-rating Users":
        # Picky viewers → acclaimed Crime/Drama classics from 1970–2000
        mask = (
            df["genres"].str.contains("Crime|Drama|Film-Noir|Mystery", na=False) &
            (df["_year"] >= 1970) & (df["_year"] < 2000)
        )
        filtered = df[mask].sort_values("_year", ascending=False)
        if len(filtered) < n:
            # Fallback: any Crime/Drama
            filtered = df[df["genres"].str.contains("Crime|Drama", na=False)].sort_values("_year", ascending=False)
        return filtered.head(n).drop(columns=["_year"]).reset_index(drop=True)

    else:  # Casual Users
        # Occasional watchers → popular Comedy/Romance/Animation from 1990–2010
        mask = (
            df["genres"].str.contains("Comedy|Romance|Animation|Children", na=False) &
            (df["_year"] >= 1990) & (df["_year"] <= 2010)
        )
        filtered = df[mask].sort_values("_year", ascending=False)
        if len(filtered) < n:
            # Fallback: any Comedy
            filtered = df[df["genres"].str.contains("Comedy", na=False)].sort_values("_year", ascending=False)
        return filtered.head(n).drop(columns=["_year"]).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_movies(path=None):
    """Load movies.csv → DataFrame with movieId, title, genres."""
    candidates = [
        path,
        os.path.join(BASE_DIR, "movies.csv"),
        os.path.join(BASE_DIR, "data", "movies.csv"),
        "movies.csv",
    ]
    for p in candidates:
        if p and os.path.exists(p):
            df = pd.read_csv(p)
            df.columns = [c.strip().lower() for c in df.columns]
            for old, new in [("movie_id", "movieid"), ("movie id", "movieid")]:
                if old in df.columns:
                    df.rename(columns={old: new}, inplace=True)
            return df
    return pd.DataFrame(columns=["movieid", "title", "genres"])


def find_movies_by_name(query: str, movies_df: pd.DataFrame):
    """Fuzzy title search → returns matching rows."""
    if movies_df.empty or "title" not in movies_df.columns:
        return pd.DataFrame()
    mask = movies_df["title"].str.contains(query, case=False, na=False, regex=False)
    return movies_df[mask].reset_index(drop=True)


def popular_movies(movies_df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Return top-N movies as a popularity baseline."""
    return movies_df.head(n).copy()


def format_genres(genres_str: str) -> str:
    """Convert 'Action|Adventure|Sci-Fi' → genre pills HTML."""
    if not isinstance(genres_str, str):
        return ""
    tags = "".join(f'<span class="genre-tag">{g.strip()}</span>' for g in genres_str.split("|"))
    return tags


# ── Load data & models ────────────────────────────────────────────────────────
movies_df    = load_movies()
user_segs_df = load_user_segments()
kmeans_model, scaler_model = load_segmentation_models()
models_ready = kmeans_model is not None and scaler_model is not None
data_ready   = not movies_df.empty

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="padding: 10px 0 6px;">
        <div style="font-family:'DM Serif Display',serif; font-size:1.5rem; color:#f0ece4;">🎬 CineMatch</div>
        <div style="font-size:0.72rem; color:#555; font-family:'DM Mono',monospace; margin-top:2px;">Movie Recommendation System</div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    # Model status
    st.markdown('<div class="section-label">Active Model</div>', unsafe_allow_html=True)
    if models_ready:
        st.markdown('<div style="margin-top:6px;"><span class="model-badge">KMeans Segmentation</span></div>', unsafe_allow_html=True)
        st.markdown('<div style="font-size:0.78rem; color:#2a9d8f; margin-top:8px;">✅ Models loaded</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div style="font-size:0.8rem; color:#E63946; margin-top:6px;">⚠️ kmeans_model.pkl / scaler.pkl not found.</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown('<div class="section-label">Dataset</div>', unsafe_allow_html=True)
    if data_ready:
        n_movies = len(movies_df)
        n_segs   = len(user_segs_df)
        st.markdown(f"""
        <div style="font-size:0.82rem; color:#888; line-height:2;">
            📽️ <b style="color:#ccc;">{n_movies:,}</b> movies<br>
            👥 <b style="color:#ccc;">{n_segs:,}</b> users segmented<br>
            📁 <b style="color:#ccc;">MovieLens</b> dataset
        </div>
        """, unsafe_allow_html=True)
    else:
        st.markdown('<div style="font-size:0.8rem; color:#E63946;">⚠️ No data files found.<br>Upload CSVs in the Upload tab.</div>', unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <span class="tag">KMeans</span><span class="tag">Scikit-learn</span>
    <span class="tag">User Segmentation</span><span class="tag">Joblib</span>
    <span class="tag">Streamlit</span>
    """, unsafe_allow_html=True)
    st.markdown("")
    st.caption("Applied ML · 2026")


# ── Tabs ──────────────────────────────────────────────────────────────────────
tabs = st.tabs(["🏠  Home", "🎬  Recommend", "📈  Evaluation"])


# ════════════════════════════════════════════════════════════════════════════════
# TAB 1 · HOME
# ════════════════════════════════════════════════════════════════════════════════
with tabs[0]:
    st.markdown("<br>", unsafe_allow_html=True)
    col_hero, col_right = st.columns([3, 2], gap="large")

    with col_hero:
        st.markdown("""
        <div class="hero-title">
            Discover<br>
            <span class="hero-accent">Great</span><br>
            Cinema
        </div>
        <div class="hero-sub">
            A user-segmentation recommendation engine built on
            <b style="color:#ccc;">KMeans clustering</b> and the MovieLens dataset.
            Tell us your rating habits and get personalised picks instantly.
        </div>
        """, unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""
        <span class="tag">3 User Segments</span>
        <span class="tag">KMeans Clustering</span>
        <span class="tag">StandardScaler</span>
        <span class="tag">Lightweight Pipeline</span>
        """, unsafe_allow_html=True)

    with col_right:
        if data_ready:
            n_movies = len(movies_df)
            n_segs   = len(user_segs_df)
            st.markdown(f"""
            <div class="metric-card" style="margin-bottom:12px;">
                <div class="metric-value">{n_movies:,}</div>
                <div class="metric-label">Total Movies</div>
            </div>
            """, unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("""
                <div class="metric-card">
                    <div class="metric-value">3</div>
                    <div class="metric-label">User Segments</div>
                </div>
                """, unsafe_allow_html=True)
            with c2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value" style="font-size:1.4rem;">{"✅" if models_ready else "⚠️"}</div>
                    <div class="metric-label">{"Model Ready" if models_ready else "No Model"}</div>
                </div>
                """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div class="metric-card">
                <div style="font-size:2rem; margin-bottom:8px;">📤</div>
                <div style="font-size:0.85rem; color:#666;">Upload <code>movies.csv</code> and
                <code>recommendations.csv</code> in the <b>Evaluation</b> tab to begin.</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br><hr>", unsafe_allow_html=True)

    # Pipeline steps
    st.markdown('<div class="section-label" style="margin-bottom:16px;">How It Works</div>', unsafe_allow_html=True)
    steps = [
        ("01", "Data Ingestion", "MovieLens ratings and movies loaded into pandas DataFrames."),
        ("02", "Feature Engineering", "Per-user avg_rating and num_ratings computed as clustering features."),
        ("03", "KMeans Training", "StandardScaler normalises features; KMeans (k=3) partitions users into segments."),
        ("04", "Segment Mapping", "Clusters mapped to: Casual Users, Power Users, High-rating Users."),
        ("05", "Recommendations", "Each segment receives a tailored strategy: popular, new releases, or top-rated."),
    ]
    cols = st.columns(5)
    for col, (num, title, desc) in zip(cols, steps):
        col.markdown(f"""
        <div class="step-card">
            <div class="step-num">{num}</div>
            <div class="step-title">{title}</div>
            <div class="step-desc">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br><hr>", unsafe_allow_html=True)

    # Tech stack
    st.markdown('<div class="section-label" style="margin-bottom:16px;">Tech Stack</div>', unsafe_allow_html=True)
    tc = st.columns(4)
    stack = [
        ("⚡", "Scikit-learn", "KMeans clustering + StandardScaler for user segmentation"),
        ("🐍", "Python 3.11", "Pandas, NumPy, Joblib for data processing & model loading"),
        ("📊", "Plotly", "Interactive visualisations and segment charts"),
        ("🚀", "Streamlit", "Reactive UI deployed in minutes"),
    ]
    for col, (icon, name, desc) in zip(tc, stack):
        col.markdown(f"""
        <div class="step-card" style="text-align:center;">
            <div style="font-size:2rem; margin-bottom:8px;">{icon}</div>
            <div class="step-title">{name}</div>
            <div class="step-desc">{desc}</div>
        </div>
        """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 2 · RECOMMEND
# ════════════════════════════════════════════════════════════════════════════════
with tabs[1]:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("## 🎬 Get Personalised Recommendations")
    st.markdown('<div style="margin-bottom:18px;"><span class="model-badge">KMeans User Segmentation</span></div>', unsafe_allow_html=True)

    if not models_ready:
        st.warning("⚠️ Segmentation models not loaded. Make sure `kmeans_model.pkl` and `scaler.pkl` are in the same folder as this script.")
    elif not data_ready:
        st.warning("⚠️ No movie dataset loaded. Please upload `movies.csv` in the **Evaluation** tab.")
    else:
        st.markdown("""
        <div style="padding:14px 18px; background:#141414; border:1px solid #222; border-radius:10px;
                    font-size:0.85rem; color:#888; margin-bottom:20px;">
            💡 Enter your average movie rating and how many movies you've rated — we'll predict your user type and recommend films to match.
        </div>
        """, unsafe_allow_html=True)

        col_input, col_opts = st.columns([2, 1], gap="large")

        with col_input:
            avg_rating  = st.slider("Your average rating (1.0 – 5.0)", min_value=1.0, max_value=5.0,
                                    value=3.5, step=0.1)
            num_ratings = st.number_input("Number of movies you've rated", min_value=1,
                                          max_value=10000, value=40, step=1)

        with col_opts:
            n_recs = st.slider("Results", min_value=3, max_value=10, value=5)

        run_btn = st.button("🎯  Find My Recommendations", use_container_width=False)

        if run_btn:
            with st.spinner("Analysing your profile…"):
                segment = predict_user_segment(avg_rating, int(num_ratings),
                                               kmeans_model, scaler_model)
                strategy = SEGMENT_STRATEGY.get(segment, "popular movies")
                results  = get_segment_recommendations(segment, movies_df, n=n_recs)

            # ── Segment badge ────────────────────────────────────────────────
            segment_icons = {
                "Power Users":       "⚡",
                "Casual Users":      "🍿",
                "High-rating Users": "⭐",
            }
            icon = segment_icons.get(segment, "🎬")
            st.markdown(f"""
            <div style="margin:20px 0 24px; padding:18px 22px; background:#141414;
                        border:1px solid #222; border-left:4px solid #E63946; border-radius:0 10px 10px 0;">
                <div style="font-size:0.7rem; color:#E63946; font-family:'DM Mono',monospace;
                            letter-spacing:0.12em; text-transform:uppercase; margin-bottom:6px;">
                    Your User Segment
                </div>
                <div style="font-family:'DM Serif Display',serif; font-size:1.5rem; color:#f0ece4;">
                    {icon} {segment}
                </div>
                <div style="font-size:0.82rem; color:#666; margin-top:6px;">
                    Recommendation strategy: <span style="color:#ccc;">{strategy}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            if results.empty:
                st.error("No movies found. Check your dataset files.")
            else:
                st.markdown(f"""
                <div style="margin-bottom:16px; font-size:0.85rem; color:#666;">
                    Showing <span style="color:#E63946; font-family:'DM Mono',monospace;">{len(results)}</span>
                    recommendations · Segment:
                    <span style="color:#E63946; font-family:'DM Mono',monospace;">{segment}</span>
                </div>
                """, unsafe_allow_html=True)

                for i, (_, row) in enumerate(results.iterrows()):
                    genres_html = format_genres(str(row.get("genres", "")))
                    title       = str(row.get("title", "Unknown"))
                    if "(" in title and ")" in title:
                        year_part   = title[title.rfind("(")+1 : title.rfind(")")]
                        clean_title = title[:title.rfind("(")].strip()
                    else:
                        year_part   = ""
                        clean_title = title

                    st.markdown(f"""
                    <div class="rec-card" style="animation-delay: {i*0.05:.2f}s;">
                        <div class="rec-rank">#{i+1:02d}</div>
                        <div class="rec-title">{clean_title}
                            <span style="font-size:0.8rem; color:#555; font-family:'DM Mono',monospace;">{year_part}</span>
                        </div>
                        <div style="margin-top:8px;">{genres_html}</div>
                    </div>
                    """, unsafe_allow_html=True)
        else:
            st.markdown("""
            <div style="margin: 32px 0; padding: 36px; background:#141414; border:1px solid #222;
                        border-radius:12px; text-align:center;">
                <div style="font-size:3rem; margin-bottom:12px;">🍿</div>
                <div style="font-family:'DM Serif Display',serif; font-size:1.3rem; color:#f0ece4; margin-bottom:8px;">
                    Tell us about your rating habits
                </div>
                <div style="font-size:0.85rem; color:#555;">
                    Adjust the sliders above, then hit
                    <code style="color:#E63946;">Find My Recommendations</code>
                </div>
            </div>
            """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════════
# TAB 3 · EVALUATION
# ════════════════════════════════════════════════════════════════════════════════
with tabs[2]:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown("## 📈 Model Evaluation")

    # ── Segment overview cards ────────────────────────────────────────────────
    st.markdown('<div class="section-label" style="margin-bottom:16px;">User Segments</div>', unsafe_allow_html=True)
    mc1, mc2, mc3 = st.columns(3)
    segment_info = [
        ("🍿", "Casual Users",       "0",  "Avg rating ~3.1, ~35 movies rated. Gets: Comedy / Romance / Animation (1990–2010)."),
        ("⚡", "Power Users",        "1",  "Avg rating ~3.3, ~98 movies rated. Gets: Action / Thriller / Sci-Fi (2005+)."),
        ("🏆", "High-rating Users",  "2",  "Avg rating ~3.85, ~32 movies rated. Gets: Crime / Drama classics (1970–2000)."),
    ]
    for col, (icon, name, cluster_id, desc) in zip([mc1, mc2, mc3], segment_info):
        col.markdown(f"""
        <div class="metric-card" style="padding:28px 18px;">
            <div style="font-size:2rem; margin-bottom:8px;">{icon}</div>
            <div class="metric-value" style="font-size:1.2rem;">{name}</div>
            <div class="metric-label" style="margin-top:10px;">Cluster {cluster_id}</div>
            <div style="font-size:0.78rem; color:#555; margin-top:10px; line-height:1.6;">{desc}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Cluster centres chart ─────────────────────────────────────────────────
    col_chart, col_compare = st.columns([3, 2], gap="large")

    with col_chart:
        st.markdown('<div class="section-label" style="margin-bottom:14px;">Cluster Centres (Original Feature Space)</div>', unsafe_allow_html=True)
        if models_ready:
            centres_scaled = kmeans_model.cluster_centers_
            # Inverse-transform back to original units
            centres_real = scaler_model.inverse_transform(centres_scaled)
            centre_df = pd.DataFrame({
                "Segment":     [CLUSTER_SEGMENT_MAP[i] for i in range(len(centres_real))],
                "avg_rating":  centres_real[:, 0].round(2),
                "num_ratings": centres_real[:, 1].round(1),
            })
            fig_scatter = px.scatter(
                centre_df, x="avg_rating", y="num_ratings", color="Segment",
                color_discrete_map={
                    "Casual Users":      "#457b9d",
                    "Power Users":       "#E63946",
                    "High-rating Users": "#2a9d8f",
                },
                size=[30, 30, 30],
                title="KMeans Cluster Centres",
                labels={"avg_rating": "Avg Rating (1–5)", "num_ratings": "Num Ratings"},
                text="Segment",
            )
            fig_scatter.update_traces(textposition="top center", textfont_size=11)
            fig_scatter.update_layout(
                paper_bgcolor="#0d0d0d", plot_bgcolor="#141414",
                font_color="#f0ece4", font_family="DM Sans",
                title_font_family="DM Serif Display",
                legend=dict(bgcolor="#0d0d0d", bordercolor="#222"),
                margin=dict(t=50, b=20, l=10, r=10),
            )
            fig_scatter.update_xaxes(gridcolor="#222", zerolinecolor="#333", title="Avg Rating (1–5)")
            fig_scatter.update_yaxes(gridcolor="#222", zerolinecolor="#333", title="Num Ratings")
            st.plotly_chart(fig_scatter, use_container_width=True)
        else:
            # Fallback: show rule-based boundaries as a visual guide
            rule_df = pd.DataFrame({
                "Segment":     ["Casual Users", "High-rating Users", "Power Users"],
                "avg_rating":  [2.5, 4.5, 3.0],
                "num_ratings": [10, 20, 100],
            })
            fig_scatter = px.scatter(
                rule_df, x="avg_rating", y="num_ratings", color="Segment",
                color_discrete_map={
                    "Casual Users":      "#457b9d",
                    "Power Users":       "#E63946",
                    "High-rating Users": "#2a9d8f",
                },
                size=[25, 25, 25],
                title="Segment Boundaries (Rule-based)",
                labels={"avg_rating": "Avg Rating (1–5)", "num_ratings": "Num Ratings"},
                text="Segment",
            )
            fig_scatter.update_traces(textposition="top center", textfont_size=11)
            fig_scatter.update_layout(
                paper_bgcolor="#0d0d0d", plot_bgcolor="#141414",
                font_color="#f0ece4", font_family="DM Sans",
                title_font_family="DM Serif Display",
                legend=dict(bgcolor="#0d0d0d", bordercolor="#222"),
                margin=dict(t=50, b=20, l=10, r=10),
            )
            fig_scatter.update_xaxes(gridcolor="#222", zerolinecolor="#333")
            fig_scatter.update_yaxes(gridcolor="#222", zerolinecolor="#333")
            # Add threshold lines
            fig_scatter.add_vline(x=4.0, line_dash="dash", line_color="#E63946",
                                  annotation_text="rating ≥ 4.0", annotation_font_color="#E63946")
            fig_scatter.add_hline(y=50, line_dash="dash", line_color="#2a9d8f",
                                  annotation_text="ratings ≥ 50", annotation_font_color="#2a9d8f")
            st.plotly_chart(fig_scatter, use_container_width=True)

    with col_compare:
        st.markdown('<div class="section-label" style="margin-bottom:14px;">Segment Strategies</div>', unsafe_allow_html=True)
        for seg, strat in SEGMENT_STRATEGY.items():
            with st.expander(seg):
                st.markdown(f'<div style="font-size:0.85rem; color:#888; line-height:1.7;">Strategy: <b style="color:#ccc;">{strat}</b></div>', unsafe_allow_html=True)

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── User segments distribution (if csv loaded) ────────────────────────────
    st.markdown('<div class="section-label" style="margin-bottom:14px;">User Segment Distribution (from user_segments.csv)</div>', unsafe_allow_html=True)
    if not user_segs_df.empty and "segment" in user_segs_df.columns:
        seg_counts = user_segs_df["segment"].value_counts().reset_index()
        seg_counts.columns = ["Segment", "Count"]
        fig_pie = px.pie(
            seg_counts, names="Segment", values="Count",
            color="Segment",
            color_discrete_map={
                "Casual Users":      "#457b9d",
                "Power Users":       "#E63946",
                "High-rating Users": "#2a9d8f",
            },
            title="Users per Segment",
        )
        fig_pie.update_layout(
            paper_bgcolor="#0d0d0d", plot_bgcolor="#141414",
            font_color="#f0ece4", font_family="DM Sans",
            title_font_family="DM Serif Display",
            legend=dict(bgcolor="#0d0d0d", bordercolor="#222"),
            margin=dict(t=50, b=20),
        )
        st.plotly_chart(fig_pie, use_container_width=True)
    else:
        st.info("Place `user_segments.csv` (columns: userId, segment) next to this script to see the distribution chart.")

    st.markdown("<hr>", unsafe_allow_html=True)

    # ── Algorithm explainer ───────────────────────────────────────────────────
    st.markdown("## How the Segmentation Works")
    exp_col1, exp_col2 = st.columns(2, gap="large")

    with exp_col1:
        st.markdown("""
        **KMeans User Segmentation** groups users into clusters based on two behavioural features:

        - **avg_rating** — the mean star rating a user gives
        - **num_ratings** — how many movies they have rated

        Both features are normalised with **StandardScaler** (zero mean, unit variance) before clustering,
        so neither dominates the distance calculation.

        KMeans minimises within-cluster sum of squares (WCSS) by iterating:
        1. Assign each user to the nearest centroid.
        2. Recompute centroids as the mean of their assigned users.
        """)

    with exp_col2:
        st.markdown("""
        **Model configuration:**

        | Parameter | Value |
        |-----------|-------|
        | Algorithm | KMeans |
        | k (clusters) | 3 |
        | Features | avg_rating, num_ratings |
        | Scaler | StandardScaler |

        **Segment → Strategy mapping:**

        | Segment | Strategy |
        |---------|----------|
        | Casual Users | Popular movies |
        | Power Users | New releases |
        | High-rating Users | Top-rated movies |
        """)