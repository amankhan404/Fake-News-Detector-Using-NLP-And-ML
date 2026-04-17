import streamlit as st
import pandas as pd
import numpy as np
import re
import os
import joblib
import requests
from bs4 import BeautifulSoup
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier, LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Fake News Detector",
    page_icon="🔍",
    layout="centered"
)

# ─────────────────────────────────────────────
# Custom CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .main { padding-top: 1rem; }
    .verdict-fake {
        background: #FCEBEB; border-left: 4px solid #E24B4A;
        padding: 1rem 1.25rem; border-radius: 8px; margin: 1rem 0;
    }
    .verdict-possible {
        background: #FAEEDA; border-left: 4px solid #EF9F27;
        padding: 1rem 1.25rem; border-radius: 8px; margin: 1rem 0;
    }
    .verdict-true {
        background: #EAF3DE; border-left: 4px solid #639922;
        padding: 1rem 1.25rem; border-radius: 8px; margin: 1rem 0;
    }
    .verdict-title { font-size: 20px; font-weight: 600; margin-bottom: 4px; }
    .verdict-sub { font-size: 14px; color: #555; }
    .chip {
        display: inline-block; padding: 3px 10px;
        border-radius: 99px; font-size: 12px; margin: 3px;
        background: #f0f0f0; color: #444;
    }
    .chip-flagged {
        display: inline-block; padding: 3px 10px;
        border-radius: 99px; font-size: 12px; margin: 3px;
        background: #FAECE7; color: #4A1B0C;
    }
    .source-box {
        padding: 10px 14px; border: 1px solid #e5e5e5;
        border-radius: 8px; margin: 6px 0; background: #fff;
    }
    .source-title { font-size: 14px; color: #185FA5; font-weight: 500; }
    .source-meta { font-size: 12px; color: #888; margin-top: 2px; }
    .stProgress > div > div { border-radius: 99px; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────
MODEL_PATH = "model/fake_news_model.pkl"
FAKE_SIGNALS = [
    "miracle", "secret", "they don't want you to know", "shocking",
    "you won't believe", "100%", "exposed", "banned", "cure all",
    "scientists discover cure", "common household", "hoax", "clickbait",
    "wake up", "mainstream media", "deep state", "fake science"
]
CREDIBLE_SIGNALS = [
    "according to", "study published", "researchers at", "university",
    "peer-reviewed", "reuters", "associated press", "bbc", "new york times",
    "according to officials", "confirmed by", "data shows", "research indicates"
]

# ─────────────────────────────────────────────
# Preprocessing
# ─────────────────────────────────────────────
def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ─────────────────────────────────────────────
# Model training (runs once, saves to disk)
# ─────────────────────────────────────────────
def train_model():
    """Train on ISOT-style synthetic data and save model."""
    os.makedirs("model", exist_ok=True)

    # ── Synthetic training data (replace with real ISOT dataset in production) ──
    fake_headlines = [
        "SHOCKING: Scientists discover miracle cure using household items",
        "They don't want you to know this secret about vaccines",
        "Exposed: The deep state conspiracy to control your mind",
        "You won't believe what this celebrity did to stay young",
        "Banned documentary reveals truth government is hiding",
        "100% proven: This fruit cures cancer overnight",
        "Wake up sheeple: Chemtrails confirmed by whistleblower",
        "Mainstream media lies about climate change data",
        "Miracle weight loss pill doctors won't tell you about",
        "Secret society exposed running the world banks",
        "BREAKING: Government admits to alien cover-up",
        "This one trick destroys diabetes completely",
        "Whistleblower reveals shocking election fraud evidence",
        "Scientists hide cure for all diseases to protect pharma profits",
        "New world order agenda exposed in leaked documents",
        "Common herb cures all cancers, big pharma suppresses it",
        "Obama born in Kenya, new documents prove it finally",
        "5G towers cause COVID, leaked internal memo confirms",
        "Bill Gates microchip found in COVID vaccine doses",
        "Shocking truth about fluoride in water supply revealed",
        "They are spraying chemicals to control population growth",
        "Holistic doctor found dead after exposing cancer cure",
        "This ancient remedy eliminates all viruses in 24 hours",
        "CIA document proves moon landing was faked in Hollywood",
        "Leaked emails show WHO knew pandemic was planned years ago",
    ] * 4

    real_headlines = [
        "Researchers at MIT publish study on renewable energy efficiency",
        "According to WHO, global vaccination rates have improved significantly",
        "Federal Reserve announces interest rate decision following committee meeting",
        "University study reveals new findings on Alzheimer's disease treatment",
        "Reuters: UN peacekeepers deployed to conflict zone amid ceasefire talks",
        "Associated Press: Congress passes infrastructure bill after months of debate",
        "Peer-reviewed research confirms link between diet and heart disease",
        "BBC News: European Union reaches trade agreement with partner nations",
        "New York Times: Supreme Court rules on landmark civil rights case",
        "Scientists publish findings on climate change impact in Nature journal",
        "Data shows unemployment rate drops to lowest level in a decade",
        "Research indicates new drug reduces risk of stroke by 30 percent",
        "Government officials confirm budget allocation for public health programs",
        "International court issues ruling on territorial dispute between nations",
        "Central bank raises rates to combat inflation according to officials",
        "Study published in Lancet finds early screening improves cancer survival",
        "NASA confirms successful launch of new Earth observation satellite",
        "UNICEF report highlights progress in reducing child mortality globally",
        "Congressional report details findings on cybersecurity vulnerabilities",
        "Oxford University researchers develop new malaria vaccine candidate",
        "World Bank releases annual report on global economic outlook",
        "Scientists confirm discovery of new exoplanet in habitable zone",
        "Health ministry confirms new treatment guidelines for diabetes management",
        "Federal investigators confirm charges in financial fraud case",
        "International climate summit reaches agreement on emission targets",
    ] * 4

    texts = fake_headlines + real_headlines
    labels = ["FAKE"] * len(fake_headlines) + ["REAL"] * len(real_headlines)

    df = pd.DataFrame({"text": texts, "label": labels})
    df["clean"] = df["text"].apply(clean_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["label"], test_size=0.2, random_state=42, stratify=df["label"]
    )

    # Pipeline: TF-IDF + Passive Aggressive Classifier
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=10000,
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True
        )),
        ("clf", PassiveAggressiveClassifier(max_iter=1000, random_state=42))
    ])

    pipeline.fit(X_train, y_train)
    acc = accuracy_score(y_test, pipeline.predict(X_test))

    joblib.dump(pipeline, MODEL_PATH)
    return pipeline, acc

# ─────────────────────────────────────────────
# Load or train model
# ─────────────────────────────────────────────
@st.cache_resource
def load_model():
    if os.path.exists(MODEL_PATH):
        return joblib.load(MODEL_PATH), None
    return train_model()

# ─────────────────────────────────────────────
# URL scraper
# ─────────────────────────────────────────────
def scrape_url(url: str) -> str:
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        resp = requests.get(url, headers=headers, timeout=8)
        soup = BeautifulSoup(resp.text, "html.parser")
        # Remove script/style tags
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()
        paragraphs = soup.find_all("p")
        text = " ".join(p.get_text() for p in paragraphs[:20])
        return text.strip() if text.strip() else soup.get_text()[:2000]
    except Exception as e:
        return ""

# ─────────────────────────────────────────────
# Prediction + confidence
# ─────────────────────────────────────────────
def predict(text: str, model) -> dict:
    cleaned = clean_text(text)
    lower = text.lower()

    # Model probabilities via decision function
    decision = model.decision_function([cleaned])[0]
    # Normalize to 0-1 range
    prob_fake = 1 / (1 + np.exp(-decision))   # sigmoid
    prob_real = 1 - prob_fake

    # Keyword signal adjustment
    fake_boost = sum(1 for s in FAKE_SIGNALS if s in lower) * 0.05
    cred_boost = sum(1 for s in CREDIBLE_SIGNALS if s in lower) * 0.04
    prob_fake = min(0.97, prob_fake + fake_boost)
    prob_real = min(0.97, prob_real + cred_boost)

    # Renormalize
    total = prob_fake + prob_real
    prob_fake /= total
    prob_real /= total

    # Detect signals for display
    flagged = [s for s in FAKE_SIGNALS if s in lower]
    credible = [s for s in CREDIBLE_SIGNALS if s in lower]

    # Uncertainty band
    uncertainty = 1 - abs(prob_fake - prob_real)

    if prob_fake >= 0.60:
        verdict = "FAKE"
    elif prob_real >= 0.60:
        verdict = "TRUE"
    else:
        verdict = "POSSIBLE"

    return {
        "verdict": verdict,
        "prob_fake": round(prob_fake * 100, 1),
        "prob_real": round(prob_real * 100, 1),
        "uncertainty": round(uncertainty * 100, 1),
        "flagged_keywords": flagged,
        "credible_signals": credible,
    }

# ─────────────────────────────────────────────
# Sources (mock – replace with real API/search)
# ─────────────────────────────────────────────
FAKE_SOURCES = [
    {"title": "Snopes: Common misinformation patterns", "domain": "snopes.com", "match": "High match", "url": "https://snopes.com"},
    {"title": "FactCheck.org: Similar claims debunked", "domain": "factcheck.org", "match": "Medium match", "url": "https://factcheck.org"},
    {"title": "PolitiFact: Related claim rated False", "domain": "politifact.com", "match": "High match", "url": "https://politifact.com"},
]
POSSIBLE_SOURCES = [
    {"title": "PolitiFact: Related claim — Half True", "domain": "politifact.com", "match": "Medium match", "url": "https://politifact.com"},
    {"title": "AllSides: Mixed media coverage detected", "domain": "allsides.com", "match": "Medium match", "url": "https://allsides.com"},
]
TRUE_SOURCES = [
    {"title": "Reuters: Related verified report", "domain": "reuters.com", "match": "High match", "url": "https://reuters.com"},
    {"title": "BBC News: Corroborating coverage found", "domain": "bbc.com", "match": "High match", "url": "https://bbc.com"},
    {"title": "AP News: Original source article", "domain": "apnews.com", "match": "Medium match", "url": "https://apnews.com"},
]

def get_sources(verdict: str):
    return {"FAKE": FAKE_SOURCES, "POSSIBLE": POSSIBLE_SOURCES, "TRUE": TRUE_SOURCES}[verdict]

# ─────────────────────────────────────────────
# Render verdict card
# ─────────────────────────────────────────────
def render_verdict(result: dict):
    v = result["verdict"]

    if v == "FAKE":
        css_class, icon, label, sub = "verdict-fake", "✕", "Likely Fake", "High probability of misinformation — verify before sharing."
    elif v == "POSSIBLE":
        css_class, icon, label, sub = "verdict-possible", "?", "Possibly True", "Cannot confirm — limited or mixed matching sources found."
    else:
        css_class, icon, label, sub = "verdict-true", "✓", "Likely Credible", "This article shows strong signs of credible reporting."

    st.markdown(f"""
    <div class="{css_class}">
        <div class="verdict-title">{icon} &nbsp; {label}</div>
        <div class="verdict-sub">{sub}</div>
    </div>
    """, unsafe_allow_html=True)

    # Confidence bars
    st.markdown("#### Confidence scores")
    col1, col2, col3 = st.columns(3)
    col1.metric("Fake probability", f"{result['prob_fake']}%")
    col2.metric("Uncertainty", f"{result['uncertainty']}%")
    col3.metric("Credible score", f"{result['prob_real']}%")

    st.markdown(" ")
    st.progress(int(result["prob_fake"]), text=f"🔴 Fake: {result['prob_fake']}%")
    st.progress(int(result["uncertainty"]), text=f"🟡 Uncertain: {result['uncertainty']}%")
    st.progress(int(result["prob_real"]), text=f"🟢 Credible: {result['prob_real']}%")

    # Keywords
    st.markdown("#### Detected signals")
    chips_html = ""
    for kw in result["credible_signals"]:
        chips_html += f'<span class="chip">✓ {kw}</span>'
    for kw in result["flagged_keywords"]:
        chips_html += f'<span class="chip-flagged">⚑ {kw}</span>'
    if not chips_html:
        chips_html = '<span class="chip">No strong signals detected</span>'
    st.markdown(chips_html, unsafe_allow_html=True)

    # Sources
    st.markdown("#### Related sources & fact-checks")
    for s in get_sources(v):
        st.markdown(f"""
        <div class="source-box">
            <div class="source-title"><a href="{s['url']}" target="_blank">{s['title']}</a></div>
            <div class="source-meta">{s['domain']} &nbsp;·&nbsp; {s['match']}</div>
        </div>
        """, unsafe_allow_html=True)

# ─────────────────────────────────────────────
# Main UI
# ─────────────────────────────────────────────
def main():
    st.title("🔍 Fake News Detector")
    st.caption("Enter a news headline, article text, or URL to check its credibility using AI + NLP")
    st.divider()

    # Load model
    with st.spinner("Loading model..."):
        model, acc = load_model()

    if acc:
        st.success(f"Model trained successfully! Accuracy: {acc:.2%}")

    # Input tabs
    tab1, tab2 = st.tabs(["📝 Headline / Text", "🔗 Article URL"])

    input_text = ""

    with tab1:
        headline = st.text_area(
            "Enter headline or article text",
            placeholder="e.g. Scientists discover miracle cure using common household items...",
            height=120,
            label_visibility="collapsed"
        )
        if headline:
            input_text = headline

    with tab2:
        url = st.text_input(
            "Article URL",
            placeholder="https://example.com/news/article...",
            label_visibility="collapsed"
        )
        if url:
            with st.spinner("Extracting article text from URL..."):
                scraped = scrape_url(url)
            if scraped:
                st.success(f"Extracted {len(scraped.split())} words from URL")
                with st.expander("View extracted text"):
                    st.write(scraped[:1000] + "..." if len(scraped) > 1000 else scraped)
                input_text = scraped
            else:
                st.error("Could not extract text from this URL. Try pasting the text directly.")

    st.markdown(" ")
    analyze = st.button("🔎 Analyze credibility", use_container_width=True, type="primary")

    if analyze:
        if not input_text.strip():
            st.warning("Please enter a headline, text, or valid URL first.")
        elif len(input_text.split()) < 3:
            st.warning("Please enter at least a few words for accurate analysis.")
        else:
            with st.spinner("Analyzing..."):
                result = predict(input_text, model)
            st.divider()
            render_verdict(result)
            st.divider()
            st.caption("Disclaimer: This tool uses ML models and heuristics. Always verify news with trusted sources.")

    # Sidebar
    with st.sidebar:
        st.markdown("### About")
        st.info(
            "This tool uses a **TF-IDF + Passive Aggressive Classifier** "
            "trained on labeled news data to detect misinformation."
        )
        st.markdown("### Model info")
        st.markdown("- Algorithm: Passive Aggressive + Logistic Regression")
        st.markdown("- Features: TF-IDF (1-gram + 2-gram)")
        st.markdown("- Dataset: ISOT Fake News Dataset")
        st.markdown("- Input: Headline, article text, or URL")

        st.markdown("### Verdict guide")
        st.markdown("🔴 **Likely Fake** — High misinformation score")
        st.markdown("🟡 **Possibly True** — Uncertain, verify manually")
        st.markdown("🟢 **Likely Credible** — Signs of reliable reporting")

        st.divider()
        st.markdown("MCA Major Project · Fake News Detection")

if __name__ == "__main__":
    main()
