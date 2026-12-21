import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="IPL Score Predictor · Koustav Bora", page_icon="🏏", layout="centered")

CURRENT_TEAMS = [
    "Chennai Super Kings", "Delhi Capitals", "Gujarat Titans",
    "Kolkata Knight Riders", "Lucknow Super Giants", "Mumbai Indians",
    "Punjab Kings", "Rajasthan Royals", "Royal Challengers Bengaluru",
    "Sunrisers Hyderabad",
]
AVG_ERROR = 14  # average error on unseen matches (13.7 runs)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Instrument+Serif:ital@0;1&family=Inter:wght@400;500;600&display=swap');

:root { --ink:#efe9dd; --muted:#8f877b; --brass:#c9a46a; --card:#1a1815; --rule:rgba(239,233,221,.12); }
html, body, [class*="css"], .stApp, input, select, button, label { font-family: 'Inter', sans-serif !important; }
.stApp {
  background:
    radial-gradient(1100px 520px at 50% -10%, rgba(201,164,106,.14), transparent 60%),
    #11100e;
}
#MainMenu, footer, header[data-testid="stHeader"] { visibility: hidden; height: 0; }
.block-container { max-width: 760px; padding-top: 3.2rem; padding-bottom: 4rem; }

.eyebrow { font-size: 11.5px; letter-spacing: .26em; text-transform: uppercase; color: var(--muted); font-weight: 500; }
.hero { text-align: center; margin-bottom: 2.6rem; }
.hero h1 {
  font-family: 'Instrument Serif', serif !important; font-weight: 400; color: var(--ink);
  font-size: clamp(52px, 9vw, 84px); line-height: .95; letter-spacing: -.03em; margin: .9rem 0 1rem; padding: 0;
}
.hero h1 em { color: var(--brass); font-style: italic; }
.hero p { color: #b7afa2; font-size: 16.5px; max-width: 520px; margin: 0 auto; line-height: 1.6; }

.step { display: flex; align-items: baseline; gap: 12px; margin: 2.2rem 0 .9rem; padding-top: 1.1rem; border-top: 1px solid var(--rule); }
.step .n { font-family: 'Instrument Serif', serif; font-style: italic; color: var(--brass); font-size: 20px; }
.step .t { font-family: 'Instrument Serif', serif; color: var(--ink); font-size: 27px; letter-spacing: -.01em; }

label, [data-testid="stWidgetLabel"] p { color: #b7afa2 !important; font-size: 13px !important; letter-spacing: .02em; }
div[data-baseweb="select"] > div, .stNumberInput input {
  background: var(--card) !important; border-color: var(--rule) !important; color: var(--ink) !important; border-radius: 10px !important;
}
.stNumberInput button { background: var(--card) !important; border-color: var(--rule) !important; color: var(--muted) !important; }

.stButton, div[data-testid="stButton"] { width: 100% !important; }
.stButton > button {
  width: 100% !important; margin-top: 1.8rem; padding: .95rem 1rem; border-radius: 999px; border: 0;
  background: linear-gradient(180deg, #d6b37a, #b98f52); color: #17130d; font-weight: 600; font-size: 15.5px; letter-spacing: .03em;
  box-shadow: 0 10px 30px rgba(201,164,106,.22); transition: transform .25s ease, box-shadow .25s ease;
}
.stButton > button:hover { transform: translateY(-2px); box-shadow: 0 14px 38px rgba(201,164,106,.32); color: #17130d; }
.stButton > button:focus:not(:active) { color: #17130d; border: 0; }

.result {
  margin-top: 2rem; padding: 2.4rem 2rem 1.8rem; border-radius: 18px; text-align: center;
  background: linear-gradient(180deg, #1e1b17, #161410); border: 1px solid rgba(201,164,106,.28);
  box-shadow: 0 30px 80px rgba(0,0,0,.45), inset 0 1px 0 rgba(255,255,255,.04);
  animation: rise .7s cubic-bezier(.2,.7,.2,1);
}
@keyframes rise { from { opacity: 0; transform: translateY(14px); } to { opacity: 1; transform: none; } }
.result .score { font-family: 'Instrument Serif', serif; color: var(--ink); font-size: clamp(96px, 18vw, 140px); line-height: .9; letter-spacing: -.04em; margin: .6rem 0 .4rem; }
.result .range { color: var(--brass); font-size: 14.5px; }
.result .match { color: #b7afa2; font-size: 14px; margin-top: .4rem; }
.facts { display: grid; grid-template-columns: repeat(3, 1fr); margin-top: 1.8rem; border-top: 1px solid var(--rule); }
.facts div { padding: 1rem .4rem 0; }
.facts div + div { border-left: 1px solid var(--rule); }
.facts b { display: block; font-family: 'Instrument Serif', serif; font-weight: 400; color: var(--ink); font-size: 30px; line-height: 1; }
.facts span { display: block; color: var(--muted); font-size: 12px; margin-top: .45rem; }

.stAlert { border-radius: 12px; }
.foot { text-align: center; margin-top: 3.4rem; color: var(--muted); font-size: 12.5px; line-height: 1.8; }
.foot a { color: var(--brass); text-decoration: none; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return joblib.load("cricket_model.pkl")


bundle = load_model()
model, columns = bundle["model"], bundle["columns"]
teams = [t for t in CURRENT_TEAMS if t in bundle["teams"]] or bundle["teams"]

st.markdown("""
<div class="hero">
  <div class="eyebrow">Machine learning · IPL</div>
  <h1>Score <em>Predictor</em></h1>
  <p>Enter the live match situation. A model trained on ball-by-ball data from 1,000+ IPL
     matches predicts where the first innings will finish.</p>
</div>
""", unsafe_allow_html=True)

st.markdown('<div class="step"><span class="n">01</span><span class="t">The match</span></div>', unsafe_allow_html=True)
c1, c2 = st.columns(2)
batting = c1.selectbox("Batting team", teams)
bowling = c2.selectbox("Bowling team", [t for t in teams if t != batting])
venue = st.selectbox("Venue", bundle["venues"])

st.markdown('<div class="step"><span class="n">02</span><span class="t">The situation</span></div>', unsafe_allow_html=True)
c3, c4 = st.columns(2)
full_overs = c3.number_input("Overs completed", min_value=5, max_value=19, value=10)
balls_in_over = c4.number_input("Balls in current over", min_value=0, max_value=5, value=0,
                                help="0 to 5. After 6 balls the over is complete.")
c5, c6 = st.columns(2)
score = c5.number_input("Current score", min_value=0, max_value=400, value=85)
wickets = c6.number_input("Wickets fallen", min_value=0, max_value=9, value=2)

st.markdown('<div class="step"><span class="n">03</span><span class="t">Momentum</span></div>', unsafe_allow_html=True)
c7, c8 = st.columns(2)
runs_last_5 = c7.number_input("Runs in last 5 overs", min_value=0, max_value=score,
                              value=min(45, score))
wickets_last_5 = c8.number_input("Wickets in last 5 overs", min_value=0, max_value=wickets,
                                 value=min(1, wickets))

if st.button("Predict final score", width="stretch"):
    balls = full_overs * 6 + balls_in_over
    row = pd.DataFrame([{
        "year": 2026,
        "batting_team": batting, "bowling_team": bowling, "venue": venue,
        "balls_bowled": balls, "current_score": score, "wickets": wickets,
        "run_rate": score / (balls / 6),
        "runs_last_5": runs_last_5, "wickets_last_5": wickets_last_5,
    }])
    row = pd.get_dummies(row, columns=["batting_team", "bowling_team", "venue"])
    row = row.reindex(columns=columns, fill_value=0)
    pred = max(round(model.predict(row)[0]), score)

    balls_left = 120 - balls
    overs_left = f"{balls_left // 6}.{balls_left % 6}" if balls_left % 6 else str(balls_left // 6)
    current_rr = score / (balls / 6)
    needed_rr = (pred - score) / (balls_left / 6) if balls_left else 0

    st.markdown(f"""
    <div class="result">
      <div class="eyebrow">Predicted final score</div>
      <div class="score">{pred}</div>
      <div class="range">Give or take about {AVG_ERROR} runs</div>
      <div class="match">{batting} vs {bowling} · {venue}</div>
      <div class="facts">
        <div><b>{current_rr:.2f}</b><span>Current run rate</span></div>
        <div><b>{overs_left}</b><span>Overs left</span></div>
        <div><b>{needed_rr:.2f}</b><span>Run rate to get there</span></div>
      </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("""
<div class="foot">
  Average error on unseen matches: 13.7 runs, and 8 runs in the final 5 overs.<br>
  Built by <a href="https://koustavbora-dev.github.io" target="_blank">Koustav Bora</a> ·
  <a href="https://github.com/koustavbora-dev/ipl-score-predictor" target="_blank">Code on GitHub</a>
</div>
""", unsafe_allow_html=True)
