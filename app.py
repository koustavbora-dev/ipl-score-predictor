import streamlit as st
import pandas as pd
import joblib

CURRENT_TEAMS = [
    "Chennai Super Kings", "Delhi Capitals", "Gujarat Titans",
    "Kolkata Knight Riders", "Lucknow Super Giants", "Mumbai Indians",
    "Punjab Kings", "Rajasthan Royals", "Royal Challengers Bengaluru",
    "Sunrisers Hyderabad",
]


@st.cache_resource
def load_model():
    return joblib.load("cricket_model.pkl")


bundle = load_model()
model, columns = bundle["model"], bundle["columns"]
teams = [t for t in CURRENT_TEAMS if t in bundle["teams"]] or bundle["teams"]

st.title("🏏 IPL Score Predictor")
st.write("Enter the live match situation to predict the first-innings final score.")

c1, c2 = st.columns(2)
batting = c1.selectbox("Batting team", teams)
bowling = c2.selectbox("Bowling team", [t for t in teams if t != batting])
venue = st.selectbox("Venue", bundle["venues"])

c3, c4 = st.columns(2)
full_overs = c3.number_input("Overs completed", min_value=5, max_value=19, value=10)
balls_in_over = c4.number_input("Balls in current over", min_value=0, max_value=5, value=0,
                                help="0 to 5. After 6 balls the over is complete.")

c5, c6 = st.columns(2)
score = c5.number_input("Current score", min_value=0, max_value=400, value=85)
wickets = c6.number_input("Wickets fallen", min_value=0, max_value=9, value=2)

c7, c8 = st.columns(2)
runs_last_5 = c7.number_input("Runs in last 5 overs", min_value=0, max_value=score,
                              value=min(45, score))
wickets_last_5 = c8.number_input("Wickets in last 5 overs", min_value=0, max_value=wickets,
                                 value=min(1, wickets))

if st.button("Predict final score 🎯"):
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
    st.success(f"Predicted final score: **{pred}**")
    st.caption("Average error on unseen matches: about 14 runs.")
