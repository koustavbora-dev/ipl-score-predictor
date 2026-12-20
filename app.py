import streamlit as st
import pandas as pd
import joblib

bundle = joblib.load("cricket_model.pkl")
model, columns = bundle["model"], bundle["columns"]

st.title("🏏 IPL Score Predictor")
st.write("Enter the live match situation to predict the first-innings final score.")

c1, c2 = st.columns(2)
batting = c1.selectbox("Batting team", bundle["teams"])
bowling = c2.selectbox("Bowling team", [t for t in bundle["teams"] if t != batting])
venue = st.selectbox("Venue", bundle["venues"])

c3, c4, c5 = st.columns(3)
overs = c3.number_input("Overs done (e.g. 10.3)", min_value=5.0, max_value=19.5, value=10.0, step=0.1)
score = c4.number_input("Current score", min_value=0, value=85)
wickets = c5.number_input("Wickets fallen", min_value=0, max_value=9, value=2)

c6, c7 = st.columns(2)
runs_last_5 = c6.number_input("Runs in last 5 overs", min_value=0, value=45)
wickets_last_5 = c7.number_input("Wickets in last 5 overs", min_value=0, max_value=9, value=1)

if st.button("Predict final score 🎯"):
    balls = int(overs) * 6 + round((overs - int(overs)) * 10)
    row = pd.DataFrame([{
        "year": 2026,
        "batting_team": batting, "bowling_team": bowling, "venue": venue,
        "balls_bowled": balls, "current_score": score, "wickets": wickets,
        "run_rate": score / (balls / 6),
        "runs_last_5": runs_last_5, "wickets_last_5": wickets_last_5,
    }])
    row = pd.get_dummies(row, columns=["batting_team", "bowling_team", "venue"])
    row = row.reindex(columns=columns, fill_value=0)
    pred = round(model.predict(row)[0])
    st.success(f"Predicted final score: **{pred}**")
    st.caption("Average error on unseen matches: about 14 runs.")
