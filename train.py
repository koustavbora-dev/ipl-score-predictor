"""
Train the IPL first-innings score model used by app.py.

Usage:
    pip install -r requirements.txt
    python train.py

Steps:
    1. Downloads IPL ball-by-ball data from Cricsheet (https://cricsheet.org)
    2. Cleans team and venue names
    3. Builds match-situation features for every ball after the 5th over
    4. Tests the model on matches it has never seen (split by match)
    5. Retrains on all matches and saves cricket_model.pkl for the app
"""
import glob
import io
import os
import urllib.request
import zipfile

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GroupShuffleSplit

DATA_URL = "https://cricsheet.org/downloads/ipl_csv2.zip"
DATA_DIR = "ipl_data"
MODEL_PATH = "cricket_model.pkl"

# Teams that were renamed over the years
TEAM_FIX = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
}

# Same stadium, different spellings
VENUE_FIX = {
    "M.Chinnaswamy Stadium": "M Chinnaswamy Stadium",
    "Punjab Cricket Association IS Bindra Stadium": "Punjab Cricket Association Stadium",
    "Feroz Shah Kotla": "Arun Jaitley Stadium",
    "Sardar Patel Stadium": "Narendra Modi Stadium",
}

CATEGORICAL = ["batting_team", "bowling_team", "venue"]
FEATURES = [
    "year", "batting_team", "bowling_team", "venue", "balls_bowled",
    "current_score", "wickets", "run_rate", "runs_last_5", "wickets_last_5",
]


def download_data():
    """Download and unzip Cricsheet IPL data (skipped if already present)."""
    if glob.glob(os.path.join(DATA_DIR, "*.csv")):
        return
    print("Downloading IPL data from Cricsheet...")
    with urllib.request.urlopen(DATA_URL) as response:
        zipfile.ZipFile(io.BytesIO(response.read())).extractall(DATA_DIR)


def load_balls():
    """Load every match into one table with one row per ball."""
    files = sorted(
        f for f in glob.glob(os.path.join(DATA_DIR, "*.csv"))
        if os.path.basename(f).split(".")[0].isdigit()
    )
    balls = pd.concat((pd.read_csv(f, low_memory=False) for f in files), ignore_index=True)

    balls["total_runs"] = balls["runs_off_bat"] + balls["extras"]
    for col in ["batting_team", "bowling_team"]:
        balls[col] = balls[col].replace(TEAM_FIX)
    balls["venue"] = balls["venue"].str.split(",").str[0].str.strip().replace(VENUE_FIX)

    print(f"Loaded {len(files)} matches, {len(balls):,} balls")
    return balls


def build_features(balls):
    """Describe the match situation at every first-innings ball."""
    first = balls[balls["innings"] == 1].copy()

    first["is_wicket"] = first["player_dismissed"].notna().astype(int)
    first["over"] = first["ball"].astype(int)
    first["ball_in_over"] = ((first["ball"] - first["over"]) * 10).round().clip(upper=6)
    first["balls_bowled"] = first["over"] * 6 + first["ball_in_over"]

    g = first.groupby("match_id")
    first["current_score"] = g["total_runs"].cumsum()
    first["wickets"] = g["is_wicket"].cumsum()
    first["run_rate"] = first["current_score"] / (first["balls_bowled"] / 6)
    first["runs_last_5"] = g["total_runs"].transform(lambda s: s.rolling(30, min_periods=1).sum())
    first["wickets_last_5"] = g["is_wicket"].transform(lambda s: s.rolling(30, min_periods=1).sum())
    first["final_score"] = g["total_runs"].transform("sum")
    first["year"] = pd.to_datetime(first["start_date"]).dt.year

    # Predictions before the 5th over are mostly guesswork
    data = first[first["balls_bowled"] >= 30]
    return data[FEATURES + ["final_score"]], data["match_id"]


def evaluate(X, y, groups):
    """Hold out 20% of matches and report how far off the model is."""
    splitter = GroupShuffleSplit(test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    baseline = LinearRegression().fit(X_train, y_train)
    model = HistGradientBoostingRegressor(random_state=42).fit(X_train, y_train)

    err = np.abs(y_test.values - model.predict(X_test))
    print(f"\nLinear baseline error:  {mean_absolute_error(y_test, baseline.predict(X_test)):.1f} runs")
    print(f"Boosting model error:   {err.mean():.1f} runs")
    print(f"Within 10 runs:         {(err <= 10).mean():.0%}")
    print(f"Within 20 runs:         {(err <= 20).mean():.0%}")

    overs_done = (X_test["balls_bowled"] // 6).values
    for lo, hi in [(5, 10), (10, 15), (15, 20)]:
        mask = (overs_done >= lo) & (overs_done < hi)
        print(f"Overs {lo}-{hi}:            {err[mask].mean():.1f} runs")


def main():
    download_data()
    balls = load_balls()
    data, groups = build_features(balls)

    X = pd.get_dummies(data[FEATURES], columns=CATEGORICAL)
    y = data["final_score"]

    evaluate(X, y, groups)

    # Final model for the app: learn from every match
    model = HistGradientBoostingRegressor(random_state=42).fit(X, y)
    joblib.dump({
        "model": model,
        "columns": list(X.columns),
        "teams": sorted(data["batting_team"].unique()),
        "venues": sorted(data["venue"].unique()),
    }, MODEL_PATH)
    print(f"\nSaved {MODEL_PATH}")


if __name__ == "__main__":
    main()
