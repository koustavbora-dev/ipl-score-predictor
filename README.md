# 🏏 IPL Score Predictor

Predicts the **final first-innings score** of an IPL match from the live match situation, using machine learning trained on ball-by-ball data from 1,000+ IPL matches.

🔗 **Live app:** https://ipl-score-predictor-kb.streamlit.app

![App screenshot](Screenshot%202026-12-21%20021026.png)

## 📊 Results (on matches the model never saw)

| Metric | Result |
|---|---|
| Average error | **13.7 runs** |
| Predictions within 10 runs | 50% |
| Predictions within 20 runs | 76% |

Accuracy improves as the innings goes on:

| Predicting at | Average error |
|---|---|
| Overs 5–10 | 19.3 runs |
| Overs 10–15 | 14.0 runs |
| Overs 15–20 | **8.0 runs** |

## ⚙️ How it works

1. **Data:** ball-by-ball IPL data from [Cricsheet](https://cricsheet.org)
2. **Cleaning:** merged renamed teams (e.g. Delhi Daredevils → Delhi Capitals) and duplicate venue names
3. **Features:** current score, wickets, run rate, overs bowled, runs and wickets in the last 5 overs (momentum), venue, teams and season year
4. **Model:** Gradient Boosting (`HistGradientBoostingRegressor`), tested against a Linear Regression baseline
5. **Fair testing:** train/test split by match, so the model never sees any ball from a test match
6. **App:** built with Streamlit

## 🔍 Interesting findings

- Adding the **season year** reduced the error from 14.3 to 13.7 runs. The model learned on its own that modern IPL scores are higher.
- Adding extra short-term momentum features made the model **worse** (14.6 runs), so they were removed. More features don't always help.

## 🧪 Experiments (5-fold cross-validation)

| Features | Average error |
|---|---|
| Base model | 13.74 runs |
| + Batter strength (strike rate & experience of the two batters at the crease) | 13.69 runs |
| + Pitch proxy (venue's average score over its last 10 matches) | 13.96 runs |
| + Both | 13.88 runs |

Player strength helped only slightly, and the pitch proxy made results worse, so the deployed app keeps the simpler base model. Player stats are calculated only from matches *before* each game, to avoid data leakage.

## ⚠️ Limitations

- Doesn't use **which players** are batting or bowling in the live app (tested; gain was too small)
- Doesn't consider pitch, weather or impact-player substitutions

## 🚀 Future improvements

- Batting depth: strength of the batters still to come
- Live win-probability graph
- Explain each prediction (why the model predicted that score)

## 💻 Run it yourself

```bash
pip install -r requirements.txt
python train.py          # downloads the data, tests the model, saves cricket_model.pkl
streamlit run app.py     # opens the app in your browser
```

| File | What it does |
|---|---|
| `train.py` | Data download, cleaning, features, evaluation and model training |
| `app.py` | The Streamlit web app |
| `cricket_model.pkl` | The trained model used by the app |

## 🛠️ Tech stack

Python · Pandas · scikit-learn · Streamlit · Google Colab

## 📄 License

MIT — see [LICENSE](LICENSE).
