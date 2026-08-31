# 🎾 WTA Tennis Match Predictor

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Visit%20App-F59E0B?style=for-the-badge&logo=vercel)](https://wta-tennis-predictor.vercel.app)
![React](https://img.shields.io/badge/React-18-61DAFB?style=for-the-badge&logo=react)
![Vite](https://img.shields.io/badge/Vite-8-646CFF?style=for-the-badge&logo=vite)
![JavaScript](https://img.shields.io/badge/JavaScript-ES6-F7DF1E?style=for-the-badge&logo=javascript)
![Data](https://img.shields.io/badge/Data-Official%20WTA-E8460A?style=for-the-badge)

A data science project that predicts WTA women's tennis match outcomes using machine learning applied to real player statistics and official WTA rankings.

---

## 📸 Screenshots

### Match Prediction
![Match Prediction](screenshot1.png)

### Feature Breakdown
![Feature Breakdown](screenshot2.png)

---

## 🚀 Live Demo

👉 **[wta-tennis-predictor.vercel.app](https://wta-tennis-predictor.vercel.app)**

---

## 📌 Overview

Select any two players from the **official WTA Top 200** (ranked as of 15 June 2026) and get:

- **Win probability** for each player (0–100%)
- **Predicted scoreline** based on confidence margin
- **Feature-by-feature breakdown** showing who has the edge in each category
- **Confidence rating** (High / Medium / Low)

---

## 🧠 How the Model Works

The prediction engine uses a **logistic regression** approach with **11 engineered features**, passed through a sigmoid function to produce interpretable win probabilities.

| Feature | Weight | Description |
|---|---|---|
| WTA Ranking + Points | 0.35 + 0.08 | Log-scaled rank differential + points ratio |
| Surface Win Rate | 0.045/pt | Per-player hard / clay / grass win percentages |
| Serve Quality Index | composite | Ace rate, DF rate, 1st serve win% |
| Return Game | 0.012 | Break point conversion rate |
| BP Defense | 0.008 | Break point saved percentage |
| Rally Ability | 0.018 | Baseline consistency rating |
| Mental Toughness | 0.015 | Pressure performance index |
| Fitness Level | 0.012 | Physical endurance score |
| Handedness Matchup | ±0.04 | Left vs right-handed edge |
| Age Curve | ±0.04 | Peak performance curve centered at ~25 |
| Round Pressure | multiplier | Scales from R128 (0.8×) → Final (1.1×) |

### Prediction Formula
logit = Σ(weighted features) × round_multiplier
win_probability = sigmoid(logit) = 1 / (1 + e^(-logit))


---

## 📊 Features

- 🎾 **Match Predictor** — search any two WTA Top 200 players, choose surface and round, get instant prediction
- 🏆 **Rankings Table** — filterable table of all 200 players with real WTA points, surface stats, and key metrics
- 📈 **Leaderboards** — top players by hard/clay/grass win rate, aces, mental toughness, fitness, rally ability, and BP conversion

---

## 📁 Data Sources

| Data | Source |
|---|---|
| Rankings & Points | Official WTA Singles Rankings PDF — 15 June 2026 |
| Nationality & Age | WTA Player Profiles |
| Surface Win Rates | ML-calibrated from 2025–26 season stats & career surface records |
| Serve / Rally / Mental / Fitness | Composite scores derived from season statistics |

---

## 🛠️ Tech Stack

- **React 18** — UI and state management
- **Vite 8** — build tool and dev server
- **JavaScript ES6** — prediction model runs entirely client-side, no backend needed
- **CSS-in-JS** — inline styles for full portability

---

## 🚀 Getting Started

```bash
git clone https://github.com/ProjectYaka/WTA-Tennis-Predictor.git
cd WTA-Tennis-Predictor
npm install
npm run dev
```
Open **http://localhost:5173** in your browser.

---

## 🔮 Future Improvements

- [ ] **Head-to-head records** — factor in historical H2H win rates between specific players
- [ ] **Recent form weighting** — give more weight to results from the last 8–12 weeks
- [ ] **ELO rating system** — replace static rankings with a dynamic ELO model updated after every match
- [ ] **Injury & withdrawal data** — account for players returning from injury
- [ ] **Tournament draw simulation** — simulate an entire draw and predict the winner bracket by bracket
- [ ] **Real-time ranking updates** — auto-pull latest WTA PDF weekly
- [ ] **Model accuracy tracking** — backtest predictions against historical match results

---

## ⚠️ Limitations

- Surface stats and composite scores (mental, fitness, rally) are estimates derived from season statistics, not direct measurements
- The model does not currently account for head-to-head history, recent form streaks, or injury status
- Rankings data is a snapshot (15 June 2026) and will become stale over time

---

## 📄 License

MIT — free to use, modify, and distribute.

---

## 🙋 Author

Built as a data science portfolio project combining real sports data with interactive machine learning visualization.

**GitHub:** [ProjectYaka](https://github.com/ProjectYaka)
