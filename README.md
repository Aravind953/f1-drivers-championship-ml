# 🏁 F1 Drivers Championship Prediction — ML & Live Telemetry UI

A machine learning project that predicts Formula 1 Drivers’ Championship standings using historical race data and visualizes results with an animated broadcast-style timing tower.

This project combines **data engineering**, **machine learning**, and **advanced visualization** to simulate a live F1 analytics experience.

---

## 🚀 Project Overview

This system uses historical race data to:

* Predict driver championship points using ML
* Generate season standings
* Display results in a **live telemetry timing tower UI**

Features include:

* 📊 Drivers Championship Prediction Model
* 🎯 XGBoost Regression for points prediction
* 🏎 FastF1 telemetry data integration
* 🌑 Dark-mode broadcast timing tower
* 🎬 Smooth animated leaderboard
* 🎨 Team-colored UI elements
* ⬆️⬇️ Position change indicators
* 🥇 Leader glow highlight

---

## 🧠 Tech Stack

* Python
* FastF1 API
* pandas
* NumPy
* scikit-learn
* XGBoost
* matplotlib (animation + custom UI)

---

## 📡 Data Source

Race data is collected using the FastF1 API from official Formula 1 timing feeds.

Dataset includes:

* Driver abbreviations
* Team names
* Grid position
* Finishing position
* Points per race

---

## 🤖 Machine Learning Pipeline

```
FastF1 API
     ↓
Season Dataset Builder
     ↓
Feature Encoding
     ↓
XGBoost Model Training
     ↓
Predicted Race Points
     ↓
Drivers Championship Standings
     ↓
Live Timing Tower Visualization
```

### Model Type

* XGBoost Regressor

### Target

* Points scored per race

---

## 📺 Live Timing Tower UI

The visualization replicates a Formula 1 broadcast leaderboard:

* Dark broadcast theme
* Team color stripe
* Animated bar growth
* Leader glow effect
* Gap-to-leader telemetry
* Smooth easing animation

---

## ▶️ How To Run

### 1️⃣ Clone Repository

```
git clone https://github.com/YOUR_USERNAME/f1-drivers-championship-ml.git
cd f1-drivers-championship-ml
```

---

### 2️⃣ Create Virtual Environment

```
python -m venv venv
venv\Scripts\activate
```

---

### 3️⃣ Install Dependencies

```
pip install fastf1 pandas numpy scikit-learn xgboost matplotlib
```

---

### 4️⃣ Run Training + Visualization

```
python train_model.py
```

You will see an animated live timing tower appear.

---

## 📁 Project Structure

```
f1-drivers-championship-ml/
│
├── main.py                # Dataset builder
├── train_model.py         # ML model + timing tower UI
├── season_2023_dataset.csv
├── .gitignore
└── README.md
```

---

## 🏆 Future Improvements

* Qualifying pace features
* Momentum-based prediction
* Real race calendar simulation
* Interactive Streamlit dashboard
* Multi-season training

---

## 👨‍💻 Author

Aravind — Computer Science Student
Machine Learning & Sports Analytics Enthusiast

---

## ⭐ If you like this project

Consider starring the repo — it helps others discover the work!
