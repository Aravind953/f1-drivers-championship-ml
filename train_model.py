import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBRegressor
import matplotlib.pyplot as plt


print("Loading dataset...")

# Load dataset you created
df = pd.read_csv("season_2023_dataset.csv")

print(df.head())

# -----------------------------
# PREPROCESSING
# -----------------------------

# Encode Driver and Team (ML models need numbers, not text)
driver_encoder = LabelEncoder()
team_encoder = LabelEncoder()

df['DriverEncoded'] = driver_encoder.fit_transform(df['Abbreviation'])
df['TeamEncoded'] = team_encoder.fit_transform(df['TeamName'])

# Features (inputs to model)
X = df[['DriverEncoded', 'TeamEncoded', 'GridPosition']]

# Target (what we want to predict)
y = df['Points']

# Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training model...")

# -----------------------------
# MODEL
# -----------------------------
model = XGBRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=5
)

model.fit(X_train, y_train)

print("Model training complete!")

# -----------------------------
# PREDICT POINTS
# -----------------------------
df['PredictedPoints'] = model.predict(X)

# -----------------------------
# CHAMPIONSHIP PREDICTION
# -----------------------------
championship = df.groupby('Abbreviation')['PredictedPoints'].sum()
championship = championship.sort_values(ascending=False)

print("\n🏆 Predicted Drivers Championship:\n")
print(championship)

# -----------------------------
# FINAL LIVE TV STYLE TIMING TOWER (CORRECTED)
# -----------------------------

import matplotlib.pyplot as plt
import numpy as np
import time
from matplotlib.animation import FuncAnimation

# -------- Terminal Loading Animation --------
print("\nLaunching LIVE Timing Tower", end="")
for _ in range(6):
    print(".", end="", flush=True)
    time.sleep(0.25)
print("\n")

# Build standings
actual_championship = df.groupby('Abbreviation')['Points'].sum()

comparison = pd.DataFrame({
    'Predicted': championship,
    'Actual': actual_championship
}).fillna(0)

comparison = comparison.sort_values(by='Predicted', ascending=False)

driver_team_map = df.drop_duplicates('Abbreviation').set_index('Abbreviation')['TeamName']

team_colors = {
    'Red Bull Racing': '#1E41FF',
    'Mercedes': '#00D2BE',
    'Scuderia Ferrari': '#DC0000',
    'McLaren': '#FF8700',
    'Aston Martin': '#006F62',
    'Alpine': '#0090FF',
    'Williams': '#005AFF',
    'AlphaTauri': '#2B4562',
    'Alfa Romeo': '#900000',
    'Haas F1 Team': '#B6BABD'
}

drivers = comparison.index.tolist()
points = comparison['Predicted'].values

leader_points = points[0]
gaps = leader_points - points

colors = [
    team_colors.get(driver_team_map.get(driver, ''), '#888888')
    for driver in drivers
]

y_pos = np.arange(len(drivers))

# -------- DARK MODE STYLE --------
plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(8, 10))

fig.patch.set_facecolor('#0C0C0C')
ax.set_facecolor('#0C0C0C')

bars = ax.barh(y_pos, np.zeros_like(points), color='#222222')

ax.invert_yaxis()
ax.set_yticks([])
ax.set_xlabel("Predicted Points", color='white')
ax.set_title("LIVE — Championship Telemetry Feed", fontsize=14)

# IMPORTANT: expand canvas so labels are visible
ax.set_xlim(0, max(points) * 1.35)

for spine in ax.spines.values():
    spine.set_visible(False)

# -------- TEXT LAYERS --------
driver_texts = []
points_texts = []
gap_texts = []
arrow_texts = []

# Simulated position change arrows
np.random.seed(42)
position_change = np.random.choice([-1, 0, 1], size=len(drivers))

for i, (bar, driver, pts, color, gap, arrow) in enumerate(zip(bars, drivers, points, colors, gaps, position_change)):

    y_center = bar.get_y() + bar.get_height()/2

    # Team color stripe
    ax.add_patch(plt.Rectangle((0, bar.get_y()), 6, bar.get_height(), color=color, zorder=3))

    # Arrow icon
    if arrow > 0:
        arrow_symbol = "↑"
        arrow_color = "#00FFAA"
    elif arrow < 0:
        arrow_symbol = "↓"
        arrow_color = "#FF5555"
    else:
        arrow_symbol = "•"
        arrow_color = "#AAAAAA"

    atxt = ax.text(8, y_center, arrow_symbol, va='center', fontsize=12,
                   color=arrow_color, zorder=5)
    arrow_texts.append(atxt)

    # Driver label
    dtxt = ax.text(
        15, y_center,
        f"P{i+1}  {driver}",
        va='center',
        fontsize=11,
        color='white',
        fontweight='bold',
        zorder=5
    )
    driver_texts.append(dtxt)

    # Points text
    ptxt = ax.text(0, y_center, "", va='center', fontsize=10,
                   color='white', zorder=5)
    points_texts.append(ptxt)

    # Gap text
    gap_label = "LEADER" if i == 0 else f"+{gap:.1f}"
    gtxt = ax.text(0, y_center, "", va='center', fontsize=9,
                   color='#BBBBBB', zorder=5)
    gap_texts.append((gtxt, gap_label))

# Leader glow
bars[0].set_edgecolor('#FFD700')
bars[0].set_linewidth(2)

# -------- Smooth easing animation --------
def ease_out(t):
    return 1 - (1 - t) ** 3

def animate(frame):

    progress = ease_out(frame / 40.0)

    # Pulsing glow
    glow = 2 + np.sin(frame * 0.2) * 1.5
    bars[0].set_linewidth(glow)

    for i, bar in enumerate(bars):

        target_width = points[i]
        current_width = target_width * progress

        bar.set_color(colors[i])
        bar.set_width(current_width)

        y_center = bar.get_y() + bar.get_height()/2

        # Move labels with bar
        points_texts[i].set_x(current_width + 8)
        points_texts[i].set_text(f"{int(target_width)}")

        gap_texts[i][0].set_x(current_width + 55)
        gap_texts[i][0].set_text(gap_texts[i][1])

    return list(bars) + points_texts + [g[0] for g in gap_texts] + arrow_texts

anim = FuncAnimation(fig, animate, frames=40, interval=30, repeat=False)

plt.subplots_adjust(left=0.25, right=0.95, top=0.92, bottom=0.05)
plt.show()
