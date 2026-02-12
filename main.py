import fastf1
import pandas as pd

# Enable cache
fastf1.Cache.enable_cache('cache')

# -----------------------------
# SETTINGS
# -----------------------------
YEAR = 2023

print(f"Loading {YEAR} season schedule...")

# Get full season schedule
schedule = fastf1.get_event_schedule(YEAR)

all_race_data = []

# Loop through all races
for _, event in schedule.iterrows():

    # We only want official race sessions
    if event['EventFormat'] == 'conventional' or event['EventFormat'] == 'sprint':
        race_name = event['EventName']
        print(f"\nLoading race: {race_name}")

        try:
            session = fastf1.get_session(YEAR, race_name, 'R')
            session.load()

            results = session.results

            # Build small dataframe for this race
            race_df = results[['Abbreviation', 'TeamName', 'GridPosition', 'Position', 'Points']].copy()

            # Add extra info (VERY IMPORTANT for ML)
            race_df['RaceName'] = race_name
            race_df['Year'] = YEAR

            all_race_data.append(race_df)

        except Exception as e:
            print(f"Skipping {race_name} due to error:", e)

# Combine all races into one dataset
season_df = pd.concat(all_race_data, ignore_index=True)

# Save dataset
season_df.to_csv('season_2023_dataset.csv', index=False)

print("\n✅ Dataset saved as season_2023_dataset.csv")
print(season_df.head())
