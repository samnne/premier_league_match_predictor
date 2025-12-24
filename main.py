import requests
import pandas
import json
from sklearn.ensemble import RandomForestClassifier
from predictors import PremierLeaguePredictor

fixtures_url = "https://fantasy.premierleague.com/api/fixtures/"

team_url = "https://fantasy.premierleague.com/api/bootstrap-static/"

# fixture data
response = requests.get(fixtures_url)

fix_data = json.loads(response.text)

fix_df = pandas.DataFrame(fix_data)

fix_df["kickoff_time"] = pandas.to_datetime(fix_df["kickoff_time"])

fix_cols = [
    "team_a_score",
    "team_h",
    "team_a",
    "team_h_score",
    "kickoff_time",
]

fix_df = fix_df[fix_df["kickoff_time"] < "2025-12-21"]

fix_df = fix_df[fix_cols].copy()


# team data
response = requests.get(team_url)

team_data = json.loads(response.text)

team_df = pandas.DataFrame.from_dict(team_data["teams"])

cols = [
    "strength",
    "strength_overall_away",
    "strength_overall_home",
    "strength_attack_away",
    "strength_attack_home",
    "strength_defence_home",
    "strength_defence_away",
    "position",
    "short_name",
    "id",
    "code",
]

team_df = team_df[cols].copy()


features = ['strength_overall_home', 'strength_overall_away', 'strength_attack_home', 'strength_defence_home']
merged = fix_df.merge(team_df[features + ['id']], left_on='team_h', right_on='id', suffixes=('', '_h'))

# Merge Away Team Stats
merged = merged.merge(team_df[features + ['id']], left_on='team_a', right_on='id', suffixes=('_h', '_a'))

# Drop redundant ID columns
merged.drop(['id_h', 'id_a'], axis=1, inplace=True)

merged["str_gap"] = merged["strength_attack_home_h"] - merged["strength_attack_home_a"]

merged["diff"] = merged["team_h_score"] - merged["team_a_score"]

merged["target"] = (merged["diff"] >= 0).astype("int")




random_forest = RandomForestClassifier(
    n_estimators=10000, min_samples_split=10, random_state=42
)

prem_model = PremierLeaguePredictor(random_forest)

comb, pres = prem_model.make_predictions(
    merged,
    [
    "team_a",
    "team_h",
    "strength_overall_away_h",
    "strength_overall_away_a",
    "strength_defence_home_h",
    "strength_attack_home_h",
    "str_gap"
],
    "2025-12-01",
    "kickoff_time",
)

print(comb)
print(pres)
