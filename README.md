
## Premier League Match Predictor 
A machine learning-based project that predicts Premier League 
match outcomes using the official **Fantasy Premier League FPL data**
and a Random Forest classifier.

The model leverages team strength metrics like home, away, attack, and defence to
predict whether the home team wins or draws a given fixture

## Features ✨
- Pulls real Premier League data directly from the FPL public API
- Cleans and merges fixture data with team strength metrics
- Take's the strength gaps and feeds it into the model
- Trains a Random Forest for match outcome and prediction
- Generates predictions for future matches within a date range

## Prediction Target
`target = 1` -> Home team won or drew
`target = 0` -> Away team won
Based on the score differences
`diff = home_score - away_score`


## Data Sources
Fixtures: `https://fantasy.premierleague.com/api/fixtures/`
Team-Stats: `https://fantasy.premierleague.com/api/bootstrap-static/`

## Tech Used
**- Python 3.10+**
**- pandas**
**- scikit-learn**
