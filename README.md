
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

## Tips about the project
Change the date found on line 28, to determine whether to use the entire 2025-2026 season



## Run the project 
```bash
pip install -r requirements.txt
python main.py # or alternatively uv run main.py
```

## Future Improvements
- Add palyer-level features (injuries, form, minutes)  
- Predict scorelines from games  
- Cross-validation  
- Expected Goals intergration  
- Live match-week predictions dashboard  

## Small Disclaimer 
This project was to learn key aspects of data science,
cleaning data, and machine learning concepts. Predictions are 
probabilistic and not *guaranteed* to be accurate. Accuracy rate is rougly (60-84%) for 2025 scores


## Author
*Sam Echefu*
Computer Science @UVic
Interests: Machine Learning, Data Science, Full-Stack Development,
Back End Development, and Frontend Development


