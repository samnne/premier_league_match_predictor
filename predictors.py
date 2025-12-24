from sklearn.metrics import precision_score
import pandas as pd

class PremierLeaguePredictor:
    def __init__(self, randomForest) -> None:
        self.rf = randomForest

    def make_predictions(self, data, predictors, date, date_key):
        training = data[data[date_key] < date]

        test_set = data[data[date_key] > date]

        self.rf.fit(training[predictors], training["target"])

        preds = self.rf.predict(test_set[predictors])

        combined = pd.DataFrame(
            dict(actual=test_set["target"], prediction=preds, index=test_set.index)
        )

        p_acc = precision_score(test_set["target"], preds)

        return combined, p_acc


def rolling_averages(group, cols, new_cols):
    group = group.sort_values("date")

    rolling_stats = group[cols].rolling(3, closed="left").mean()

    group[new_cols] = rolling_stats

    group = group.dropna(subset=new_cols)
    return group


