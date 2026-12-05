import numpy as np
import optuna
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from data import load_data, split_by_time
from gaussian import make_X

REVIEW_COST = 5.0

df = load_data()
train, val, test = split_by_time(df)
X_train = make_X(train)
y_train = train["Class"].to_numpy()
X_val = make_X(val)
y_val = val["Class"].to_numpy()
amount = val["Amount"].to_numpy()


def best_cost(score):
   
    costs = []
    for pct in [0.05, 0.1, 0.2, 0.5, 1, 2, 5]:
        y_pred = (score > np.percentile(score, 100 - pct)).astype(int)
        missed = (y_val == 1) & (y_pred == 0)
        costs.append(y_pred.sum() * REVIEW_COST + amount[missed].sum())
    return min(costs)


def objective(trial):
    
    C = trial.suggest_float("C", 0.001, 100, log=True)
    cw = trial.suggest_categorical("class_weight", [None, "balanced"])

    model = make_pipeline(StandardScaler(),
                          LogisticRegression(C=C, class_weight=cw, max_iter=1000))
    model.fit(X_train, y_train)
    return best_cost(model.predict_proba(X_val)[:, 1])


optuna.logging.set_verbosity(optuna.logging.WARNING)   
study = optuna.create_study(direction="minimize",       
                            sampler=optuna.samplers.TPESampler(seed=0))
study.optimize(objective, n_trials=30)                  

print("Καλύτερες ρυθμίσεις:", study.best_params)
print("Κόστος με αυτές:    ", round(study.best_value, 2), "€")
print("Κόστος χωρίς tuning: 5080.11 € (από το cost.py)")