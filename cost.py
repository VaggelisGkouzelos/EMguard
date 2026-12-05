import numpy as np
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

model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)
score = model.predict_proba(X_val)[:, 1]


print("Χωρίς μοντέλο χάνει:", round(amount[y_val == 1].sum(), 2), "€")
print()


for pct in [0.05, 0.1, 0.2, 0.5, 1, 2, 5]:
    threshold = np.percentile(score, 100 - pct)
    y_pred = (score > threshold).astype(int)

    alarms = y_pred.sum()                              
    caught = ((y_val == 1) & (y_pred == 1)).sum()      
    missed = (y_val == 1) & (y_pred == 0)              
    cost = alarms * REVIEW_COST + amount[missed].sum()

    print(pct, "% →", alarms, "συναγερμοί,", caught, "απάτες πιάστηκαν,",
          "κόστος:", round(cost, 2), "€")