import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, precision_score
from data import load_data, split_by_time
from gaussian import make_X

df = load_data()
train, val, test = split_by_time(df)


X_train = make_X(train)
y_train = train["Class"].to_numpy()
X_val = make_X(val)
y_val = val["Class"].to_numpy()


model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(X_train, y_train)          


score = model.predict_proba(X_val)[:, 1]


y_pred = (score > np.percentile(score, 99)).astype(int)
print("Logistic (1% συναγερμοί) → Recall:", round(recall_score(y_val, y_pred), 3),
      " Precision:", round(precision_score(y_val, y_pred), 3))


y_pred_05 = model.predict(X_val)
print("Logistic (όριο 0.5)      → Recall:", round(recall_score(y_val, y_pred_05), 3),
      " Precision:", round(precision_score(y_val, y_pred_05), 3),
      " Συναγερμοί:", y_pred_05.sum())

# ---- MLP: νευρωνικό δίκτυο με 2 κρυφά στρώματα ----
from sklearn.neural_network import MLPClassifier

mlp = make_pipeline(
    StandardScaler(),
    MLPClassifier(
        hidden_layer_sizes=(32, 16),   #
        solver="adam",                 
        learning_rate_init=0.001,      
        max_iter=50,                   
        early_stopping=True,           
        random_state=0,                
    ),
)
mlp.fit(X_train, y_train)

score_mlp = mlp.predict_proba(X_val)[:, 1]
y_pred_mlp = (score_mlp > np.percentile(score_mlp, 99)).astype(int)
print("MLP      (1% συναγερμοί) → Recall:", round(recall_score(y_val, y_pred_mlp), 3),
      " Precision:", round(precision_score(y_val, y_pred_mlp), 3))


from sklearn.svm import SVC


frauds = train[train["Class"] == 1]
normals = train[train["Class"] == 0].sample(20000, random_state=0)
small = pd.concat([frauds, normals])

X_small = make_X(small)
y_small = small["Class"].to_numpy()

svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale"))
svm.fit(X_small, y_small)


score_svm = svm.decision_function(X_val)
y_pred_svm = (score_svm > np.percentile(score_svm, 99)).astype(int)
print("SVM      (1% συναγερμοί) → Recall:", round(recall_score(y_val, y_pred_svm), 3),
      " Precision:", round(precision_score(y_val, y_pred_svm), 3))