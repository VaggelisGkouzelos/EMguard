import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.metrics import recall_score, precision_score
from data import load_data, split_by_time
from gaussian import make_X
from gmm import fit_gmm, log_probs

REVIEW_COST = 5.0

df = load_data()
train, val, test = split_by_time(df)
X_train, y_train = make_X(train), train["Class"].to_numpy()
X_val, y_val = make_X(val), val["Class"].to_numpy()
X_test, y_test = make_X(test), test["Class"].to_numpy()
amount_val = val["Amount"].to_numpy()
amount_test = test["Amount"].to_numpy()


def cost(score, threshold, y, amount):
    y_pred = (score > threshold).astype(int)
    missed = (y == 1) & (y_pred == 0)
    return y_pred.sum() * REVIEW_COST + amount[missed].sum()


def report(name, score_val, score_test):
    
    best_threshold = None
    best_cost = None
    for pct in [0.05, 0.1, 0.2, 0.5, 1, 2, 5]:
        threshold = np.percentile(score_val, 100 - pct)
        c = cost(score_val, threshold, y_val, amount_val)
        if best_cost is None or c < best_cost:
            best_cost = c
            best_threshold = threshold

    #
    y_pred = (score_test > best_threshold).astype(int)
    print(name, "| συναγερμοί:", y_pred.sum(),
          "| απάτες:", y_pred[y_test == 1].sum(), "/ 75",
          "| recall:", round(recall_score(y_test, y_pred), 3),
          "| precision:", round(precision_score(y_test, y_pred), 3),
          "| κόστος:", round(cost(score_test, best_threshold, y_test, amount_test), 2), "€")


print("Χωρίς μοντέλο η τράπεζα χάνει:", round(amount_test[y_test == 1].sum(), 2), "€")


X_normal = make_X(train[train["Class"] == 0])
for K in [1, 5]:
    w, mu, Sigma = fit_gmm(X_normal, K)
    report("GMM K=" + str(K),
           -logsumexp(log_probs(X_val, w, mu, Sigma), axis=1),
           -logsumexp(log_probs(X_test, w, mu, Sigma), axis=1))


logistic = make_pipeline(StandardScaler(),
                         LogisticRegression(C=0.53, class_weight="balanced", max_iter=1000))
logistic.fit(X_train, y_train)
report("Logistic", logistic.predict_proba(X_val)[:, 1], logistic.predict_proba(X_test)[:, 1])

mlp = make_pipeline(StandardScaler(),
                    MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=50,
                                  early_stopping=True, random_state=0))
mlp.fit(X_train, y_train)
report("MLP", mlp.predict_proba(X_val)[:, 1], mlp.predict_proba(X_test)[:, 1])

small = pd.concat([train[train["Class"] == 1],
                   train[train["Class"] == 0].sample(20000, random_state=0)])
svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0, gamma="scale"))
svm.fit(make_X(small), small["Class"].to_numpy())
report("SVM", svm.decision_function(X_val), svm.decision_function(X_test))