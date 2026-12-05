import numpy as np
from scipy.special import logsumexp
from sklearn.metrics import recall_score
from data import load_data, split_by_time
from gaussian import make_X
from gmm import fit_gmm, log_probs

df = load_data()
train, val, test = split_by_time(df)
X_normal = make_X(train[train["Class"] == 0])
X_val = make_X(val)
y_val = val["Class"].to_numpy()

for K in [1, 3, 5, 8]:
    w, mu, Sigma = fit_gmm(X_normal, K)
    score = -logsumexp(log_probs(X_val, w, mu, Sigma), axis=1)
    y_pred = (score > np.percentile(score, 99)).astype(int)
    print("   → Recall στο VAL:", round(recall_score(y_val, y_pred), 3))