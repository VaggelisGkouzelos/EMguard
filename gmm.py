import numpy as np
from scipy.stats import multivariate_normal     
from scipy.special import logsumexp             
from sklearn.metrics import recall_score, precision_score
from data import load_data, split_by_time
from gaussian import make_X


def log_probs(X, w, mu, Sigma):
    
    cols = []
    for k in range(len(w)):
        cols.append(np.log(w[k]) + multivariate_normal.logpdf(X, mu[k], Sigma[k]))
    return np.column_stack(cols)     


def fit_gmm(X, K, n_iter=30):
    n, d = X.shape                                  

    
    rng = np.random.default_rng(0)                   
    w = np.ones(K) / K
    mu = X[rng.choice(n, K, replace=False)]
    Sigma = [np.cov(X, rowvar=False) for k in range(K)]

    for it in range(n_iter):
        
        lp = log_probs(X, w, mu, Sigma)
        ll = logsumexp(lp, axis=1)                   
        gamma = np.exp(lp - ll[:, None])             

        Nk = gamma.sum(axis=0)
        
        w = Nk / n                                   
        mu = (gamma.T @ X) / Nk[:, None]             
        for k in range(K):
            diff = X - mu[k]
            Sigma[k] = (gamma[:, k, None] * diff).T @ diff / Nk[k]   
            Sigma[k] += 1e-6 * np.eye(d)             

    print("K =", K, " τελική log-likelihood:", round(ll.mean(), 3))

    return w, mu, Sigma


if __name__ == "__main__":
    df = load_data()
    train, val, test = split_by_time(df)
    X_normal = make_X(train[train["Class"] == 0])   
    X_val = make_X(val)
    y_val = val["Class"].to_numpy()

    w, mu, Sigma = fit_gmm(X_normal, K=5)
    print("Μερίδια καμπανών w:", np.round(w, 3))

    
    score = -logsumexp(log_probs(X_val, w, mu, Sigma), axis=1)

    
    y_pred = (score > np.percentile(score, 99)).astype(int)
    print("Recall   :", recall_score(y_val, y_pred))
    print("Precision:", precision_score(y_val, y_pred))