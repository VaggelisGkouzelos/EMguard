

import numpy as np
from data import load_data, split_by_time
from sklearn.metrics import recall_score, precision_score

def make_X(df):
    X = df.drop(columns=["Class"]).copy()
    
    X["Amount"] = np.log1p(X["Amount"])
    return X.to_numpy()        

if __name__ == "__main__":
    df = load_data()
    train, val, test = split_by_time(df)

    
    normal = train[train["Class"] == 0]
    X_normal = make_X(normal)
    X_val = make_X(val)
    y_val = val["Class"].to_numpy()

    
    mu = X_normal.mean(axis=0)                
    Sigma = np.cov(X_normal, rowvar=False)    
    Sigma_inv = np.linalg.inv(Sigma)           

    print("X_normal:", X_normal.shape, " μ:", mu.shape, " Σ:", Sigma.shape)

    
    diff = X_val - mu                                  
    d2 = np.sum((diff @ Sigma_inv) * diff, axis=1)     
    print("Μέσο d² κανονικών:", d2[y_val == 0].mean())
    print("Μέσο d² απατών:   ", d2[y_val == 1].mean())

    threshold = np.percentile(d2, 99)
    print("Όριο d²:", threshold)

    y_pred = (d2 > threshold).astype(int)

    print("Συναγερμοί:", y_pred.sum())
    print("Recall   :", recall_score(y_val, y_pred))
    print("Precision:", precision_score(y_val, y_pred))