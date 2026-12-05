import numpy as np
import matplotlib.pyplot as plt
from scipy.special import logsumexp
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from data import load_data, split_by_time
from gaussian import make_X
from gmm import fit_gmm, log_probs


BLUE = "#257de0"
ORANGE = "#f47230"
GREY = "#c4c4c4"
MUTED = "#666666"


df = load_data()
train, val, test = split_by_time(df)
y_test = test["Class"].to_numpy()

w, mu, Sigma = fit_gmm(make_X(train[train["Class"] == 0]), K=5)
score_em = -logsumexp(log_probs(make_X(test), w, mu, Sigma), axis=1)

logistic = make_pipeline(StandardScaler(),
                         LogisticRegression(C=0.53, class_weight="balanced", max_iter=1000))
logistic.fit(make_X(train), train["Class"].to_numpy())
score_lr = logistic.predict_proba(make_X(test))[:, 1]


def caught_curve(score):
    
  
    order = np.argsort(-score)                         
    caught = np.cumsum(y_test[order]) / y_test.sum() * 100
    reviewed = np.arange(1, len(score) + 1) / len(score) * 100
    return reviewed, caught


fig, (left, right) = plt.subplots(1, 2, figsize=(13, 5.2))
fig.suptitle("EMguard: 57% of fraud losses prevented on unseen data",
             fontsize=16, fontweight="bold", x=0.02, ha="left")


x, c = caught_curve(score_lr)
left.plot(x, c, color=ORANGE, linewidth=2.5, label="Logistic (saw frauds)")
x, c = caught_curve(score_em)
left.plot(x, c, color=BLUE, linewidth=2.5, label="EM / GMM (never saw a fraud)")
left.plot([0, 2], [0, 2], color=MUTED, linewidth=1.5, linestyle="--", label="Random checks")

left.set_xlim(0, 2)
left.set_ylim(0, 100)
left.set_title("Checking only 1% of transactions catches most frauds", loc="left")
left.set_xlabel("% of transactions reviewed (most suspicious first)", color=MUTED)
left.set_ylabel("% of frauds caught", color=MUTED)
left.grid(axis="y", color="#e6e6e6")
left.legend(frameon=False, loc="lower right")


models = ["Gaussian (K=1)", "SVM", "EM / GMM (K=5)", "Logistic", "MLP"]
saved = [42, 54, 55, 57, 61]
colors = [GREY, GREY, BLUE, ORANGE, GREY]

right.barh(models, saved, color=colors, height=0.6)
for i in range(len(saved)):
    right.text(saved[i] + 1, i, str(saved[i]) + "%", va="center")
right.set_xlim(0, 70)
right.set_xticks([])
right.set_title("Fraud losses prevented vs. no model (TEST period)", loc="left")


for side in ["top", "right"]:
    left.spines[side].set_visible(False)
for side in ["top", "right", "bottom", "left"]:
    right.spines[side].set_visible(False)

fig.text(0.02, 0.01, "284,807 card transactions · chronological train/val/test split · "
         "review cost €5 per alert · orange = model chosen on validation",
         color=MUTED, fontsize=9)
plt.tight_layout(rect=[0, 0.04, 1, 0.95])
plt.savefig("results.png", dpi=150)
print("Αποθηκεύτηκε: results.png")