🇬🇧 **English** | 🇬🇷 [Ελληνικά](README.el.md)

# EMguard

Fraud detection on 284,807 card transactions (0.17% fraud). I implemented EM for Gaussian Mixture Models from scratch
and compared it with supervised models. My chosen model prevented 57% of fraud losses on the test set.

![Results](results.png)

**From my MSc courses:** EM / GMM from scratch in NumPy · Gaussian & Mahalanobis -
logistic regression, MLP, SVM, building on the perceptron I implemented in MATLAB·
chronological train/val/test, Optuna, precision/recall 

| Model | Trained on frauds? | Losses prevented |
|---|---|---|
| EM / GMM (my implementation) | no | 55% |
| Logistic regression  | yes | 57% | chosen on validation, before looking at the test set.

**What I learned:** the EM model never saw a fraud but came close to the supervised model ·
accuracy is misleading here (always "normal" = 99.9%) · with 75 test frauds, small differences are noise.

```bash
pip install -r requirements.txt && python final.py
```

**MSc in AI, University of Piraeus · Data: Dal Pozzolo et al., IEEE CIDM 2015 (OpenML 1597)**