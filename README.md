🇬🇧 **English** | 🇬🇷 [Ελληνικά](README.el.md)

# EMguard

**A system that helps a bank catch card fraud and lose less money.**

A bank processes thousands of payments a day. Only a few are fraud, but staff cannot check them all.
EMguard gives every payment a **suspicion score**, so staff check the most suspicious ones first.
On 284,807 real payments, where only 1 in 578 was fraud, **the bank lost 57% less money** than without the system,
while reviewing less than 1% of payments.

*Technically:* I implemented the EM algorithm for Gaussian Mixture Models from scratch and compared it with supervised models.


![Results](results.png)

**From my MSc courses:** EM / GMM from scratch in NumPy · Gaussian & Mahalanobis ·
logistic regression, MLP, SVM, building on the perceptron I implemented in MATLAB ·
chronological train/val/test, Optuna, precision/recall

## What I tried
1. **Baseline:** always predict "normal" → 99.9% accuracy, 0 frauds caught.
2. **Unsupervised:** one Gaussian (Mahalanobis), then EM with K = 1, 3, 5, 8 bells, trained only on normal transactions. K = 5 was best on validation; K = 8 overfitted.
3. **Supervised:** logistic regression, MLP and SVM, trained on frauds too.
4. **Tuning and decision:** Optuna for the logistic regression, and an alert threshold that minimises cost in € (€5 per review + every missed fraud).
5. **Test set:** opened once at the end, with everything chosen on validation.

## Results on the test set (75 frauds)
| Model | Trained on frauds? | Losses prevented |
|---|---|---|
| EM / GMM (my implementation) | no | 55% |
| Logistic regression (chosen on validation) | yes | 57% |
| MLP / SVM | yes | 61% / 54% |

## Conclusion
The EM model never saw a fraud, but it came within 2 points of the supervised model, because it learns what *normal* looks like and flags anything unusual.
Accuracy was misleading, so I judged the models by recall, precision and money lost.
The simple logistic regression was as good as the complex models; I kept it and did not switch after seeing the test set, since with 75 frauds small differences are noise.

```bash
pip install -r requirements.txt && python final.py
```

*MSc in AI, University of Piraeus · Data: Dal Pozzolo et al., IEEE CIDM 2015 (OpenML 1597)*