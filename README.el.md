🇬🇧 [English](README.md) | 🇬🇷 **Ελληνικά**

# EMguard

Εντοπισμός απάτης σε 284.807 συναλλαγές με κάρτα (0,17% απάτες). Υλοποίησα από το μηδέν τον EM για Gaussian Mixture
Models και τον σύγκρινα με μοντέλα με επίβλεψη. Το μοντέλο που διάλεξα απέτρεψε το 57% των απωλειών στο test set.

![Αποτελέσματα](results.png)

**Από τα μαθήματα του MSc:** EM / GMM από το μηδέν σε NumPy · Gaussian & Mahalanobis ·
logistic regression, MLP, SVM, πάνω στο perceptron που υλοποίησα σε MATLAB ·
χρονολογικό train/val/test, Optuna, precision/recall

| Μοντέλο | Εκπαιδεύτηκε σε απάτες; | Απώλειες που αποφεύχθηκαν |
|---|---|---|
| EM / GMM (δική μου υλοποίηση) | όχι | 55% |
| Logistic regression (επιλέχθηκε στο validation, πριν δω το test set) | ναι | 57% |

**Τι έμαθα:** ο EM δεν είδε ποτέ απάτη αλλά έφτασε κοντά στο μοντέλο με επίβλεψη ·
το accuracy παραπλανά εδώ (πάντα «κανονική» = 99,9%) · με 75 απάτες στο test, οι μικρές διαφορές είναι θόρυβος.

```bash
pip install -r requirements.txt && python final.py
```

*MSc στην Τεχνητή Νοημοσύνη, Πανεπιστήμιο Πειραιώς · Δεδομένα: Dal Pozzolo κ.ά., IEEE CIDM 2015 (OpenML 1597)*