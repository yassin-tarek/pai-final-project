
import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix

# Load NEW development set
dev = pd.read_csv("results/development_set.csv")

y_actual = dev["Severity"]

print("NEW BI-RADS THRESHOLD ANALYSIS")
print("=" * 55)

for threshold in [2, 3, 4, 5]:

    y_pred = (dev["BI-RADS"] >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_actual,
        y_pred,
        labels=[0, 1]
    ).ravel()

    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)

    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0

    npv = tn / (tn + fn) if (tn + fn) > 0 else 0

    lr_positive = (
        sensitivity / (1 - specificity)
        if specificity != 1 else float("inf")
    )

    lr_negative = (
        (1 - sensitivity) / specificity
        if specificity != 0 else float("inf")
    )

    print(f"\nThreshold: {threshold}")
    print(f"TN: {tn} | FP: {fp} | FN: {fn} | TP: {tp}")
    print(f"Sensitivity: {sensitivity:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"PPV: {ppv:.4f}")
    print(f"NPV: {npv:.4f}")
    print(f"LR+: {lr_positive:.4f}")
    print(f"LR-: {lr_negative:.4f}")


from sklearn.metrics import roc_curve, roc_auc_score
import matplotlib.pyplot as plt

y_actual = dev["Severity"]
y_score = dev["BI-RADS"]

# Calculate ROC curve
fpr, tpr, thresholds = roc_curve(y_actual, y_score)

# Calculate AUC
auc = roc_auc_score(y_actual, y_score)

print("\nROC ANALYSIS")
print("==============================")
print(f"AUC: {auc:.4f}")

# Plot ROC curve
plt.figure(figsize=(7, 6))

plt.plot(fpr, tpr, label=f"BI-RADS (AUC = {auc:.4f})")
plt.plot([0, 1], [0, 1], linestyle="--", label="Random classifier")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - BI-RADS")
plt.legend()
plt.grid()
plt.show()

import numpy as np
from sklearn.metrics import roc_auc_score

# Original data
y_actual = dev["Severity"].to_numpy()
y_score = dev["BI-RADS"].to_numpy()

# Separate malignant and benign observations
malignant_scores = y_score[y_actual == 1]
benign_scores = y_score[y_actual == 0]

# Bootstrap settings
n_iterations = 2000
rng = np.random.default_rng(42)

bootstrap_aucs = []

for i in range(n_iterations):

    # Resample each class independently
    sampled_malignant = rng.choice(
        malignant_scores,
        size=len(malignant_scores),
        replace=True
    )

    sampled_benign = rng.choice(
        benign_scores,
        size=len(benign_scores),
        replace=True
    )

    # Combine samples
    sampled_scores = np.concatenate([
        sampled_benign,
        sampled_malignant
    ])

    sampled_labels = np.concatenate([
        np.zeros(len(sampled_benign)),
        np.ones(len(sampled_malignant))
    ])

    # Calculate AUC
    auc_value = roc_auc_score(
        sampled_labels,
        sampled_scores
    )

    bootstrap_aucs.append(auc_value)

# Calculate confidence interval
lower_bound = np.percentile(bootstrap_aucs, 2.5)
upper_bound = np.percentile(bootstrap_aucs, 97.5)

print("\nBOOTSTRAP AUC CONFIDENCE INTERVAL")
print("=================================")
print(f"Original AUC: {roc_auc_score(y_actual, y_score):.4f}")
print(f"95% CI: ({lower_bound:.4f}, {upper_bound:.4f})")  
