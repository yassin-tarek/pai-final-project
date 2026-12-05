# ==============================
# 1. IMPORTS
# ==============================

import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix


# ==============================
# 2. LOAD DATA
# ==============================

dev = pd.read_csv("results/development_set.csv")

y_actual = dev["Severity"]


# ==============================
# 3. ORIGINAL BI-RADS ANALYSIS
# ==============================

# Your previous experiment


# ==============================
# 4. THRESHOLD ANALYSIS
# ==============================

for threshold in sorted(dev["BI-RADS"].unique()):

    y_pred = (dev["BI-RADS"] >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_actual,
        y_pred,
        labels=[0, 1]
    ).ravel()

    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)

    ppv = tp / (tp + fp) if (tp + fp) else 0

    lr_positive = (
        sensitivity / (1 - specificity)
        if specificity != 1 else float("inf")
    )

    print(f"\nThreshold: {threshold}")
    print(f"Sensitivity: {sensitivity:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"PPV: {ppv:.4f}")
    print(f"LR+: {lr_positive:.4f}")


# Investigate BI-RADS values

print("\nBI-RADS VALUE COUNTS")
print("=" * 40)

print(dev["BI-RADS"].value_counts().sort_index())

print("\nUNUSUAL BI-RADS RECORDS")
print("=" * 40)

print(
    dev.loc[
        ~dev["BI-RADS"].isin([1, 2, 3, 4, 5]),
        ["BI-RADS", "Age", "Shape", "Margin",
         "Density", "Severity"]
    ]
)


# ==============================
# DATA QUALITY INVESTIGATION
# ==============================

# Load original raw dataset
raw = pd.read_csv(
    "data/mammographic_masses.data",
    header=None,
    na_values="?"
)

raw.columns = [
    "BI-RADS", "Age", "Shape",
    "Margin", "Density", "Severity"
]

print("\nORIGINAL DATASET BI-RADS DISTRIBUTION")
print(raw["BI-RADS"].value_counts(dropna=False).sort_index())

print("\nUNEXPECTED BI-RADS VALUES IN ORIGINAL DATA")
unexpected = raw[
    ~raw["BI-RADS"].isin([1, 2, 3, 4, 5])
]

print(unexpected.to_string())

print("\nNUMBER OF UNEXPECTED RECORDS:")
print(len(unexpected))


# ==================================
# BI-RADS DIAGNOSTIC DATA PREPARATION
# ==================================

# Load original dataset
raw = pd.read_csv(
    "data/mammographic_masses.data",
    header=None,
    na_values="?"
)

raw.columns = [
    "BI-RADS", "Age", "Shape",
    "Margin", "Density", "Severity"
]

# Keep only documented BI-RADS values
valid_birads = raw[
    raw["BI-RADS"].between(1, 5)
].copy()

print("\nBI-RADS DATA CLEANING")
print("=" * 40)

print("Original records:", len(raw))
print("Eligible records:", len(valid_birads))
print("Excluded records:", len(raw) - len(valid_birads))

print("\nSeverity distribution:")
print(valid_birads["Severity"].value_counts())

print("\nBI-RADS distribution:")
print(valid_birads["BI-RADS"].value_counts().sort_index())

# Save diagnostic dataset
valid_birads.to_csv(
    "results/birads_analysis.csv",
    index=False
)

print("\nClean BI-RADS dataset saved successfully.")


from sklearn.model_selection import train_test_split

development, locked_test = train_test_split(
    valid_birads,
    test_size=0.20,
    random_state=42,
    stratify=valid_birads["Severity"]
)

development.to_csv(
    "results/development_set.csv",
    index=False
)

locked_test.to_csv(
    "results/locked_test_set.csv",
    index=False
)

print("\nNEW DATA SPLIT")
print("=" * 40)

print("Development:", development.shape)
print("Locked test:", locked_test.shape)

print("\nDevelopment severity:")
print(development["Severity"].value_counts())

print("\nLocked test severity:")
print(locked_test["Severity"].value_counts())
