
import pandas as pd
import numpy as np

from scipy.stats import mannwhitneyu, chi2_contingency

# Load development dataset
dev = pd.read_csv("results/development_set.csv")

print("HYPOTHESIS TESTING")
print("==============================")

# =====================================
# 1. AGE: MANN-WHITNEY U TEST
# =====================================

benign_age = dev.loc[
    dev["Severity"] == 0, "Age"
].dropna()

malignant_age = dev.loc[
    dev["Severity"] == 1, "Age"
].dropna()

statistic, p_value = mannwhitneyu(
    benign_age,
    malignant_age,
    alternative="two-sided"
)

print("\nAGE - MANN-WHITNEY U TEST")
print("------------------------------")

print("U statistic:", statistic)
print("P-value:", p_value)

# =====================================
# 2. CATEGORICAL FEATURES:
#    CHI-SQUARE TEST
# =====================================

features = ["Shape", "Margin", "Density"]

for feature in features:

    table = pd.crosstab(
        dev[feature],
        dev["Severity"]
    )

    chi2, p_value, dof, expected = chi2_contingency(
        table
    )

    print(f"\n{feature.upper()} - CHI-SQUARE TEST")
    print("------------------------------")

    print("Chi-square statistic:", chi2)
    print("Degrees of freedom:", dof)
    print("P-value:", p_value)

    print("Minimum expected frequency:",
          expected.min())

    print("Expected cells below 5:",
          (expected < 5).sum())

    if (expected < 5).any():
        print("WARNING: Some expected counts are below 5.")
    else:
        print("Expected-count condition looks acceptable.")

# =====================================
# 3. INTERPRETATION
# =====================================

print("\nSIGNIFICANCE LEVEL: 0.05")
print("==============================")
