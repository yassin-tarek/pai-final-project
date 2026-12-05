
import pandas as pd
import numpy as np

from scipy.stats import mannwhitneyu, chi2_contingency
from statsmodels.stats.multitest import multipletests

dev = pd.read_csv("results/development_set.csv")

results = []

# =====================================
# 1. AGE: RANK-BISERIAL CORRELATION
# =====================================

benign_age = dev.loc[
    dev["Severity"] == 0, "Age"
].dropna()

malignant_age = dev.loc[
    dev["Severity"] == 1, "Age"
].dropna()

u_stat, p_age = mannwhitneyu(
    benign_age,
    malignant_age,
    alternative="two-sided"
)

n_benign = len(benign_age)
n_malignant = len(malignant_age)

# SciPy's U statistic is for the first sample.
# Positive value here means the malignant group tends
# to have higher ages.
rank_biserial = (
    1 - (2 * u_stat) / (n_benign * n_malignant)
)

results.append({
    "Feature": "Age",
    "P_value": p_age,
    "Effect_Size": rank_biserial,
    "Effect_Type": "Rank-biserial"
})

# =====================================
# 2. CATEGORICAL FEATURES: CRAMER'S V
# =====================================

for feature in ["Shape", "Margin", "Density"]:

    table = pd.crosstab(
        dev[feature],
        dev["Severity"]
    )

    chi2, p_value, dof, expected = chi2_contingency(
        table
    )

    n = table.to_numpy().sum()

    rows, cols = table.shape

    cramer_v = np.sqrt(
        chi2 / (n * min(rows - 1, cols - 1))
    )

    results.append({
        "Feature": feature,
        "P_value": p_value,
        "Effect_Size": cramer_v,
        "Effect_Type": "Cramer's V"
    })

# =====================================
# 3. HOLM CORRECTION
# =====================================

results_df = pd.DataFrame(results)

reject, adjusted_p, _, _ = multipletests(
    results_df["P_value"],
    alpha=0.05,
    method="holm"
)

results_df["Adjusted_P"] = adjusted_p
results_df["Reject_H0"] = reject

print("\nEFFECT SIZE AND HOLM CORRECTION")
print("================================")

print(results_df.to_string(index=False))

print("\nSIGNIFICANCE LEVEL: 0.05")


