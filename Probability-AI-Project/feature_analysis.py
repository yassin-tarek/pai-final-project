
import pandas as pd

# Load development dataset
dev = pd.read_csv("results/development_set.csv")

print("DATASET INFORMATION")
print("==============================")

print("Shape:", dev.shape)

print("\nData types:")
print(dev.dtypes)

print("\nMissing values:")
print(dev.isnull().sum())

print("\nMissing values percentage:")
print((dev.isnull().mean() * 100).round(2))

# Feature distributions by severity
features = ["Age", "Shape", "Margin", "Density"]

for feature in features:

    print(f"\n\n{feature.upper()} DISTRIBUTION")
    print("==============================")

    print(
        pd.crosstab(
            dev[feature],
            dev["Severity"],
            margins=True
        )
    )


import pandas as pd

dev = pd.read_csv("results/development_set.csv")

# 1. Malignancy percentage for categorical features

features = ["Shape", "Margin", "Density"]

for feature in features:

    print(f"\n{feature.upper()} MALIGNANCY RATE")
    print("=" * 40)

    summary = pd.crosstab(
        dev[feature],
        dev["Severity"]
    )

    summary["Total"] = summary.sum(axis=1)

    summary["Malignancy_Rate"] = (
        summary[1] / summary["Total"] * 100
    ).round(2)

    print(summary)


# 2. Age statistics by severity

print("\nAGE STATISTICS BY SEVERITY")
print("=" * 40)

age_summary = dev.groupby("Severity")["Age"].agg(
    ["count", "mean", "median", "std", "min", "max"]
)

print(age_summary.round(2))


# 3. Compare age distributions

print("\nAGE QUARTILES BY SEVERITY")
print("=" * 40)

print(
    dev.groupby("Severity")["Age"]
    .quantile([0.25, 0.50, 0.75])
    .unstack()
    .round(2)
)
