
import pandas as pd

# 1. Load development dataset
dev = pd.read_csv("results/development_set.csv")

# 2. Calculate prior probabilities
total = len(dev)

malignant_count = (dev["Severity"] == 1).sum()
benign_count = (dev["Severity"] == 0).sum()

prior_malignant = malignant_count / total
prior_benign = benign_count / total

print("BAYESIAN PROBABILITY ANALYSIS")
print("=" * 50)

print("\nPRIOR PROBABILITIES")
print("P(Malignant):", round(prior_malignant, 4))
print("P(Benign):", round(prior_benign, 4))


# 3. Calculate probabilities for each BI-RADS category
print("\nPOSTERIOR PROBABILITIES")
print("=" * 50)

for birads in sorted(dev["BI-RADS"].dropna().unique()):

    category_data = dev[dev["BI-RADS"] == birads]

    category_count = len(category_data)

    malignant_in_category = (
        category_data["Severity"] == 1
    ).sum()

    # Likelihood
    likelihood = malignant_in_category / malignant_count

    # Evidence
    evidence = category_count / total

    # Bayes' theorem
    posterior = (
        likelihood * prior_malignant
    ) / evidence

    print(f"\nBI-RADS = {birads}")
    print("Number of cases:", category_count)
    print("P(BI-RADS | Malignant):", round(likelihood, 4))
    print("P(BI-RADS):", round(evidence, 4))
    print("P(Malignant | BI-RADS):", round(posterior, 4))
