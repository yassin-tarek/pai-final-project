
import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import log_loss


# 1. Load development data and saved OOF predictions
dev = pd.read_csv("results/development_set.csv")

oof = pd.read_csv(
    "results/logistic_regression_oof_predictions.csv"
)

y = dev["Severity"].to_numpy()

model_probabilities = oof[
    "Predicted_Probability"
].to_numpy()


# 2. Generate cross-validated Null Model probabilities
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

null_probabilities = np.zeros(len(y))

for train_idx, test_idx in cv.split(dev, y):

    # Estimate prevalence using training fold only
    train_prevalence = y[train_idx].mean()

    # Assign same probability to every validation case
    null_probabilities[test_idx] = train_prevalence


# 3. Calculate Log-Likelihood
def calculate_log_likelihood(actual, probabilities):

    # Avoid log(0)
    probabilities = np.clip(
        probabilities, 1e-15, 1 - 1e-15
    )

    ll = np.sum(
        actual * np.log(probabilities)
        + (1 - actual) * np.log(1 - probabilities)
    )

    return ll


model_ll = calculate_log_likelihood(
    y, model_probabilities
)

null_ll = calculate_log_likelihood(
    y, null_probabilities
)


# 4. Calculate Log-Loss
model_loss = log_loss(y, model_probabilities)
null_loss = log_loss(y, null_probabilities)


# 5. Display results
print("\nLOG-LIKELIHOOD ANALYSIS")
print("=" * 50)

print("\nLOGISTIC REGRESSION")
print("Log-Likelihood:", round(model_ll, 4))
print("Log-Loss:", round(model_loss, 4))

print("\nNULL MODEL")
print("Log-Likelihood:", round(null_ll, 4))
print("Log-Loss:", round(null_loss, 4))

print("\nCOMPARISON")
print("Log-Likelihood improvement:",
      round(model_ll - null_ll, 4))

print("Log-Loss reduction:",
      round(null_loss - model_loss, 4))
