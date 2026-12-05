
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)


# 1. Load development dataset
dev = pd.read_csv("results/development_set.csv")

features = ["Age", "Shape", "Margin", "Density"]

X = dev[features]
y = dev["Severity"]


# 2. Preprocessing
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, ["Age"]),
    ("cat", categorical_transformer, ["Shape", "Margin", "Density"])
])


# 3. Logistic Regression
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])


# 4. Cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# 5. Generate out-of-fold probabilities
oof_probabilities = cross_val_predict(
    model,
    X,
    y,
    cv=cv,
    method="predict_proba"
)[:, 1]


# 6. Convert probabilities into predictions
threshold = 0.5

predictions = (oof_probabilities >= threshold).astype(int)


# 7. Confusion matrix
tn, fp, fn, tp = confusion_matrix(
    y,
    predictions,
    labels=[0, 1]
).ravel()


# 8. Evaluation
print("\nOUT-OF-FOLD MODEL EVALUATION")
print("=" * 50)

print("\nCONFUSION MATRIX")
print("TN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)

print("\nCLASSIFICATION METRICS")
print("Accuracy:", round(accuracy_score(y, predictions), 4))
print("Precision:", round(precision_score(y, predictions), 4))
print("Sensitivity:", round(recall_score(y, predictions), 4))
print("Specificity:", round(tn / (tn + fp), 4))
print("F1-score:", round(f1_score(y, predictions), 4))

print("\nROC-AUC:", round(
    roc_auc_score(y, oof_probabilities), 4
))


# 9. Save predictions
results = pd.DataFrame({
    "Actual_Severity": y,
    "Predicted_Probability": oof_probabilities,
    "Predicted_Severity": predictions
})

results.to_csv(
    "results/logistic_regression_oof_predictions.csv",
    index=False
)

print("\nOut-of-fold predictions saved successfully!")



# 10. Threshold analysis

import numpy as np

thresholds = [0.3, 0.4, 0.5, 0.6, 0.7]

print("\nTHRESHOLD ANALYSIS")
print("=" * 75)

for threshold in thresholds:

    # Convert probabilities into binary predictions
    threshold_predictions = (
        oof_probabilities >= threshold
    ).astype(int)

    # Confusion matrix
    tn, fp, fn, tp = confusion_matrix(
        y,
        threshold_predictions,
        labels=[0, 1]
    ).ravel()

    # Calculate metrics
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0
    f1 = f1_score(y, threshold_predictions)
    youden_j = sensitivity + specificity - 1

    print(f"\nThreshold: {threshold}")
    print(f"TN: {tn} | FP: {fp} | FN: {fn} | TP: {tp}")
    print(f"Sensitivity: {sensitivity:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"NPV: {npv:.4f}")
    print(f"F1-score: {f1:.4f}")
    print(f"Youden's J: {youden_j:.4f}")



import matplotlib.pyplot as plt

from sklearn.calibration import calibration_curve
from sklearn.metrics import brier_score_loss


# 11. Probability Calibration

# Brier Score
brier = brier_score_loss(y, oof_probabilities)

print("\nPROBABILITY CALIBRATION")
print("=" * 50)

print("Brier Score:", round(brier, 4))


# Calibration curve
actual_fraction, mean_probability = calibration_curve(
    y,
    oof_probabilities,
    n_bins=10,
    strategy="uniform"
)


# Plot
plt.figure(figsize=(8, 6))

plt.plot(
    mean_probability,
    actual_fraction,
    marker="o",
    label="Logistic Regression"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect Calibration"
)

plt.xlabel("Mean Predicted Probability")
plt.ylabel("Actual Malignant Fraction")

plt.title("Logistic Regression Calibration Curve")

plt.legend()
plt.grid(True)

plt.savefig(
    "results/calibration_curve.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Calibration curve saved successfully!")
