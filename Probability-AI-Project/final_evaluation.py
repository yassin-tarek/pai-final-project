
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    brier_score_loss,
    log_loss
)


# 1. Load both datasets
development = pd.read_csv("results/development_set.csv")
locked_test = pd.read_csv("results/locked_test_set.csv")


# 2. Define features and target
features = ["Age", "Shape", "Margin", "Density"]

X_train = development[features]
y_train = development["Severity"]

X_test = locked_test[features]
y_test = locked_test["Severity"]


# 3. Preprocessing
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
    ("cat", categorical_transformer,
     ["Shape", "Margin", "Density"])
])


# 4. Build model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])


# 5. Train on development set only
model.fit(X_train, y_train)


# 6. Predict probabilities on locked test set
probabilities = model.predict_proba(X_test)[:, 1]


# 7. Apply previously selected threshold
threshold = 0.4

predictions = (probabilities >= threshold).astype(int)


# 8. Confusion matrix
tn, fp, fn, tp = confusion_matrix(
    y_test,
    predictions,
    labels=[0, 1]
).ravel()


# 9. Calculate evaluation metrics
accuracy = accuracy_score(y_test, predictions)
precision = precision_score(y_test, predictions)
sensitivity = recall_score(y_test, predictions)
specificity = tn / (tn + fp)
f1 = f1_score(y_test, predictions)

auc = roc_auc_score(y_test, probabilities)
brier = brier_score_loss(y_test, probabilities)
loss = log_loss(y_test, probabilities)


# 10. Display final results
print("\nFINAL LOCKED TEST EVALUATION")
print("=" * 55)

print("\nTEST SET SIZE:", len(X_test))
print("CLASSIFICATION THRESHOLD:", threshold)

print("\nCONFUSION MATRIX")
print("TN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)

print("\nCLASSIFICATION METRICS")
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Sensitivity:", round(sensitivity, 4))
print("Specificity:", round(specificity, 4))
print("F1-score:", round(f1, 4))

print("\nPROBABILITY METRICS")
print("ROC-AUC:", round(auc, 4))
print("Brier Score:", round(brier, 4))
print("Log-Loss:", round(loss, 4))


# 11. Compare with BI-RADS alone
birads_auc = roc_auc_score(
    y_test,
    locked_test["BI-RADS"]
)

print("\nMODEL COMPARISON")
print("Logistic Regression AUC:", round(auc, 4))
print("BI-RADS AUC:", round(birads_auc, 4))


# 12. Save final predictions
final_results = pd.DataFrame({
    "Actual_Severity": y_test,
    "Predicted_Probability": probabilities,
    "Predicted_Severity": predictions
})

final_results.to_csv(
    "results/final_test_predictions.csv",
    index=False
)

print("\nFinal predictions saved successfully!")
