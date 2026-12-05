
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import make_scorer, recall_score


# 1. Load development dataset
dev = pd.read_csv("results/development_set.csv")

features = ["Age", "Shape", "Margin", "Density"]

X = dev[features]
y = dev["Severity"]


# 2. Preprocessing
numeric_features = ["Age"]
categorical_features = ["Shape", "Margin", "Density"]

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])


# 3. Logistic Regression model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])


# 4. Stratified 5-Fold Cross-Validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


# 5. Evaluation metrics
scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "sensitivity": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "specificity": make_scorer(
        recall_score,
        pos_label=0
    )
}


# 6. Evaluate model
scores = cross_validate(
    model,
    X,
    y,
    cv=cv,
    scoring=scoring
)


# 7. Display results
print("\nLOGISTIC REGRESSION - 5 FOLD CROSS VALIDATION")
print("=" * 55)

for metric in scoring:
    values = scores["test_" + metric]

    print(f"\n{metric.upper()}")
    print("Fold scores:", values)
    print("Mean:", round(values.mean(), 4))
    print("Standard deviation:", round(values.std(), 4))




from sklearn.metrics import roc_auc_score

# Compare BI-RADS and Logistic Regression
# using exactly the same validation folds

birads_auc_scores = []

for train_idx, test_idx in cv.split(X, y):

    # Get the validation observations
    y_test = y.iloc[test_idx]

    # BI-RADS scores for these observations
    birads_scores = dev.iloc[test_idx]["BI-RADS"]

    # Calculate BI-RADS ROC-AUC
    auc = roc_auc_score(y_test, birads_scores)

    birads_auc_scores.append(auc)


# Logistic Regression AUC from previous cross-validation
logistic_auc_scores = scores["test_roc_auc"]


print("\nMODEL COMPARISON")
print("=" * 55)

print("\nBI-RADS:")
print("Fold AUC:", birads_auc_scores)
print("Mean AUC:", round(
    sum(birads_auc_scores) / len(birads_auc_scores), 4
))

print("\nLOGISTIC REGRESSION:")
print("Fold AUC:", logistic_auc_scores)
print("Mean AUC:", round(logistic_auc_scores.mean(), 4))
