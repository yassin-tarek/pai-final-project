
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

# Load development dataset
dev = pd.read_csv("results/development_set.csv")

# Predictors and target
features = ["Age", "Shape", "Margin", "Density"]

X = dev[features]
y = dev["Severity"]

# Separate numerical and categorical features
numeric_features = ["Age"]
categorical_features = ["Shape", "Margin", "Density"]

# Numerical preprocessing
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine preprocessing
preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# Complete model pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

# Train model on development data
model.fit(X, y)

# Predict probabilities
probabilities = model.predict_proba(X)[:, 1]

# Display sample predictions
results = pd.DataFrame({
    "Actual_Severity": y,
    "Predicted_Probability": probabilities
})

print("\nLOGISTIC REGRESSION")
print("==============================")

print("\nFirst 10 predictions:")
print(results.head(10))

print("\nTraining completed successfully!")
print("Number of observations:", len(X))
