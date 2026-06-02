import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import joblib 
from pathlib import Path

# Load dataset (path relative to this script)
BASE_DIR = Path(__file__).resolve().parent
data = pd.read_csv(BASE_DIR / "housing.csv")

# Show columns
print(data.columns)

# Example target column
# Change according to your dataset
target = "SalePrice"

# Separate features and target
X = data.drop(target, axis=1)
y = data[target]

# Keep only numerical columns
X = X.select_dtypes(include=np.number)

# Train test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Pipeline
pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),
    ("model", Ridge())
])

# Train model
pipeline.fit(X_train, y_train)

# Prediction
y_pred = pipeline.predict(X_test)

# Accuracy
print("MAE:", mean_absolute_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Save model and features next to this script
joblib.dump(pipeline, BASE_DIR / "model.pkl")

# Save feature columns
joblib.dump(X.columns.tolist(), BASE_DIR / "features.pkl")

print("Model Saved Successfully")