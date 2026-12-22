
import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# 1. LOAD DATA
df = pd.read_csv("data/train.csv")

X = df.drop(columns=["Id", "SalePrice"])
y = df["SalePrice"]


# 2. IDENTIFY FEATURES
numerical_features = X.select_dtypes(
    include=["int64", "float64"]
).columns

categorical_features = X.select_dtypes(
    include=["object"]
).columns


# 3. TRAIN TEST SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# 4. PREPROCESSING
numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features)
])


# 5. RANDOM FOREST MODEL
model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ))
])


# 6. TRAIN MODEL
model.fit(X_train, y_train)

y_pred = model.predict(X_test)


# 7. EVALUATION METRICS
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nRANDOM FOREST EVALUATION")
print("------------------------")
print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)


# 8. ACTUAL VS PREDICTED
plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred, alpha=0.6)

plt.plot(
    [y_test.min(), y_test.max()],
    [y_test.min(), y_test.max()],
    "r--"
)

plt.xlabel("Actual House Price")
plt.ylabel("Predicted House Price")
plt.title("Actual vs Predicted Prices")
plt.tight_layout()
plt.savefig("reports/actual_vs_predicted.png")
plt.show()


# 9. RESIDUAL DISTRIBUTION
residuals = y_test - y_pred

plt.figure(figsize=(8, 6))

sns.histplot(residuals, kde=True)

plt.xlabel("Prediction Error")
plt.title("Residual Distribution")
plt.tight_layout()
plt.savefig("reports/residual_distribution.png")
plt.show()


# 10. FEATURE IMPORTANCE
rf_model = model.named_steps["model"]

feature_names = (
    model.named_steps["preprocessor"].get_feature_names_out()
)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": rf_model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="Importance", ascending=False
).head(20)

print("\nTOP 20 IMPORTANT FEATURES")
print(importance_df.to_string(index=False))

plt.figure(figsize=(10, 8))

sns.barplot(
    data=importance_df,
    x="Importance",
    y="Feature"
)

plt.title("Top 20 Important Features")
plt.tight_layout()
plt.savefig("reports/feature_importance.png")
plt.show()


# 11. ACTUAL VS PREDICTED EXAMPLES
comparison = pd.DataFrame({
    "Actual Price": y_test.values,
    "Predicted Price": y_pred
})

comparison["Difference"] = (
    comparison["Actual Price"] -
    comparison["Predicted Price"]
)

print("\nACTUAL VS PREDICTED EXAMPLES")
print(comparison.head(10).to_string(index=False))


# 12. SAVE MODEL
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

joblib.dump(model, "models/random_forest_model.pkl")

print("\nMODEL SAVED SUCCESSFULLY!")
