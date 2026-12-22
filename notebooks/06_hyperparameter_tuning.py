
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import joblib
import os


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


# 5. RANDOM FOREST PIPELINE
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestRegressor(
        random_state=42,
        n_jobs=-1
    ))
])


# 6. HYPERPARAMETER SEARCH SPACE
param_grid = {
    "model__n_estimators": [100, 200, 300, 400],
    "model__max_depth": [None, 10, 20, 30, 40],
    "model__min_samples_split": [2, 5, 10],
    "model__min_samples_leaf": [1, 2, 4],
    "model__max_features": ["sqrt", 0.5, 1.0]
}


# 7. RANDOMIZED SEARCH
random_search = RandomizedSearchCV(
    estimator=pipeline,
    param_distributions=param_grid,
    n_iter=20,
    cv=5,
    scoring="neg_root_mean_squared_error",
    random_state=42,
    n_jobs=-1,
    verbose=2
)


print("\nSTARTING HYPERPARAMETER TUNING...")

random_search.fit(X_train, y_train)


# 8. BEST PARAMETERS
print("\nBEST PARAMETERS:")
print(random_search.best_params_)

print("\nBEST CROSS VALIDATION RMSE:")
print(-random_search.best_score_)


# 9. EVALUATE ON TEST DATA
best_model = random_search.best_estimator_

y_pred = best_model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)

print("\nTUNED MODEL RESULTS")
print("-------------------")
print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)


# 10. SAVE MODEL
os.makedirs("models", exist_ok=True)

joblib.dump(
    best_model,
    "models/tuned_random_forest_model.pkl"
)

print("\nTUNED MODEL SAVED SUCCESSFULLY!")


# 11. SAVE SEARCH RESULTS
results = pd.DataFrame(random_search.cv_results_)

results = results.sort_values("rank_test_score")

results.to_csv(
    "reports/hyperparameter_results.csv",
    index=False
)

print("\nHYPERPARAMETER RESULTS SAVED!")
