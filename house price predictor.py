# ==========================================
# House Price Prediction using Linear Regression
# California Housing Dataset
# PyCharm Compatible - Error Free
# ==========================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# ------------------------------------------
# STEP 1: Load Dataset
# ------------------------------------------
df = pd.read_csv("california_housing.csv")

print("First 5 rows:")
print(df.head())
print("\nDataset Shape:", df.shape)
print("\nDataset Info:")
print(df.info())

# ------------------------------------------
# STEP 2: Handle Missing Values (NUMERIC ONLY)
# ------------------------------------------
print("\nMissing values before handling:")
print(df.isnull().sum())

numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())

print("\nMissing values after handling:")
print(df.isnull().sum())

# ------------------------------------------
# STEP 3: EDA - Correlation Heatmap
# ------------------------------------------
numeric_df = df[numeric_cols]

plt.figure(figsize=(10, 6))
sns.heatmap(numeric_df.corr(), cmap="coolwarm")
plt.title("Correlation Heatmap (Numeric Features)")
plt.tight_layout()
plt.show()

# ------------------------------------------
# STEP 4: Encode Categorical Column
# ------------------------------------------
df = pd.get_dummies(df, columns=["ocean_proximity"], drop_first=True)

print("\nColumns after one-hot encoding:")
print(df.columns.tolist())

# ------------------------------------------
# STEP 5: Feature & Target Split
# ------------------------------------------
X = df.drop("median_house_value", axis=1)
y = df["median_house_value"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------------------
# STEP 6: Train Linear Regression Model
# ------------------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# ------------------------------------------
# STEP 7: Prediction & Evaluation
# ------------------------------------------
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = mean_squared_error(y_test, y_pred, squared=False)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")
print("MAE :", mae)
print("RMSE:", rmse)
print("R²  :", r2)

# ------------------------------------------
# STEP 8: Visualization
# ------------------------------------------
# Actual vs Predicted
plt.scatter(y_test, y_pred, alpha=0.4)
plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")
plt.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()], "r")
plt.tight_layout()
plt.show()

# Residual Plot
residuals = y_test - y_pred
plt.scatter(y_pred, residuals, alpha=0.4)
plt.axhline(0, color="red")
plt.xlabel("Predicted Values")
plt.ylabel("Residuals")
plt.title("Residual Plot")
plt.tight_layout()
plt.show()

# ------------------------------------------
# STEP 9: Save Model
# ------------------------------------------
joblib.dump(model, "linear_regression_house_price.pkl")
print("\nModel saved successfully as linear_regression_house_price.pkl")
