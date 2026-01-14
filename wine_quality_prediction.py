# Wine Quality Prediction using Linear Regression

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ---------------------------
# 1. Load Dataset
# ---------------------------
data = pd.read_csv("wine.csv")

print("Dataset Loaded Successfully!")
print(data.head())

# ---------------------------
# 2. Drop Unnecessary Column
# ---------------------------
# 'Id' is not useful for prediction
data = data.drop("Id", axis=1)

# ---------------------------
# 3. Split Features and Target
# ---------------------------
X = data.drop("quality", axis=1)
y = data["quality"]

# ---------------------------
# 4. Train-Test Split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------
# 5. Train Linear Regression Model
# ---------------------------
model = LinearRegression()
model.fit(X_train, y_train)

# ---------------------------
# 6. Make Predictions
# ---------------------------
y_pred = model.predict(X_test)

# ---------------------------
# 7. Evaluate Model
# ---------------------------
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance:")
print("Mean Absolute Error (MAE):", mae)
print("Mean Squared Error (MSE):", mse)
print("Root Mean Squared Error (RMSE):", rmse)
print("R² Score:", r2)

# ---------------------------
# 8. Visualization
# ---------------------------
plt.scatter(y_test, y_pred)
plt.xlabel("Actual Wine Quality")
plt.ylabel("Predicted Wine Quality")
plt.title("Actual vs Predicted Wine Quality")
plt.show()
