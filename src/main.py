
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


df = pd.read_excel("data/Data_Train.xlsx")

print("Shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nMissing Values:\n", df.isnull().sum())
print("\nData Types:\n", df.dtypes)
print("\nFirst 5 Rows:\n", df.head())


plt.figure(figsize=(10,5))
sns.countplot(data=df, y="Airline", order=df["Airline"].value_counts().index)
plt.title("Number of Flights by Airline")
plt.show()


plt.figure(figsize=(6,4))
sns.countplot(data=df, x="Source", order=df["Source"].value_counts().index)
plt.title("Flights by Source")
plt.show()


plt.figure(figsize=(6,4))
sns.countplot(data=df, x="Destination", order=df["Destination"].value_counts().index)
plt.title("Flights by Destination")
plt.show()


plt.figure(figsize=(6,4))
sns.countplot(data=df, x="Total_Stops", order=df["Total_Stops"].value_counts().index)
plt.title("Flights by Total Stops")
plt.show()


plt.figure(figsize=(8,5))
sns.histplot(df["Price"], bins=50, kde=True)
plt.title("Distribution of Flight Prices")
plt.show()


df["Date_of_Journey"] = pd.to_datetime(df["Date_of_Journey"], format="%d/%m/%Y")
df["Journey_day"] = df["Date_of_Journey"].dt.day
df["Journey_month"] = df["Date_of_Journey"].dt.month


df.drop("Date_of_Journey", axis=1, inplace=True)


df["Dep_Time"] = pd.to_datetime(df["Dep_Time"])
df["Dep_hour"] = df["Dep_Time"].dt.hour
df["Dep_minute"] = df["Dep_Time"].dt.minute
df.drop("Dep_Time", axis=1, inplace=True)


df["Arrival_Time"] = pd.to_datetime(df["Arrival_Time"], errors='coerce')
df["Arrival_hour"] = df["Arrival_Time"].dt.hour
df["Arrival_minute"] = df["Arrival_Time"].dt.minute
df.drop("Arrival_Time", axis=1, inplace=True)


def convert_duration(x):
    x = x.strip()
    hours = 0
    minutes = 0
    if "h" in x:
        hours = int(x.split("h")[0].strip())
        x = x.split("h")[1]
    if "m" in x:
        minutes = int(x.replace("m","").strip())
    return hours * 60 + minutes

df["Duration_minutes"] = df["Duration"].apply(convert_duration)
df.drop("Duration", axis=1, inplace=True)


df["Total_Stops"] = df["Total_Stops"].replace({
    "non-stop": 0,
    "1 stop": 1,
    "2 stops": 2,
    "3 stops": 3,
    "4 stops": 4
})
df["Total_Stops"] = df["Total_Stops"].fillna(0).astype(int)


df.drop(["Route", "Additional_Info"], axis=1, inplace=True)


print("\nPreprocessed Data (first 5 rows):\n", df.head())

df_encoded = pd.get_dummies(df, columns=["Airline", "Source", "Destination"], drop_first=True)

print("\nShape after encoding:", df_encoded.shape)
print("\nEncoded columns:\n", df_encoded.columns)
print("\nSample rows:\n", df_encoded.head())

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np


X = df_encoded.drop("Price", axis=1)
y = df_encoded["Price"]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Train shape:", X_train.shape, "Test shape:", X_test.shape)


lr = LinearRegression()
lr.fit(X_train, y_train)


y_pred = lr.predict(X_test)


mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

print("\nModel Performance (Linear Regression):")
print("MAE :", mae)
print("RMSE:", rmse)
print("R² Score:", r2)

from sklearn.ensemble import RandomForestRegressor


rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)


y_pred_rf = rf.predict(X_test)

mae_rf = mean_absolute_error(y_test, y_pred_rf)
mse_rf = mean_squared_error(y_test, y_pred_rf)
rmse_rf = np.sqrt(mse_rf)
r2_rf = r2_score(y_test, y_pred_rf)

print("\nModel Performance (Random Forest):")
print("MAE :", mae_rf)
print("RMSE:", rmse_rf)
print("R² Score:", r2_rf)

from xgboost import XGBRegressor


xgb = XGBRegressor(n_estimators=500, learning_rate=0.1, max_depth=7, random_state=42, n_jobs=-1)
xgb.fit(X_train, y_train)


y_pred_xgb = xgb.predict(X_test)


mae_xgb = mean_absolute_error(y_test, y_pred_xgb)
mse_xgb = mean_squared_error(y_test, y_pred_xgb)
rmse_xgb = np.sqrt(mse_xgb)
r2_xgb = r2_score(y_test, y_pred_xgb)

print("\nModel Performance (XGBoost):")
print("MAE :", mae_xgb)
print("RMSE:", rmse_xgb)
print("R² Score:", r2_xgb)

import numpy as np

importances_rf = rf.feature_importances_
indices_rf = np.argsort(importances_rf)[::-1]

plt.figure(figsize=(12,6))
plt.title("Feature Importance (Random Forest)")
sns.barplot(x=importances_rf[indices_rf][:15], y=X_train.columns[indices_rf][:15])
plt.show()


importances_xgb = xgb.feature_importances_
indices_xgb = np.argsort(importances_xgb)[::-1]

plt.figure(figsize=(12,6))
plt.title("Feature Importance (XGBoost)")
sns.barplot(x=importances_xgb[indices_xgb][:15], y=X_train.columns[indices_xgb][:15])
plt.show()


import joblib


joblib.dump(lr, "models/linear_reg.pkl")
joblib.dump(rf, "models/random_forest.pkl")
joblib.dump(xgb, "models/xgboost.pkl")

print("\nModels saved in 'models/' folder.")

