
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.metrics import (mean_squared_error,mean_absolute_error, r2_score)

data = pd.read_csv("kc_house_data.csv")

print(data.head())

print(data.info())

print(data.describe())

print(data.isnull().sum())


plt.scatter(data['sqft_living'], data['price'], alpha=0.3)

plt.xlabel("Square Feet")
plt.ylabel("Price(Usd $)")
plt.title("Square Feet vs Price")
plt.show()

plt.scatter(data['long'], data['price'], alpha=0.3)

plt.xlabel("Longitude")
plt.ylabel("Price(Usd $)")
plt.title("Location vs Price")
plt.show()


data['date'] = pd.to_datetime(data['date'])

data['date'] = data['date'].dt.year
data['house_age'] = data['date'] - data['yr_built']

x = data.drop(['id', 'price'], axis=1)

y = data['price']

x_train, x_test, y_train, y_test = train_test_split(
    x, y,test_size=0.10,random_state=42)


model = LinearRegression()

model.fit(x_train, y_train)

y_pred = model.predict(x_test)


gradient_model = GradientBoostingRegressor(
    n_estimators=400,
    max_depth=5,
    min_samples_split=2,
    learning_rate=0.1,
    random_state=42
)

gradient_model.fit(x_train, y_train)

y_pred_gb = gradient_model.predict(x_test)


def evaluate_model(y_test, y_pred, model_name):

    mse = mean_squared_error(y_test, y_pred)

    rmse = np.sqrt(mse)

    mae = mean_absolute_error(y_test, y_pred)

    r2 = r2_score(y_test, y_pred)

    n = len(y_test)

    p = x_test.shape[1]

    adjusted_r2 = 1 - ((1-r2) * (n-1) / (n-p-1) )
    print(model_name)

    print("MSE:", round(mse, 2))

    print("RMSE:", round(rmse, 2))

    print("MAE:", round(mae, 2))

    print("R2 Score:", round(r2, 4))

    print("Adjusted R2 Score:", round(adjusted_r2, 4))

    return mse, rmse, mae, r2, adjusted_r2

mse, rmse, mae, r2, adj_r2 = evaluate_model(
    y_test,y_pred, "LINEAR REGRESSION RESULTS")

mse_gb, rmse_gb, mae_gb, r2_gb, adj_r2_gb = evaluate_model(
    y_test,y_pred_gb,"GRADIENT BOOSTING RESULTS")


plt.figure(figsize=(8, 6))

plt.scatter(y_test, y_pred_gb, alpha=0.5)
plt.xlabel("Actual Price(Usd $)")
plt.ylabel("Predicted Price(Usd $)")
plt.title("Actual vs Predicted House Price")
plt.show()


models = ['Linear Regression','Gradient Boosting']

scores = [r2, r2_gb]

plt.bar(models, scores)
plt.xlabel("Models")
plt.ylabel("R2 Score")
plt.title("Model Performance Comparison")
plt.show()


