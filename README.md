# King County House Price Prediction

A machine learning project that explores the King County housing dataset (`kc_house_data.csv`) and compares **Linear Regression** and **Gradient Boosting Regressor** for predicting house prices[cite: 1].

## Overview

The notebook covers:
- Loading and inspecting the dataset (`21,613` rows, `21` columns, `0` missing values)
- Exploratory scatter plots (`sqft_living` vs. `price` and `long` vs. `price`)
- Basic feature engineering (`date` year extraction and `house_age = sale_year - yr_built`)
- Model training and evaluation on an 80/20 train/test split (`random_state=42`)[cite: 1]

## Tech Stack

- Python (`numpy`, `pandas`)
- Visualization (`matplotlib`, `seaborn`)
- Machine Learning (`scikit-learn`: `LinearRegression`, `GradientBoostingRegressor`, `train_test_split`, metrics)[cite: 1]

## Dataset & Preprocessing

- **Source file:** `kc_house_data.csv` (loaded with `encoding="latin1"`)
- **Features engineered:** `house_age` (derived from `date` year minus `yr_built`)
- **Target:** `price`
- **Dropped columns for `X`:** `id`, `price`[cite: 1]

## Model Results

| Model | MSE | RMSE | MAE | R² Score | Adjusted R² |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Linear Regression | 44,965,842,000.20 | 212,051.51 | 126,905.62 | 0.7026 | 0.7012 |
| Gradient Boosting Regressor | 19,703,287,181.04 | 140,368.40 | 68,370.84 | 0.8697 | 0.8691 |

**Key takeaway:** Gradient Boosting Regressor (`n_estimators=400`, `max_depth=5`, `learning_rate=0.1`) outperforms Linear Regression across every metric, reducing MAE by ~46% and lifting R² from `0.7026` to `0.8697`[cite: 1].

## How to Run

1. Clone this repository and place `kc_house_data.csv` in your project directory.
2. Install dependencies:
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn
