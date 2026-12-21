# House-Price-Prediction

A machine learning project that predicts house prices using the King County House Sales dataset (`kc_house_data.csv`). The project compares **Linear Regression** and **Gradient Boosting Regressor** models to evaluate prediction accuracy.

## Project Overview
* **Goal:** Predict residential property prices based on features like square footage, location, and house age.
* **Dataset:** `kc_house_data.csv` (King County House Sales data)
* **Script:** `project2.py`

## Tech Stack & Libraries
* **Python**
* **Data Manipulation:** NumPy, Pandas
* **Data Visualization:** Matplotlib, Seaborn
* **Machine Learning:** Scikit-learn (`LinearRegression`, `GradientBoostingRegressor`, `train_test_split`, regression metrics)

## Workflow
* **1. Data Loading & Exploration:**
  * Loaded `kc_house_data.csv` using Pandas.
  * Checked dataset structure, summary statistics, and missing values (`head()`, `info()`, `describe()`, `isnull().sum()`).
* **2. Exploratory Data Analysis (EDA):**
  * Scatter plot of **Square Feet vs Price** (`sqft_living` vs `price`).
  * Scatter plot of **Location vs Price** (`long` vs `price`).
* **3. Feature Engineering & Preprocessing:**
  * Converted `date` to datetime format and extracted the sale year.
  * Created a new feature: `house_age = sale_year - yr_built`.
  * Dropped `id` and `price` from features (`x`) and set `price` as the target (`y`).
  * Split the data into **90% training** and **10% testing** sets (`test_size=0.10`, `random_state=42`).
* **4. Model Training:**
  * **Linear Regression** (`LinearRegression`)
  * **Gradient Boosting Regressor** (`n_estimators=400`, `max_depth=5`, `min_samples_split=2`, `learning_rate=0.1`, `random_state=42`)
* **5. Model Evaluation:**
  * Evaluated both models using a custom `evaluate_model()` function across:
    * Mean Squared Error (**MSE**)
    * Root Mean Squared Error (**RMSE**)
    * Mean Absolute Error (**MAE**)
    * **R² Score**
    * **Adjusted R² Score**
* **6. Results Visualization:**
  * Scatter plot comparing **Actual vs Predicted House Prices** (Gradient Boosting).
  * Bar chart comparing **R² Scores** of Linear Regression vs Gradient Boosting.

## How to Run
* **1. Clone the repository:**
  ```bash
  git clone [https://github.com/](https://github.com/)<your-username>/House-Price-Prediction.git
  cd House-Price-Prediction
