# House-Price-Prediction

A machine learning project that explores the King County house sales dataset and predicts residential property prices using Linear Regression and Gradient Boosting Regressor.

Overview

This project performs exploratory data analysis (EDA), feature engineering, model training, and performance evaluation on the kc_house_data.csv dataset. It compares a baseline Linear Regression model against a tuned Gradient Boosting Regressor to determine which algorithm more accurately predicts house prices.

Project Structure

├── kc_house_data.csv   # Dataset containing King County house sales data
├── project2.py         # Main Python script for EDA, modeling, and evaluation
└── README.md           # Project documentation

Features & Workflow

Exploratory Data Analysis (EDA)

Inspects dataset structure, summary statistics, and missing values.

Generates scatter plots to visualize relationships between:

Living area (sqft_living) vs. Price

Longitude (long) vs. Price

Feature Engineering

Converts the date column to extract the sale year.

Creates a new house_age feature (sale_year - yr_built).

Drops non-predictive identifiers (id) and separates the target variable (price).

Model Training

Splits the data into 90% training and 10% testing sets (random_state=42).

Linear Regression: Baseline regression model.

Gradient Boosting Regressor: Configured with n_estimators=400, max_depth=5, min_samples_split=2, learning_rate=0.1, and random_state=42.

Evaluation Metrics

Evaluates both models using a custom function calculating:

MSE (Mean Squared Error)

RMSE (Root Mean Squared Error)

MAE (Mean Absolute Error)

$R^2$ Score

Adjusted $R^2$ Score

Visualizations

Actual vs. Predicted House Prices scatter plot (Gradient Boosting).

Bar chart comparing the $R^2$ scores of both models.

Technologies Used

Python 3.x

NumPy

Pandas

Matplotlib

Seaborn

Scikit-learn

Installation & Usage

Clone the repository:

git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>

Install the required dependencies:

pip install numpy pandas matplotlib seaborn scikit-learn

Run the script: Ensure kc_house_data.csv is in the same directory as project2.py, then execute:

python project2.py
