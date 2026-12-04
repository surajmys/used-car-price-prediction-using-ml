# Used Car Resale Value Prediction Using Machine Learning

### Regression Modeling | Python · Pandas · scikit-learn · Matplotlib

## Project Overview

This project builds a machine learning model to predict the resale (selling) price of used cars from their characteristics, such as present price, age, kilometres driven, fuel type and transmission.

It covers the full workflow: data cleaning, feature engineering, model training and comparison, feature importance analysis, and saving the final model so it can be reused for new price predictions.

## Dataset

- **Type:** Synthetic dataset (generated for learning and demonstration purposes)
- **File:** `car_data_2000.csv`
- **Records:** 2,000 used cars, with no missing values or duplicate rows
- **Target variable:** `Selling_Price` (in lakhs)

| Column | Description |
|---|---|
| Make, Model | Car manufacturer and model |
| Year | Year of manufacture |
| Selling_Price | Resale price in lakhs (target) |
| Present_Price | Current price of the car when new, in lakhs |
| Driven_kms | Total kilometres driven |
| Fuel_Type | Petrol or Diesel |
| Seller_Type | Dealer or Individual |
| Transmission | Manual or Automatic |
| Owner | Number of previous owners |

> **Note:** Because the data is synthetic, the results demonstrate the modeling workflow rather than real-world market pricing.

## Tools & Technologies

- **Python**: Data processing and modeling
- **Pandas**: Data cleaning and feature engineering
- **scikit-learn**: Pipelines, preprocessing, model training and evaluation
- **Matplotlib**: Data visualization
- **Jupyter Notebook**: Interactive analysis and documentation

## Methodology

### 1. Data Cleaning & Feature Engineering

- Checked the dataset structure, data types, missing values and duplicates.
- Removed stray spaces from text columns.
- Created a **Car_Age** feature (reference year minus manufacturing year), replacing the raw `Year` column.

### 2. Model Building

- Dropped `Model` from the main feature set to keep the feature space simple (a test including it gave the same result; see below).
- Split the data into **80% training and 20% test** sets (random state 42).
- Used a scikit-learn **Pipeline** with one-hot encoding for categorical columns, so preprocessing and the model are saved and applied together.

Three approaches were compared:

| Model | Description |
|---|---|
| Linear Regression | Baseline model assuming linear relationships |
| Linear Regression (log target) | Linear model trained on log-transformed price |
| Random Forest Regressor | Ensemble of 200 trees that captures non-linear patterns |

### 3. Model Saving

The final Random Forest pipeline was saved with `joblib` (`car_price_model.pkl`) so it can predict prices for new cars without retraining.

## Results

| Model | Test R² | MAE (lakhs) |
|---|---:|---:|
| Linear Regression | 0.759 | 1.56 |
| Linear Regression (log target) | 0.936 | 0.72 |
| **Random Forest** | **0.979** | **0.42** |

- The **Random Forest** performed best, with an R² of **0.979** on the held-out test set and an average error of about **0.42 lakhs**.
- A log transformation of the target greatly improved the linear model (R² from 0.759 to 0.936), which suggests that price changes are not linear.
- Adding the `Model` column to the Random Forest did not change performance (R² 0.979, MAE 0.42), so it was left out.

### What Drives Used-Car Prices

Feature importance from the Random Forest showed two dominant factors:

| Feature | Importance |
|---|---:|
| Present price | 0.508 |
| Car age | 0.454 |
| Kilometres driven | 0.026 |
| All other features | < 0.01 each |

Resale price falls steeply in the first few years and then flattens as the car ages.

## How to Run

1. Clone the repository:
   ```
   git clone https://github.com/[your-username]/[repo-name].git
   cd [repo-name]
   ```
2. Install the required libraries:
   ```
   pip install pandas numpy matplotlib scikit-learn joblib jupyter
   ```
3. Open the notebook and run all cells from top to bottom:
   ```
   jupyter notebook car_price_prediction.ipynb
   ```

## Using the Saved Model

```python
import joblib
import pandas as pd

model = joblib.load("car_price_model.pkl")

new_car = pd.DataFrame([{
    "Make": "Hyundai",
    "Present_Price": 12.5,
    "Driven_kms": 60000,
    "Fuel_Type": "Diesel",
    "Seller_Type": "Individual",
    "Transmission": "Manual",
    "Owner": 0,
    "Car_Age": 5
}])

print("Predicted price (lakhs):", round(model.predict(new_car)[0], 2))
```

## Project Structure

```
├── car_price_prediction.ipynb   # Analysis and modeling
├── car_data_2000.csv            # Dataset
├── car_price_model.pkl          # Saved Random Forest model
├── actual_vs_predicted.png      # Model accuracy chart
├── feature_importance.png       # Feature importance chart
├── price_vs_age.png             # Price vs age chart
└── README.md
```

## Limitations

- The dataset is synthetic, so performance may not reflect real-world used-car markets, where prices are noisier.
- The Random Forest fits the training data very closely (train R² 0.996 vs. test R² 0.979), so a small amount of overfitting is likely.
- The model was evaluated on a single train/test split, without cross-validation or hyperparameter tuning.
- Car age uses a fixed reference year, so it should be updated for future use.

## Future Improvements

- Test the approach on real-world used-car listings.
- Add cross-validation and hyperparameter tuning.
- Try additional models, such as Gradient Boosting.
- Build a simple web app where users enter car details and get a price estimate.
