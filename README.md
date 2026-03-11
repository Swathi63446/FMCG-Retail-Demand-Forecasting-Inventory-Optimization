# FMCG Retail Demand Forecasting & Inventory Optimization

## Overview
This project is a machine learning-based web application designed to forecast daily product demand for Fast-Moving Consumer Goods (FMCG) in retail environments. By predicting the exact number of units a store needs to stock, this tool helps retail managers minimize costly stockouts and reduce excess inventory holding costs.

The application features a clean, user-friendly Flask interface where stakeholders can input specific criteria (Date, City, Store Format, Category, and Brand) to receive instant, data-driven inventory recommendations.

## Business Value
* **Supply Chain Efficiency:** Transitions inventory management from reactive ordering to proactive, data-driven forecasting.
* **Granular Predictions:** Forecasts are not just generic totals; they are hyper-localized by city (e.g., Delhi vs. Mumbai) and store format (Hypermarket vs. Convenience).
* **Cost Reduction:** Helps prevent over-ordering of low-demand products while ensuring high-demand categories (like Beverages or Groceries) remain adequately stocked.

## Tech Stack
* **Machine Learning:** Python, Scikit-Learn, Pandas, NumPy (Random Forest / XGBoost)
* **Backend:** Flask
* **Frontend:** HTML5, CSS3
* **Environment:** Virtual Environment (venv)

## Dataset Context
The model is trained on a 100,000-row synthetic FMCG retail transaction dataset spanning 2024 across eight major Indian metropolitan cities. 
* The raw invoice-level data was preprocessed and aggregated into daily summaries.
* Features include temporal data (month, day of week), geographic context, store formats, and product categories.

## Project Structure
```text
inventory_forecasting/
│
├── app.py                  # Main Flask backend and API routing
├── model.pkl               # Trained Machine Learning model
├── encoders.pkl            # Saved LabelEncoders for categorical inputs
├── requirements.txt        # Python dependencies
└── templates/
    └── index.html          # Web application UI