import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# 1. Load Data
print("Loading data...")
df = pd.read_csv("Indian FMCG Retail Sales  Customer  Inventory (2024).csv")

# 2. Preprocessing & Aggregation
df['Invoice_Date'] = pd.to_datetime(df['Invoice_Date'])
df['Date'] = df['Invoice_Date'].dt.date
df['Month'] = df['Invoice_Date'].dt.month
df['DayOfWeek'] = df['Invoice_Date'].dt.dayofweek

print("Aggregating daily demand...")
daily_demand = df.groupby(['Date', 'Month', 'DayOfWeek', 'City', 'Store_Format', 'Brand', 'Category'])['Units'].sum().reset_index()

# 3. Advanced Feature Engineering (The "Exceptional" Part)
print("Engineering time-series features...")
# Sort is mandatory for time-series features
daily_demand = daily_demand.sort_values(by=['City', 'Store_Format', 'Brand', 'Category', 'Date'])

# Create Lags
daily_demand['Sales_Yesterday'] = daily_demand.groupby(['City', 'Store_Format', 'Brand', 'Category'])['Units'].shift(1)
daily_demand['Sales_7_Days_Ago'] = daily_demand.groupby(['City', 'Store_Format', 'Brand', 'Category'])['Units'].shift(7)

# Create Rolling Windows (Averages & Volatility)
group_cols = ['City', 'Store_Format', 'Brand', 'Category']
daily_demand['Rolling_Mean_3'] = daily_demand.groupby(group_cols)['Units'].transform(lambda x: x.rolling(window=3).mean())
daily_demand['Rolling_Mean_7'] = daily_demand.groupby(group_cols)['Units'].transform(lambda x: x.rolling(window=7).mean())
daily_demand['Rolling_Std_7'] = daily_demand.groupby(group_cols)['Units'].transform(lambda x: x.rolling(window=7).std())

# Logical Flags
daily_demand['Is_Weekend'] = daily_demand['DayOfWeek'].apply(lambda x: 1 if x >= 5 else 0)

# Fill NaNs created by lagging/rolling with 0
daily_demand = daily_demand.fillna(0)

# 4. Encoding
le_city, le_store, le_brand, le_category = LabelEncoder(), LabelEncoder(), LabelEncoder(), LabelEncoder()
daily_demand['City_Encoded'] = le_city.fit_transform(daily_demand['City'])
daily_demand['Store_Encoded'] = le_store.fit_transform(daily_demand['Store_Format'])
daily_demand['Brand_Encoded'] = le_brand.fit_transform(daily_demand['Brand'])
daily_demand['Category_Encoded'] = le_category.fit_transform(daily_demand['Category'])

# Define Features (X) and Target (y)
feature_cols = [
    'Month', 'DayOfWeek', 'Is_Weekend', 
    'City_Encoded', 'Store_Encoded', 'Brand_Encoded', 'Category_Encoded', 
    'Sales_Yesterday', 'Sales_7_Days_Ago', 
    'Rolling_Mean_3', 'Rolling_Mean_7', 'Rolling_Std_7'
]
X = daily_demand[feature_cols]
y = daily_demand['Units']

# 5. Evaluation Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=False)

# 6. Training the XGBoost Model
print("Training Exceptional XGBoost Model...")
# Use hyperparameters tuned for retail demand forecasting
model = xgb.XGBRegressor(
    n_estimators=1000,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    n_jobs=-1,
    random_state=42
)
model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

# 7. Final Metrics
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
wape = (sum(abs(y_test - y_pred)) / sum(y_test)) * 100

print("\n" + "="*45)
print("     EXCEPTIONAL MODEL RESULTS (XGBOOST)     ")
print("="*45)
print(f"MAE:  {mae:.2f} units")
print(f"RMSE: {rmse:.2f} units")
print(f"WAPE: {wape:.2f}%")
print("="*45)

# 8. Save Model
joblib.dump(model, "inventory_model_v3.pkl")
joblib.dump(le_city, "le_city.pkl")
joblib.dump(le_store, "le_store.pkl")
joblib.dump(le_brand, "le_brand.pkl")
joblib.dump(le_category, "le_category.pkl")
