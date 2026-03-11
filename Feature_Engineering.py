import pandas as pd

# Load the dataset
df = pd.read_csv("Indian FMCG Retail Sales  Customer  Inventory (2024).csv")

# Get the count of missing values per column
missing_values = df.isnull().sum()

# Display columns that have missing values
print(missing_values[missing_values > 0])