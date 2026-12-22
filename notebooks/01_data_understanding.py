
import pandas as pd
import numpy as np

# Load dataset
df = pd.read_csv("data/train.csv")

# 1. Dataset shape
print("\nDATASET SHAPE:")
print(df.shape)

# 2. First five records
print("\nFIRST FIVE RECORDS:")
print(df.head())

# 3. Dataset information
print("\nDATASET INFORMATION:")
print(df.info())

# 4. Statistical summary
print("\nSTATISTICAL SUMMARY:")
print(df.describe())

# 5. Missing values
print("\nMISSING VALUES:")
print(df.isnull().sum().sort_values(ascending=False).head(20))

# 6. Target variable
print("\nHOUSE PRICE STATISTICS:")
print(df["SalePrice"].describe())
