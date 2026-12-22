
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/train.csv")

sns.set_style("whitegrid")

# 1. Sale price distribution
plt.figure(figsize=(10, 5))
sns.histplot(df["SalePrice"], kde=True)
plt.title("Distribution of House Prices")
plt.xlabel("Sale Price")
plt.ylabel("Number of Houses")
plt.show()

# 2. Living area vs sale price
plt.figure(figsize=(10, 5))
sns.scatterplot(
    data=df,
    x="GrLivArea",
    y="SalePrice"
)
plt.title("Living Area vs Sale Price")
plt.show()

# 3. Overall quality vs sale price
plt.figure(figsize=(10, 5))
sns.boxplot(
    data=df,
    x="OverallQual",
    y="SalePrice"
)
plt.title("Overall Quality vs Sale Price")
plt.show()

# 4. Correlation with sale price
numeric_df = df.select_dtypes(include="number")

correlation = numeric_df.corr()["SalePrice"].sort_values(
    ascending=False
)

print("\nTOP 10 POSITIVE CORRELATIONS:")
print(correlation.head(11))

print("\nTOP 10 NEGATIVE CORRELATIONS:")
print(correlation.tail(10))

# 5. Correlation heatmap
top_features = correlation.abs().sort_values(
    ascending=False
).head(11).index

plt.figure(figsize=(12, 8))
sns.heatmap(
    df[top_features].corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Correlation Heatmap")
plt.show()
