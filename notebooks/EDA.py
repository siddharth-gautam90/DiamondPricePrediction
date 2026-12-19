import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# data Ingestions step
df = pd.read_csv('notebooks/data/gemstone.csv')
print(df.head())
df.isnull().sum()
# no missing values present in the data
df.info()
df = df.drop(labels=['id'], axis=1)

# 1. Diamond Price Distribution - Diamond prices are distributed across your dataset.

plt.figure(figsize=(8, 5))
sns.histplot(data=df, x='price', kde=True)
plt.title("Distribution of Diamond Prices")
plt.xlabel("Diamond Price")
plt.ylabel("Frequency")
plt.show()


# 2. Price vs Carat -- relationship between diamond weight (carat) and price.

plt.figure(figsize=(8, 5))
sns.scatterplot(data=df, x='carat', y='price')
plt.title("Diamond Price vs Carat")
plt.xlabel("Carat")
plt.ylabel("Price")
plt.show()


# 3. Price Distribution by Cut
#compares the price distribution across different diamond cut categories.
plt.figure(figsize=(9, 5))
sns.boxplot(data=df, x='cut', y='price')
plt.title("Diamond Price Distribution by Cut")
plt.xlabel("Diamond Cut")
plt.ylabel("Price")
plt.show()

# 4. Price Distribution by Colour
#compare diamond prices across different colour grades.
plt.figure(figsize=(9, 5))
sns.boxplot(data=df, x='color', y='price')
plt.title("Diamond Price Distribution by Colour")
plt.xlabel("Diamond Colour")
plt.ylabel("Price")
plt.show()


df.head()
df.duplicated().sum()

#Segregate numerical and categorical columns
numerical_columns = df.select_dtypes(exclude=["object", "string", "category"]).columns.tolist()
categorical_columns = df.select_dtypes(include=["object", "string", "category"]).columns.tolist()
print("Numerical_columns", numerical_columns)
print("Categorical_columns", categorical_columns)

df[categorical_columns].describe()
df['cut'].value_counts()
df['color'].value_counts()
df['clarity'].value_counts()

import seaborn as sns
import matplotlib.pyplot as plt
plt.figure(figsize=(8,6))
x = 0
for i in numerical_columns:
    sns.histplot(data=df, x=i, kde=True)
    print('\n')
    plt.show()

# Same for categorical data
plt.figure(figsize=(8,6))
x = 0
for i in categorical_columns:
    sns.countplot(data=df, x=i)
    print('\n')
    plt.show()

# 5. Correlation Heatmap
#relationship between numerical features
plt.figure(figsize=(10, 7))
correlation = df[numerical_columns].corr()
sns.heatmap(
    correlation,annot=True,
    cmap='coolwarm',fmt='.2f'
)
plt.title("Diamond Dataset Correlation Heatmap")
plt.show()


# df.drop(labels=['x','y','z'], axis=1)
df.head()
df['cut'].unique()
df['clarity'].unique()
df['color'].unique()


cut_map = {"Fair": 1, "Good": 2, "Very Good": 3, "Premium": 4, "Ideal": 5}
clarity_map = {"I1": 1, "SI2": 2, "SI1": 3, "VS2": 4, "VS1": 5, "VVS2": 6, "VVS1": 7, "IF": 8}
color_map = {"D": 1, "E": 2, "F": 3, "G": 4, "H": 5, "I": 6, "J": 7}
df["cut"] = df['cut'].map(cut_map)
df["clarity"] = df['clarity'].map(clarity_map)
df["color"] = df['color'].map(color_map)
df.head()
