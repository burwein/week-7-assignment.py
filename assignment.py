# Assignment: Data Analysis with Pandas & Matplotlib

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Task 1: Load and Explore the Dataset
try:
    # Load Iris dataset
    iris = load_iris(as_frame=True)
    df = iris.frame   # Converts dataset into a Pandas DataFrame
    df['species'] = df['target'].map(dict(enumerate(iris.target_names)))  # Add readable species column
    
    print("✅ Dataset loaded successfully!\n")
except Exception as e:
    print(f"⚠️ Error loading dataset: {e}")

# Display first few rows
print("First 5 rows of the dataset:")
print(df.head(), "\n")

# Check structure
print("Data Info:")
print(df.info(), "\n")

# Check for missing values
print("Missing Values:")
print(df.isnull().sum(), "\n")

# (No missing values in Iris, but here's how you'd handle them)
df = df.dropna()

# Task 2: Basic Data Analysis
print("Basic Statistics of Numerical Columns:")
print(df.describe(), "\n")

# Group by species and compute mean
print("Mean values grouped by species:")
print(df.groupby("species").mean(), "\n")

# Interesting finding (example)
print("🔎 Observation: Setosa flowers tend to have shorter petal lengths compared to Virginica and Versicolor.\n")

# Task 3: Data Visualization

# 1. Line Chart - Sepal length over index (not time-series, but illustrative)
plt.figure(figsize=(8,5))
plt.plot(df.index, df['sepal length (cm)'], label="Sepal Length")
plt.title("Line Chart: Sepal Length Over Samples")
plt.xlabel("Sample Index")
plt.ylabel("Sepal Length (cm)")
plt.legend()
plt.show()

# 2. Bar Chart - Average petal length by species
plt.figure(figsize=(8,5))
df.groupby("species")["petal length (cm)"].mean().plot(kind="bar", color=["skyblue","salmon","limegreen"])
plt.title("Bar Chart: Average Petal Length by Species")
plt.xlabel("Species")
plt.ylabel("Avg Petal Length (cm)")
plt.show()

# 3. Histogram - Distribution of sepal width
plt.figure(figsize=(8,5))
plt.hist(df["sepal width (cm)"], bins=15, color="purple", edgecolor="black")
plt.title("Histogram: Sepal Width Distribution")
plt.xlabel("Sepal Width (cm)")
plt.ylabel("Frequency")
plt.show()

# 4. Scatter Plot - Sepal length vs Petal length
plt.figure(figsize=(8,5))
sns.scatterplot(x="sepal length (cm)", y="petal length (cm)", hue="species", data=df, palette="Set1")
plt.title("Scatter Plot: Sepal Length vs Petal Length")
plt.xlabel("Sepal Length (cm)")
plt.ylabel("Petal Length (cm)")
plt.legend()
plt.show()

print("✅ All tasks completed successfully!")
