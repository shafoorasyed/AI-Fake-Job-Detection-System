
import pandas as pd

# Read the dataset
data = pd.read_csv("dataset/jobs.csv")

# Display basic information
print("DATASET LOADED SUCCESSFULLY!")

print("\nFirst 5 job postings:")
print(data.head())

print("\nDataset shape:")
print(data.shape)

print("\nColumn names:")
print(data.columns.tolist())

print("\nMissing values:")
print(data.isnull().sum())

print("\nFraudulent job distribution:")
print(data["fraudulent"].value_counts())