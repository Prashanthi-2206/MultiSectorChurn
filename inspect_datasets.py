
import pandas as pd
import os

folder = "datasets"

for filename in os.listdir(folder):
    if filename.endswith(".csv"):
        path = os.path.join(folder, filename)

        print("\n" + "=" * 60)
        print("DATASET:", filename)

        df = pd.read_csv(path)

        print("Number of rows:", df.shape[0])
        print("Number of columns:", df.shape[1])

        print("\nColumn names:")
        print(df.columns.tolist())

        print("\nMissing values:")
        print(df.isnull().sum())

        print("\nFirst 5 records:")
        print(df.head())
