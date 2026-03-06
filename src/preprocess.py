import pandas as pd
import os
from sklearn.preprocessing import StandardScaler

def preprocess_data():

    df = pd.read_csv("data/raw/dataset.csv")

    # Drop missing values
    df = df.dropna()

    # Select numeric columns
    df = df.select_dtypes(include=["float64", "int64"])

    X = df.drop("price", axis=1)
    y = df["price"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    processed_df = pd.DataFrame(X_scaled, columns=X.columns)
    processed_df["price"] = y.values

    os.makedirs("data/processed", exist_ok=True)

    processed_df.to_csv("data/processed/processed_data.csv", index=False)

    print("Data preprocessing completed!")