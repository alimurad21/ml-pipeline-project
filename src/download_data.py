import pandas as pd
import os

DATA_URL = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/diamonds.csv"

def download_data():

    os.makedirs("data/raw", exist_ok=True)

    df = pd.read_csv(DATA_URL)

    df.to_csv("data/raw/dataset.csv", index=False)

    print("Dataset downloaded!")