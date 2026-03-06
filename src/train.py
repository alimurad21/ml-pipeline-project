import pandas as pd
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

def train_model():

    df = pd.read_csv("data/processed/processed_data.csv")

    X = df.drop("price", axis=1)
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mse = mean_squared_error(y_test, predictions)

    os.makedirs("models", exist_ok=True)
    os.makedirs("results", exist_ok=True)

    joblib.dump(model, "models/model.pkl")

    with open("results/metrics.txt", "w") as f:
        f.write(f"MSE: {mse}")

    print("Model training completed!")