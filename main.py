from src.download_data import download_data
from src.preprocess import preprocess_data
from src.train import train_model


def run_pipeline():

    print("Starting ML pipeline...")

    download_data()
    preprocess_data()
    train_model()

    print("Pipeline completed!")


if __name__ == "__main__":
    run_pipeline()