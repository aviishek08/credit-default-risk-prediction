from ucimlrepo import fetch_ucirepo
import pandas as pd

COLUMN_NAMES = [
    "credit_limit",
    "sex",
    "education",
    "marriage",
    "age",
    "repayment_status_sept",
    "repayment_status_aug",
    "repayment_status_july",
    "repayment_status_june",
    "repayment_status_may",
    "repayment_status_april",
    "bill_amount_sept",
    "bill_amount_aug",
    "bill_amount_july",
    "bill_amount_june",
    "bill_amount_may",
    "bill_amount_april",
    "payment_amount_sept",
    "payment_amount_aug",
    "payment_amount_july",
    "payment_amount_june",
    "payment_amount_may",
    "payment_amount_april",
    "default_payment_next_month"
]

def load_credit_data():
    """
    Fetch the Default of Credit Card Clients dataset.
    """

    print("Downloading dataset from UCI Repository...")

    dataset = fetch_ucirepo(id=350)

    features = dataset.data.features
    targets = dataset.data.targets

    df = pd.concat([features, targets], axis=1)

    # Assign meaningful column names
    df.columns = COLUMN_NAMES

    print("Dataset downloaded successfully!")
    print(f"Dataset shape: {df.shape}")

    return df

if __name__ == "__main__":

    df = load_credit_data()

    df.to_csv("data/credit_default.csv", index=False)

    print("\nDataset saved successfully!")

    print("\nFirst five records:")
    print(df.head())

    print("\nColumn names:")
    print(df.columns.tolist())
