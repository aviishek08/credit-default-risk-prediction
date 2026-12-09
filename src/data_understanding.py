import pandas as pd

def inspect_dataset(df):

    print("\n========== DATASET OVERVIEW ==========")

    print("\nDataset shape:")
    print(df.shape)

    print("\nData types:")
    print(df.dtypes)

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nDuplicate records:")
    print(df.duplicated().sum())

    print("\nStatistical summary:")
    print(df.describe().T)

    print("\nTarget distribution:")
    print(df["default_payment_next_month"].value_counts())

    print("\nTarget distribution percentage:")
    print(
        df["default_payment_next_month"]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )

if __name__ == "__main__":

    df = pd.read_csv("data/credit_default.csv")

    inspect_dataset(df)
