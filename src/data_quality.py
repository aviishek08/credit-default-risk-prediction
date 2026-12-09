import pandas as pd

DATA_PATH = "data/credit_default.csv"

TARGET = "default_payment_next_month"

def investigate_duplicates(df):

    print("\n========== DUPLICATE INVESTIGATION ==========")

    # Exact duplicate records, including target
    exact_duplicates = df.duplicated().sum()

    print(f"\nExact duplicate rows: {exact_duplicates}")

    # Check duplicates using features only
    features = df.drop(columns=[TARGET])

    feature_duplicates = features.duplicated().sum()

    print(f"Duplicate feature rows: {feature_duplicates}")

    # Check whether identical features have conflicting targets
    duplicate_groups = (
        df.groupby(list(features.columns), dropna=False)[TARGET]
        .nunique()
    )

    conflicting_groups = (duplicate_groups > 1).sum()

    print(
        "Feature groups with conflicting target labels:",
        conflicting_groups
    )

def investigate_categories(df):

    print("\n========== CATEGORICAL VALUE INVESTIGATION ==========")

    categorical_columns = [
        "sex",
        "education",
        "marriage"
    ]

    for column in categorical_columns:

        print(f"\n{column.upper()}")

        print(
            df[column]
            .value_counts()
            .sort_index()
        )

def investigate_numerical_ranges(df):

    print("\n========== NUMERICAL RANGE INVESTIGATION ==========")

    columns = [
        "credit_limit",
        "age",
        "bill_amount_sept",
        "payment_amount_sept"
    ]

    for column in columns:

        print(f"\n{column.upper()}")

        print("Minimum:", df[column].min())
        print("Maximum:", df[column].max())
        print("Median:", df[column].median())

    print("\nAge outside expected range (18–100):")

    print(
        df[
            (df["age"] < 18) |
            (df["age"] > 100)
        ].shape[0]
    )

if __name__ == "__main__":

    df = pd.read_csv(DATA_PATH)

    investigate_duplicates(df)

    investigate_categories(df)

    investigate_numerical_ranges(df)

    print("\nData quality investigation completed!")
