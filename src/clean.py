import pandas as pd

RAW_DATA_PATH = "data/credit_default.csv"
CLEAN_DATA_PATH = "data/credit_default_cleaned.csv"

TARGET = "default_payment_next_month"

def clean_data(df):

    print("\n========== DATA CLEANING ==========")

    original_rows = len(df)

    # 1. Remove exact duplicate records
    df = df.drop_duplicates().copy()

    duplicates_removed = original_rows - len(df)

    print(f"\nExact duplicates removed: {duplicates_removed}")

    # 2. Handle undocumented education categories
    # 0, 5 and 6 are grouped into category 4 (Other)
    df["education"] = df["education"].replace({
        0: 4,
        5: 4,
        6: 4
    })

    # 3. Handle undocumented marriage category
    # 0 is grouped into category 3 (Other)
    df["marriage"] = df["marriage"].replace({
        0: 3
    })

    # 4. Validate target variable
    valid_target_values = {0, 1}

    if not set(df[TARGET].unique()).issubset(valid_target_values):
        raise ValueError("Unexpected target values found!")

    # 5. Check missing values
    missing_values = df.isnull().sum().sum()

    print(f"Missing values: {missing_values}")

    if missing_values > 0:
        raise ValueError("Missing values detected!")

    # 6. Check age validity
    invalid_ages = df[
        (df["age"] < 18) | (df["age"] > 100)
    ]

    print(f"Invalid ages: {len(invalid_ages)}")

    if not invalid_ages.empty:
        raise ValueError("Invalid ages detected!")

    print("\n========== CLEANING SUMMARY ==========")

    print(f"Original records: {original_rows}")
    print(f"Cleaned records: {len(df)}")
    print(f"Records removed: {duplicates_removed}")

    print("\nEducation categories after cleaning:")
    print(df["education"].value_counts().sort_index())

    print("\nMarriage categories after cleaning:")
    print(df["marriage"].value_counts().sort_index())

    return df

if __name__ == "__main__":

    df = pd.read_csv(RAW_DATA_PATH)

    cleaned_df = clean_data(df)

    cleaned_df.to_csv(CLEAN_DATA_PATH, index=False)

    print(f"\nCleaned dataset saved to: {CLEAN_DATA_PATH}")
    print("\nData cleaning completed successfully!")
