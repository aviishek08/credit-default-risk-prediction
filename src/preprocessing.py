import pandas as pd
from sklearn.model_selection import train_test_split

DATA_PATH = "data/credit_default_cleaned.csv"

TARGET = "default_payment_next_month"

def prepare_data():

    print("\n========== DATA PREPARATION ==========")

    # Load cleaned dataset
    df = pd.read_csv(DATA_PATH)

    print(f"Dataset shape: {df.shape}")

    # Separate features and target
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    print(f"\nFeatures shape: {X.shape}")
    print(f"Target shape: {y.shape}")

    # Split dataset into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print("\n========== SPLIT RESULTS ==========")

    print(f"Training records: {len(X_train)}")
    print(f"Testing records: {len(X_test)}")

    print("\nTraining target distribution:")
    print(y_train.value_counts(normalize=True).mul(100).round(2))

    print("\nTesting target distribution:")
    print(y_test.value_counts(normalize=True).mul(100).round(2))

    return X_train, X_test, y_train, y_test

if __name__ == "__main__":

    prepare_data()

    print("\nData preparation completed successfully!")
