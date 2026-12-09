import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
DATA_PATH = Path("data/credit_default.csv")
FIGURE_PATH = Path("reports/figures")

FIGURE_PATH.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid")

def load_data():
    return pd.read_csv(DATA_PATH)

def analyze_target_distribution(df):

    print("\n========== TARGET DISTRIBUTION ==========")

    print(df["default_payment_next_month"].value_counts())
    print("\nPercentage:")
    print(
        df["default_payment_next_month"]
        .value_counts(normalize=True) * 100
    )

    plt.figure(figsize=(8, 5))

    sns.countplot(
        data=df,
        x="default_payment_next_month"
    )

    plt.title("Distribution of Credit Card Defaults")
    plt.xlabel("Default Next Month (0 = No, 1 = Yes)")
    plt.ylabel("Number of Customers")

    plt.tight_layout()
    plt.savefig(FIGURE_PATH / "target_distribution.png")
    plt.close()

def analyze_categorical_features(df):

    categorical_columns = [
        "sex",
        "education",
        "marriage"
    ]

    for column in categorical_columns:

        print(f"\n========== {column.upper()} ==========")
        print(df[column].value_counts().sort_index())

        plt.figure(figsize=(8, 5))

        sns.countplot(
            data=df,
            x=column,
            hue="default_payment_next_month"
        )

        plt.title(f"{column.title()} vs Default")
        plt.xlabel(column.title())
        plt.ylabel("Number of Customers")

        plt.tight_layout()
        plt.savefig(FIGURE_PATH / f"{column}_distribution.png")
        plt.close()

def analyze_numerical_features(df):

    numerical_columns = [
        "credit_limit",
        "age"
    ]

    for column in numerical_columns:

        plt.figure(figsize=(8, 5))

        sns.histplot(
            data=df,
            x=column,
            hue="default_payment_next_month",
            bins=30,
            kde=True,
            element="step"
        )

        plt.title(f"{column.title()} Distribution by Default")
        plt.xlabel(column.title())
        plt.ylabel("Frequency")

        plt.tight_layout()
        plt.savefig(FIGURE_PATH / f"{column}_distribution.png")
        plt.close()

def analyze_repayment_history(df):

    repayment_columns = [
        "repayment_status_sept",
        "repayment_status_aug",
        "repayment_status_july",
        "repayment_status_june",
        "repayment_status_may",
        "repayment_status_april"
    ]

    for column in repayment_columns:

        print(f"\n{column}:")
        print(df[column].value_counts().sort_index())

    plt.figure(figsize=(12, 6))

    repayment_data = df.groupby(
        "repayment_status_sept"
    )["default_payment_next_month"].mean() * 100

    repayment_data.plot(kind="bar")

    plt.title("September Repayment Status vs Default Rate")
    plt.xlabel("Repayment Status")
    plt.ylabel("Default Rate (%)")

    plt.tight_layout()
    plt.savefig(FIGURE_PATH / "repayment_default_rate.png")
    plt.close()

def analyze_correlation(df):

    plt.figure(figsize=(16, 12))

    correlation = df.corr()

    sns.heatmap(
        correlation,
        cmap="coolwarm",
        center=0,
        annot=False
    )

    plt.title("Correlation Heatmap")

    plt.tight_layout()
    plt.savefig(FIGURE_PATH / "correlation_heatmap.png")
    plt.close()

    print("\nTop correlations with default:")

    print(
        correlation["default_payment_next_month"]
        .drop("default_payment_next_month")
        .sort_values(ascending=False)
    )

if __name__ == "__main__":

    df = load_data()

    print("Starting Exploratory Data Analysis...")

    analyze_target_distribution(df)

    analyze_categorical_features(df)

    analyze_numerical_features(df)

    analyze_repayment_history(df)

    analyze_correlation(df)

    print("\nEDA completed successfully!")
    print(f"Charts saved in: {FIGURE_PATH}")
