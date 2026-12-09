import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from src.preprocessing import prepare_data

def perform_cross_validation():

    print("\n========== STRATIFIED 5-FOLD CROSS-VALIDATION ==========")

    # Load training data
    X_train, X_test, y_train, y_test = prepare_data()

    print("\nUsing training data only for cross-validation.")
    print("Training records:", len(X_train))

    # Tuned Random Forest configuration
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=30,
        min_samples_leaf=10,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )

    # Create stratified 5-fold cross-validation
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    # Evaluation metrics
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "average_precision": "average_precision"
    }

    print("\nStarting 5-fold cross-validation...")

    results = cross_validate(
        estimator=model,
        X=X_train,
        y=y_train,
        cv=cv,
        scoring=scoring,
        n_jobs=1,
        return_train_score=False
    )

    # Display individual fold results
    print("\n========== INDIVIDUAL FOLD RESULTS ==========")

    metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision"
    ]

    for metric in metrics:

        print(f"\n{metric.upper()}")

        for fold, score in enumerate(
            results[f"test_{metric}"],
            start=1
        ):

            print(f"Fold {fold}: {score:.4f}")

    # Calculate mean and standard deviation
    print("\n========== CROSS-VALIDATION SUMMARY ==========")

    summary = []

    for metric in metrics:

        scores = results[f"test_{metric}"]

        mean_score = scores.mean()
        std_score = scores.std()

        summary.append({
            "Metric": metric.upper(),
            "Mean": mean_score,
            "Standard Deviation": std_score
        })

        print(f"\n{metric.upper()}")
        print(f"Mean: {mean_score:.4f}")
        print(f"Standard Deviation: {std_score:.4f}")

    summary_df = pd.DataFrame(summary)

    summary_df.to_csv(
        "reports/cross_validation_results.csv",
        index=False
    )

    print("\nCross-validation results saved to:")
    print("reports/cross_validation_results.csv")

if __name__ == "__main__":

    perform_cross_validation()

    print("\nStratified cross-validation completed successfully!")
