from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix
)
from src.preprocessing import prepare_data

def train_logistic_regression():

    print("\n========== LOGISTIC REGRESSION ==========")

    # Load training and testing data
    X_train, X_test, y_train, y_test = prepare_data()

    # Split training data into training and validation sets
    X_train_part, X_val, y_train_part, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.25,
        random_state=42,
        stratify=y_train
    )

    print("\n========== DATA SPLIT ==========")

    print("Training records:", len(X_train_part))
    print("Validation records:", len(X_val))
    print("Test records:", len(X_test))

    categorical_columns = [
        "sex",
        "education",
        "marriage"
    ]

    numerical_columns = [
        column for column in X_train.columns
        if column not in categorical_columns
    ]

    # Create preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_columns
            ),
            (
                "numerical",
                StandardScaler(),
                numerical_columns
            )
        ]
    )

    # Create Logistic Regression pipeline
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(max_iter=1000)
            )
        ]
    )

    # First train using training subset
    print("\nTraining model for threshold selection...")

    model.fit(X_train_part, y_train_part)

    # Evaluate thresholds using validation data
    y_val_prob = model.predict_proba(X_val)[:, 1]

    thresholds = [0.5, 0.4, 0.3, 0.2]

    print("\n========== VALIDATION THRESHOLD COMPARISON ==========")

    for threshold in thresholds:

        y_val_pred = (y_val_prob >= threshold).astype(int)

        print(f"\nThreshold: {threshold}")

        print(
            "Precision:",
            round(precision_score(y_val, y_val_pred, zero_division=0), 4)
        )

        print(
            "Recall:",
            round(recall_score(y_val, y_val_pred, zero_division=0), 4)
        )

        print(
            "F1 Score:",
            round(f1_score(y_val, y_val_pred, zero_division=0), 4)
        )

    # Retrain using all training data (training + validation)
    print("\n========== FINAL MODEL TRAINING ==========")

    model.fit(X_train, y_train)

    print("Final model training completed!")

    # Predict probabilities on untouched test data
    y_test_prob = model.predict_proba(X_test)[:, 1]

    # Apply selected threshold
    selected_threshold = 0.3

    y_test_pred = (
        y_test_prob >= selected_threshold
    ).astype(int)

    # Final evaluation
    print("\n========== FINAL TEST RESULTS ==========")

    print("Selected threshold:", selected_threshold)

    print(
        "Accuracy:",
        round(accuracy_score(y_test, y_test_pred), 4)
    )

    print(
        "Precision:",
        round(precision_score(y_test, y_test_pred, zero_division=0), 4)
    )

    print(
        "Recall:",
        round(recall_score(y_test, y_test_pred, zero_division=0), 4)
    )

    print(
        "F1 Score:",
        round(f1_score(y_test, y_test_pred, zero_division=0), 4)
    )

    print(
        "ROC-AUC:",
        round(roc_auc_score(y_test, y_test_prob), 4)
    )

    print("\nClassification Report:")
    print(classification_report(y_test, y_test_pred))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_test_pred))

    return model

if __name__ == "__main__":

    train_logistic_regression()

    print("\nFinal Logistic Regression evaluation completed!")
