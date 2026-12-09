from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    train_test_split,
    RandomizedSearchCV,
    StratifiedKFold
)
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)
from src.preprocessing import prepare_data

def tune_random_forest():

    print("\n========== RANDOM FOREST HYPERPARAMETER TUNING ==========")

    X_train, X_test, y_train, y_test = prepare_data()

    X_train_part, X_val, y_train_part, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.25,
        random_state=42,
        stratify=y_train
    )

    print("\nTraining records:", len(X_train_part))
    print("Validation records:", len(X_val))

    # Random Forest model
    rf = RandomForestClassifier(
        random_state=42,
        n_jobs=1
    )

    param_distributions = {
        "n_estimators": [100, 200, 300],
        "max_depth": [8, 10, 12, None],
        "min_samples_split": [10, 20, 30],
        "min_samples_leaf": [5, 10, 15],
        "class_weight": ["balanced", "balanced_subsample"]
    }

    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=42
    )

    search = RandomizedSearchCV(
        estimator=rf,
        param_distributions=param_distributions,
        n_iter=10,
        scoring="average_precision",
        cv=cv,
        random_state=42,
        n_jobs=-1,
        verbose=1
    )

    print("\nStarting hyperparameter search...")

    search.fit(X_train_part, y_train_part)

    print("\n========== BEST RESULTS ==========")

    print("Best average precision:", round(search.best_score_, 4))

    print("\nBest parameters:")

    for parameter, value in search.best_params_.items():
        print(f"{parameter}: {value}")

    best_model = search.best_estimator_

    y_val_prob = best_model.predict_proba(X_val)[:, 1]

    print("\n========== VALIDATION THRESHOLD COMPARISON ==========")

    for threshold in [0.5, 0.4, 0.3, 0.2]:

        y_val_pred = (y_val_prob >= threshold).astype(int)

        precision = precision_score(
            y_val, y_val_pred, zero_division=0
        )

        recall = recall_score(
            y_val, y_val_pred, zero_division=0
        )

        f1 = f1_score(
            y_val, y_val_pred, zero_division=0
        )

        print(f"\nThreshold: {threshold}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")

    return best_model

if __name__ == "__main__":

    tune_random_forest()

    print("\nRandom Forest tuning completed!")
