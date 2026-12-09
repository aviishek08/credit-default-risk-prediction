from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score
)
from src.preprocessing import prepare_data

def train_random_forest():

    print("\n========== RANDOM FOREST CLASSIFIER ==========")

    X_train, X_test, y_train, y_test = prepare_data()

    # Create training and validation sets
    X_train_part, X_val, y_train_part, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.25,
        random_state=42,
        stratify=y_train
    )

    print("\nTraining records:", len(X_train_part))
    print("Validation records:", len(X_val))

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=20,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    print("\nTraining Random Forest...")

    model.fit(X_train_part, y_train_part)

    print("Model training completed!")

    # Get probabilities for validation data
    y_prob = model.predict_proba(X_val)[:, 1]

    thresholds = [0.5, 0.4, 0.3, 0.2]

    print("\n========== VALIDATION THRESHOLD COMPARISON ==========")

    for threshold in thresholds:

        y_pred = (y_prob >= threshold).astype(int)

        precision = precision_score(
            y_val,
            y_pred,
            zero_division=0
        )

        recall = recall_score(
            y_val,
            y_pred,
            zero_division=0
        )

        f1 = f1_score(
            y_val,
            y_pred,
            zero_division=0
        )

        print(f"\nThreshold: {threshold}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall: {recall:.4f}")
        print(f"F1 Score: {f1:.4f}")

if __name__ == "__main__":

    train_random_forest()

    print("\nRandom Forest threshold experimentation completed!")
