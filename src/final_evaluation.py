import joblib
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
from src.preprocessing import prepare_data

def evaluate_model():

    print("\n========== FINAL MODEL EVALUATION ==========")

    # Load test data
    X_train, X_test, y_train, y_test = prepare_data()

    # Load saved model
    model = joblib.load("models/random_forest_model.pkl")

    print("\nSaved Random Forest model loaded successfully!")

    # Predict probabilities
    y_prob = model.predict_proba(X_test)[:, 1]

    # Apply selected threshold
    threshold = 0.5

    y_pred = (y_prob >= threshold).astype(int)

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)

    print("\n========== TEST RESULTS ==========")

    print(f"Threshold: {threshold}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")

    print("\n========== CONFUSION MATRIX ==========")

    print(confusion_matrix(y_test, y_pred))

    print("\n========== CLASSIFICATION REPORT ==========")

    print(
        classification_report(
            y_test,
            y_pred,
            target_names=["No Default", "Default"]
        )
    )

if __name__ == "__main__":

    evaluate_model()

    print("\nFinal evaluation completed!")
