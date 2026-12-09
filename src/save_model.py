import joblib
from sklearn.ensemble import RandomForestClassifier
from src.preprocessing import prepare_data

def save_model():

    print("\n========== SAVING FINAL RANDOM FOREST MODEL ==========")

    X_train, X_test, y_train, y_test = prepare_data()

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=None,
        min_samples_split=30,
        min_samples_leaf=10,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )

    print("\nTraining final model...")

    model.fit(X_train, y_train)

    print("Training completed!")

    model_path = "models/random_forest_model.pkl"

    joblib.dump(model, model_path)

    print(f"\nModel saved successfully at: {model_path}")

if __name__ == "__main__":

    save_model()

    print("\nModel saving completed!")
