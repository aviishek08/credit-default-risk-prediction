import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    roc_curve,
    auc,
    precision_recall_curve
)
from src.preprocessing import prepare_data

def create_visualizations():

    print("\n========== MODEL EVALUATION VISUALIZATIONS ==========")

    X_train, X_test, y_train, y_test = prepare_data()

    model = joblib.load("models/random_forest_model.pkl")

    y_prob = model.predict_proba(X_test)[:, 1]

    threshold = 0.5
    y_pred = (y_prob >= threshold).astype(int)

    # 1. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Default", "Default"],
        yticklabels=["No Default", "Default"]
    )

    plt.title("Random Forest - Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()

    plt.savefig(
        "reports/figures/confusion_matrix.png",
        dpi=300
    )

    plt.close()

    # 2. ROC Curve
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)

    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(7, 5))

    plt.plot(
        fpr,
        tpr,
        label=f"Random Forest (AUC = {roc_auc:.3f})"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.title("Random Forest - ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        "reports/figures/roc_curve.png",
        dpi=300
    )

    plt.close()

    # 3. Precision-Recall Curve
    precision, recall, thresholds = precision_recall_curve(
        y_test,
        y_prob
    )

    plt.figure(figsize=(7, 5))

    plt.plot(
        recall,
        precision,
        label="Random Forest"
    )

    plt.title("Random Forest - Precision-Recall Curve")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend()
    plt.tight_layout()

    plt.savefig(
        "reports/figures/precision_recall_curve.png",
        dpi=300
    )

    plt.close()

    # 4. Feature Importance
    feature_importance = model.feature_importances_

    importance_df = (
        __import__("pandas")
        .DataFrame({
            "Feature": X_train.columns,
            "Importance": feature_importance
        })
        .sort_values(
            by="Importance",
            ascending=False
        )
        .head(15)
    )

    plt.figure(figsize=(10, 7))

    sns.barplot(
        data=importance_df,
        x="Importance",
        y="Feature"
    )

    plt.title("Random Forest - Top 15 Feature Importances")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()

    plt.savefig(
        "reports/figures/feature_importance.png",
        dpi=300
    )

    plt.close()

    print("\nAll evaluation visualizations saved successfully!")

if __name__ == "__main__":

    create_visualizations()

    print("\nVisualization process completed!")
