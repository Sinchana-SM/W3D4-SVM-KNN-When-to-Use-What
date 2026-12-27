"""W3D4: compare tuned SVM, KNN and Random Forest classifiers."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, ConfusionMatrixDisplay, RocCurveDisplay
)
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "breast_cancer.csv"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)
RANDOM_STATE = 42


def metrics(model, X_test, y_test):
    pred = model.predict(X_test)
    # SVC is configured with probability=True, so all models expose predict_proba.
    probability = model.predict_proba(X_test)[:, 1]
    return {
        "Accuracy": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred, zero_division=0),
        "Recall": recall_score(y_test, pred, zero_division=0),
        "F1": f1_score(y_test, pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y_test, probability),
    }


def main():
    df = pd.read_csv(DATA_PATH)
    X = df.drop(columns="target")
    y = df["target"]  # 0=malignant, 1=benign
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # Scaling is inside each pipeline to prevent data leakage during CV.
    svm_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(probability=True, random_state=RANDOM_STATE))
    ])
    svm_grid = GridSearchCV(
        svm_pipe,
        {
            "model__kernel": ["linear", "rbf"],
            "model__C": [0.1, 1, 10],
            "model__gamma": ["scale", "auto"],
        },
        scoring="f1", cv=cv, n_jobs=-1
    )

    knn_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier())
    ])
    knn_grid = GridSearchCV(
        knn_pipe,
        {
            "model__n_neighbors": [3, 5, 7, 9, 11],
            "model__weights": ["uniform", "distance"],
            "model__p": [1, 2],  # Manhattan vs Euclidean distance
        },
        scoring="f1", cv=cv, n_jobs=-1
    )

    # Random Forest demonstrates bagging + random feature selection.
    rf_grid = GridSearchCV(
        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
        {
            "n_estimators": [150, 300],
            "max_features": ["sqrt", "log2"],
            "min_samples_leaf": [1, 2],
        },
        scoring="f1", cv=cv, n_jobs=-1
    )

    searches = {
        "SVM": svm_grid,
        "KNN": knn_grid,
        "Random Forest": rf_grid,
    }
    rows, fitted = [], {}
    best_rows = []

    for name, search in searches.items():
        print(f"Training and tuning {name}...")
        search.fit(X_train, y_train)
        model = search.best_estimator_
        fitted[name] = model
        rows.append({"Model": name, **metrics(model, X_test, y_test)})
        best_rows.append({
            "Model": name,
            "Best CV F1": search.best_score_,
            "Best Parameters": str(search.best_params_),
        })

        display = ConfusionMatrixDisplay.from_estimator(
            model, X_test, y_test,
            display_labels=["malignant", "benign"],
            cmap="Blues", values_format="d"
        )
        display.ax_.set_title(f"{name} — Confusion Matrix")
        display.figure_.tight_layout()
        filename = name.lower().replace(" ", "_")
        display.figure_.savefig(OUT / f"confusion_matrix_{filename}.png", dpi=160)
        plt.close(display.figure_)

    comparison = pd.DataFrame(rows).sort_values("F1", ascending=False)
    comparison.to_csv(OUT / "model_comparison.csv", index=False)
    pd.DataFrame(best_rows).to_csv(OUT / "best_parameters.csv", index=False)

    print("\\nHELD-OUT TEST SET COMPARISON")
    print(comparison.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\\nBEST CROSS-VALIDATED PARAMETERS")
    print(pd.DataFrame(best_rows).to_string(index=False))

    # Plot ROC curves for all three tuned estimators.
    fig, ax = plt.subplots(figsize=(7, 6))
    for name, model in fitted.items():
        RocCurveDisplay.from_estimator(model, X_test, y_test, name=name, ax=ax)
    ax.plot([0, 1], [0, 1], linestyle="--", label="Random baseline")
    ax.set_title("ROC Curves — Tuned Classifiers")
    fig.tight_layout()
    fig.savefig(OUT / "roc_curves.png", dpi=160)
    plt.close(fig)

    # Random Forest impurity-based feature importance.
    forest = fitted["Random Forest"]
    importances = pd.Series(forest.feature_importances_, index=X.columns)
    top = importances.sort_values().tail(15)
    fig, ax = plt.subplots(figsize=(9, 7))
    top.plot(kind="barh", ax=ax)
    ax.set(title="Random Forest — Top 15 Feature Importances",
           xlabel="Mean decrease in impurity", ylabel="Feature")
    fig.tight_layout()
    fig.savefig(OUT / "random_forest_feature_importance.png", dpi=160)
    plt.close(fig)

    print(f"\\nSaved results and plots to: {OUT}")


if __name__ == "__main__":
    main()
