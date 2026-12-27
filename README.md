# W3D4 — SVM & KNN: When to Use What

This practical compares Support Vector Machine (SVM), K-Nearest Neighbors (KNN),
and Random Forest on the bundled Wisconsin Diagnostic Breast Cancer dataset.
It also demonstrates hyperparameter tuning, bagging, random feature selection,
and feature importance.

**Note:** The lesson title focuses on SVM and KNN, while its supplied description
also mentions bagging and random feature selection. This project covers both:
SVM/KNN comparison is the main exercise, and Random Forest provides the ensemble
and feature-importance component. Educational use only; not a medical diagnostic tool.

## Setup (Windows PowerShell)
```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run
```powershell
python src/train.py
```

## Run tests
```powershell
python -m unittest discover -s tests -v
```

## Generated outputs
- `outputs/model_comparison.csv` — test metrics for tuned SVM, KNN and Random Forest
- `outputs/best_parameters.csv` — selected hyperparameters
- `outputs/confusion_matrix_*.png` — confusion matrices
- `outputs/roc_curves.png` — ROC curves with AUC
- `outputs/random_forest_feature_importance.png` — top feature importances

## Concepts covered
- **SVM:** Finds a decision boundary with a large margin. RBF kernels can model
  nonlinear boundaries. Feature scaling is important.
- **KNN:** Predicts from the labels of nearby training samples. It is intuitive
  and flexible, but prediction can be slower with large datasets and it is
  sensitive to feature scale and the choice of `k`.
- **Random Forest:** Uses bootstrap samples (bagging) and random feature subsets
  at splits to reduce variance. Impurity-based feature importance is included.
- **Tuning:** `GridSearchCV` chooses hyperparameters using cross-validation on
  the training split only; the test split remains held out for final evaluation.

## Git tasks
Replace `YOUR_NAME` with your GitHub username/name:
```bash
git checkout -b feat/aiml-W3-YOUR_NAME
git add .
git commit -m "feat: add svm and knn classification experiments"
git add outputs tests README.md
git commit -m "feat: tune svm and knn and compare ensemble models"
git push -u origin feat/aiml-W3-YOUR_NAME
```
Copy this project folder into your public repository before running Git commands.
