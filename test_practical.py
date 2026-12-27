"""Unit tests for the W3D4 classification practical."""
import unittest
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parents[1]


class TestW3D4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        frame = pd.read_csv(ROOT / "data" / "breast_cancer.csv")
        cls.X = frame.drop(columns="target")
        cls.y = frame["target"]
        cls.X_train, cls.X_test, cls.y_train, cls.y_test = train_test_split(
            cls.X, cls.y, test_size=0.2, random_state=42, stratify=cls.y
        )

    def test_dataset_has_expected_shape_and_classes(self):
        self.assertGreaterEqual(len(self.X), 500)
        self.assertEqual(set(self.y.unique()), {0, 1})

    def test_svm_pipeline_predicts(self):
        model = make_pipeline(StandardScaler(), SVC(probability=True, random_state=42))
        model.fit(self.X_train, self.y_train)
        self.assertEqual(len(model.predict(self.X_test)), len(self.y_test))

    def test_knn_pipeline_predicts(self):
        model = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5))
        model.fit(self.X_train, self.y_train)
        self.assertEqual(len(model.predict(self.X_test)), len(self.y_test))

    def test_random_forest_predicts(self):
        model = RandomForestClassifier(n_estimators=20, random_state=42)
        model.fit(self.X_train, self.y_train)
        self.assertEqual(len(model.predict(self.X_test)), len(self.y_test))


if __name__ == "__main__":
    unittest.main()
