from io import BytesIO
from unittest import TestCase
from unittest.mock import patch

import pandas as pd

from app import app


class ModelSelectionTests(TestCase):
    def test_first_model_with_highest_accuracy_wins(self):
        csv = b"feature,target\n0,0\n1,1\n2,0\n3,1\n4,0\n5,1\n"
        cases = [
            ([0.0, 0.0, 0.0], "Logistic Regression", "0.00"),
            ([0.0, 0.5, 0.5], "Random Forest", "0.50"),
            ([0.0, 0.5, 1.0], "SVM", "1.00"),
        ]
        for scores, winner, accuracy in cases:
            with self.subTest(scores=scores), patch("app.accuracy_score", side_effect=scores):
                response = app.test_client().post(
                    "/", data={"file": (BytesIO(csv), "sample.csv"), "target": "target"}
                )
                self.assertEqual(response.status_code, 200)
                self.assertIn(
                    f"Best Model: {winner} | Accuracy: {accuracy}",
                    response.get_data(as_text=True),
                )


class ConfusionMatrixTests(TestCase):
    def test_confusion_matrix_uses_best_model_predictions(self):
        csv = (
            b"feature,target\n"
            b"0,cat\n1,dog\n2,cat\n3,dog\n4,cat\n"
            b"5,dog\n6,cat\n7,dog\n8,cat\n9,dog\n"
        )

        def fixed_split(X, y, **kwargs):
            return X.iloc[:8], X.iloc[8:], y.iloc[:8], y.iloc[8:]

        with patch("app.train_test_split", side_effect=fixed_split), \
                patch("app.LogisticRegression") as logistic, \
                patch("app.RandomForestClassifier") as random_forest, \
                patch("app.SVC") as svm:

            logistic.return_value.predict.return_value = [0, 0]
            random_forest.return_value.predict.return_value = [0, 1]
            svm.return_value.predict.return_value = [1, 1]

            response = app.test_client().post(
                "/",
                data={"file": (BytesIO(csv), "sample.csv"), "target": "target"}
            )

        html = response.get_data(as_text=True)

        self.assertEqual(response.status_code, 200)
        self.assertIn("Best Model: Random Forest | Accuracy: 1.00", html)
        self.assertIn("Confusion Matrix", html)
        self.assertIn("<th>cat</th>", html)
        self.assertIn("<th>dog</th>", html)
        self.assertRegex(html, r"<th>cat</th>\s*<td>1</td>\s*<td>0</td>")
        self.assertRegex(html, r"<th>dog</th>\s*<td>0</td>\s*<td>1</td>")


class TrainingTests(TestCase):
    def test_training_with_typed_columns(self):
        for kind in ("datetime", "naive", "category", "numeric"):
            with self.subTest(kind=kind):
                self.check_training(kind)

    def check_training(self, kind):
        frame = pd.DataFrame({"score": range(20), "label": ["a", "b"] * 10})
        if kind == "datetime":
            frame["observed"] = pd.date_range("2026-01-01", periods=20, tz="UTC")
        elif kind == "naive":
            frame["observed"] = pd.date_range("2026-01-01", periods=20)
        elif kind == "category":
            frame["group"] = pd.Categorical(["blue", "green"] * 10)
        with app.test_client() as client, patch("app.pd.read_csv", return_value=frame):
            result = client.post("/", data={"target": "label", "file": (BytesIO(b""), "data.csv")})
        self.assertEqual(result.status_code, 200)
        self.assertIn(b"Best Model:", result.data)
        self.assertTrue(all(pd.api.types.is_numeric_dtype(dtype) for dtype in frame.dtypes))
        if kind in ("datetime", "naive"):
            self.assertEqual(frame["observed"].diff().iloc[1], 86400)