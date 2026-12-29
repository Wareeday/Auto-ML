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


class TrainingTests(TestCase):
    def test_missing_values_are_reported_on_the_upload_form(self):
        for row, columns in ((b",0", "score"), (b"2,NaN", "label"), (b",", "score, label")):
            with self.subTest(row=row):
                csv = b"score,label\n0,0\n1,1\n" + row + b"\n3,1\n4,0\n5,1\n"
                response = app.test_client().post(
                    "/", data={"file": (BytesIO(csv), "sample.csv"), "target": "label"}
                )
                self.assertEqual(response.status_code, 400)
                page = response.get_data(as_text=True)
                self.assertIn(f"missing values in {columns}", page)
                self.assertIn('type="file"', page)
                self.assertNotIn("Best Model:", page)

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
