from io import BytesIO
from unittest import TestCase
from unittest.mock import patch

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
