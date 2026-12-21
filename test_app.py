from io import BytesIO
from unittest.mock import patch

import pandas as pd
import pytest

from app import app


@pytest.mark.parametrize("kind", ["datetime", "naive", "category", "numeric"])
def test_training_with_typed_columns(kind):
    frame = pd.DataFrame({"score": range(20), "label": ["a", "b"] * 10})
    if kind == "datetime":
        frame["observed"] = pd.date_range("2026-01-01", periods=20, tz="UTC")
    elif kind == "naive":
        frame["observed"] = pd.date_range("2026-01-01", periods=20)
    elif kind == "category":
        frame["group"] = pd.Categorical(["blue", "green"] * 10)
    with app.test_client() as client, patch("app.pd.read_csv", return_value=frame):
        result = client.post("/", data={"target": "label", "file": (BytesIO(b""), "data.csv")})
    assert result.status_code == 200
    assert b"Best Model:" in result.data
    assert all(pd.api.types.is_numeric_dtype(dtype) for dtype in frame.dtypes)
    if kind in ("datetime", "naive"):
        assert frame["observed"].diff().iloc[1] == 86400
