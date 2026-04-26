import pandas as pd

from src.features.feature_engineering import IEEEFeatureTransformer


def test_fit_returns_self():
    transformer = IEEEFeatureTransformer()
    result = transformer.fit(pd.DataFrame({"x": [1, 2]}))
    assert result is transformer


def test_transform_encodes_categorical_drops_original_and_fills_missing():
    transformer = IEEEFeatureTransformer()
    df = pd.DataFrame(
        {
            "id_31": ["chrome", None],
            "DeviceInfo": ["Windows", "iOS"],
            "num_col": [1.5, None],
        }
    )

    out = transformer.transform(df)

    assert "id_31" not in out.columns
    assert "DeviceInfo" not in out.columns
    assert "id_31_encoded" in out.columns
    assert "DeviceInfo_encoded" in out.columns
    assert out.isna().sum().sum() == 0
