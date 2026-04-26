from src.data.generator import generate_synthetic_data


def test_generate_synthetic_data_shape_and_required_columns():
    df = generate_synthetic_data(n_samples=200, fraud_ratio=0.1)

    assert len(df) == 200
    for col in [
        "TransactionID",
        "isFraud",
        "TransactionDT",
        "TransactionAmt",
        "id_31",
        "DeviceInfo",
        "R_emaildomain",
        "id_23",
        "id_27",
    ]:
        assert col in df.columns


def test_generate_synthetic_data_fraud_ratio_is_approximately_respected():
    n_samples = 1000
    fraud_ratio = 0.2
    df = generate_synthetic_data(n_samples=n_samples, fraud_ratio=fraud_ratio)

    expected_frauds = int(n_samples * fraud_ratio)
    assert int(df["isFraud"].sum()) == expected_frauds
