from src.data.validation import validate_file


def test_validation_passes():
    success, _ = validate_file(
        "tests/data/valid_sample.csv",
        "data/expectations/credit_data_suite.json",
    )
    assert success


def test_validation_fails():
    success, _ = validate_file(
        "tests/data/invalid_sample.csv",
        "data/expectations/credit_data_suite.json",
    )
    assert not success
