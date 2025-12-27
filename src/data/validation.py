import argparse
import inspect
import json
from pathlib import Path
from typing import Tuple
import zipfile

import pandas as pd
import great_expectations as ge
from great_expectations.core import ExpectationSuite
try:
    from great_expectations.expectations.expectation_configuration import (
        ExpectationConfiguration,
    )
except ImportError:  # Fallback for older Great Expectations versions.
    from great_expectations.core.expectation_configuration import (  # type: ignore
        ExpectationConfiguration,
    )

_EXPECTATION_CONFIG_PARAMS = set(
    inspect.signature(ExpectationConfiguration).parameters
)
_EXPECTATION_TYPE_FIELD = (
    "type" if "type" in _EXPECTATION_CONFIG_PARAMS else "expectation_type"
)
_LEGACY_EXPECTATION_TYPE_FIELD = (
    "expectation_type" if _EXPECTATION_TYPE_FIELD == "type" else "type"
)
_SUITE_PARAMS = set(inspect.signature(ExpectationSuite).parameters)
_SUITE_NAME_FIELD = (
    "name" if "name" in _SUITE_PARAMS else "expectation_suite_name"
)
_LEGACY_SUITE_NAME_FIELD = (
    "expectation_suite_name" if _SUITE_NAME_FIELD == "name" else "name"
)

TARGET_COLUMN = "default.payment.next.month"
EXPECTED_COLUMNS = [
    "ID",
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    "PAY_0",
    "PAY_2",
    "PAY_3",
    "PAY_4",
    "PAY_5",
    "PAY_6",
    "BILL_AMT1",
    "BILL_AMT2",
    "BILL_AMT3",
    "BILL_AMT4",
    "BILL_AMT5",
    "BILL_AMT6",
    "PAY_AMT1",
    "PAY_AMT2",
    "PAY_AMT3",
    "PAY_AMT4",
    "PAY_AMT5",
    "PAY_AMT6",
    TARGET_COLUMN,
]

PAY_STATUS_COLS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]


def read_data(path: str) -> pd.DataFrame:
    """Read CSV or ZIP containing a single CSV."""
    data_path = Path(path)
    if data_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(data_path) as zf:
            csv_name = zf.namelist()[0]
            with zf.open(csv_name) as handle:
                return pd.read_csv(handle)
    return pd.read_csv(data_path)


def build_expectation_configuration(
    expectation_type: str, kwargs: dict
) -> ExpectationConfiguration:
    if _EXPECTATION_TYPE_FIELD == "type":
        return ExpectationConfiguration(type=expectation_type, kwargs=kwargs)
    return ExpectationConfiguration(expectation_type=expectation_type, kwargs=kwargs)


def build_expectation_suite() -> ExpectationSuite:
    suite = ExpectationSuite(**{_SUITE_NAME_FIELD: "credit_data_suite"})

    suite.add_expectation(
        build_expectation_configuration(
            "expect_table_columns_to_match_ordered_list",
            {"column_list": EXPECTED_COLUMNS},
        )
    )

    for col in EXPECTED_COLUMNS:
        suite.add_expectation(
            build_expectation_configuration(
                "expect_column_values_to_not_be_null",
                {"column": col},
            )
        )

    suite.add_expectation(
        build_expectation_configuration(
            "expect_column_values_to_be_unique",
            {"column": "ID"},
        )
    )
    suite.add_expectation(
        build_expectation_configuration(
            "expect_column_values_to_be_between",
            {"column": "LIMIT_BAL", "min_value": 0, "max_value": 10000000},
        )
    )
    suite.add_expectation(
        build_expectation_configuration(
            "expect_column_values_to_be_between",
            {"column": "AGE", "min_value": 18, "max_value": 100},
        )
    )
    suite.add_expectation(
        build_expectation_configuration(
            "expect_column_values_to_be_in_set",
            {"column": "SEX", "value_set": [1, 2]},
        )
    )
    suite.add_expectation(
        build_expectation_configuration(
            "expect_column_values_to_be_in_set",
            {"column": "EDUCATION", "value_set": [0, 1, 2, 3, 4, 5, 6]},
        )
    )
    suite.add_expectation(
        build_expectation_configuration(
            "expect_column_values_to_be_in_set",
            {"column": "MARRIAGE", "value_set": [0, 1, 2, 3]},
        )
    )
    suite.add_expectation(
        build_expectation_configuration(
            "expect_column_values_to_be_in_set",
            {"column": TARGET_COLUMN, "value_set": [0, 1]},
        )
    )

    for col in PAY_STATUS_COLS:
        suite.add_expectation(
            build_expectation_configuration(
                "expect_column_values_to_be_between",
                {"column": col, "min_value": -2, "max_value": 9},
            )
        )

    return suite


def save_expectation_suite(suite: ExpectationSuite, suite_path: str) -> None:
    path = Path(suite_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(suite.to_json_dict(), handle, indent=2)


def load_expectation_suite(suite_path: str) -> ExpectationSuite:
    with Path(suite_path).open("r", encoding="utf-8") as handle:
        suite_dict = json.load(handle)
    expectations = []
    for exp in suite_dict["expectations"]:
        exp_data = dict(exp)
        if (
            _EXPECTATION_TYPE_FIELD not in exp_data
            and _LEGACY_EXPECTATION_TYPE_FIELD in exp_data
        ):
            exp_data[_EXPECTATION_TYPE_FIELD] = exp_data.pop(
                _LEGACY_EXPECTATION_TYPE_FIELD
            )
        expectations.append(ExpectationConfiguration(**exp_data))
    suite_name = suite_dict.get(_SUITE_NAME_FIELD)
    if suite_name is None:
        suite_name = suite_dict.get(_LEGACY_SUITE_NAME_FIELD)
    return ExpectationSuite(
        **{_SUITE_NAME_FIELD: suite_name},
        expectations=expectations,
        meta=suite_dict.get("meta"),
    )


def ensure_expectation_suite(suite_path: str) -> ExpectationSuite:
    path = Path(suite_path)
    if path.exists():
        return load_expectation_suite(suite_path)
    suite = build_expectation_suite()
    save_expectation_suite(suite, suite_path)
    return suite


def validate_dataframe(
    df: pd.DataFrame, suite: ExpectationSuite
) -> Tuple[bool, object]:
    if hasattr(ge, "from_pandas"):
        ge_df = ge.from_pandas(df)
        result = ge_df.validate(expectation_suite=suite)
    else:
        from great_expectations.core.batch import Batch
        from great_expectations.execution_engine import PandasExecutionEngine
        from great_expectations.util import build_in_memory_runtime_context
        from great_expectations.validator.validator import Validator

        batch = Batch(data=df)
        validator = Validator(
            execution_engine=PandasExecutionEngine(),
            data_context=build_in_memory_runtime_context(),
            batches=[batch],
        )
        result = validator.validate(expectation_suite=suite)
    return bool(result.success), result


def validate_file(data_path: str, suite_path: str) -> Tuple[bool, object]:
    suite = ensure_expectation_suite(suite_path)
    df = read_data(data_path)
    return validate_dataframe(df, suite)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate credit default data.")
    parser.add_argument("--data-path", required=True, help="Path to CSV or ZIP data.")
    parser.add_argument(
        "--suite-path",
        default="data/expectations/credit_data_suite.json",
        help="Path to expectation suite JSON.",
    )
    parser.add_argument(
        "--fail-on-error",
        action="store_true",
        help="Exit with non-zero status on validation failure.",
    )
    args = parser.parse_args()

    success, _ = validate_file(args.data_path, args.suite_path)
    if not success and args.fail_on_error:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
