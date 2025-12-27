import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from .validation import (
    TARGET_COLUMN,
    ensure_expectation_suite,
    read_data,
    validate_dataframe,
)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.drop_duplicates().copy()
    return cleaned


def prepare_dataset(
    input_path: str,
    output_dir: str,
    test_size: float,
    random_state: int,
    suite_path: str,
) -> None:
    df = read_data(input_path)

    suite = ensure_expectation_suite(suite_path)
    success, _ = validate_dataframe(df, suite)
    if not success:
        raise ValueError("Data validation failed. Fix data or expectations first.")

    df = clean_data(df)
    if "ID" in df.columns:
        df = df.drop(columns=["ID"])

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    train_df = pd.concat([X_train, y_train], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(output_path / "train.csv", index=False)
    test_df.to_csv(output_path / "test.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare train/test datasets.")
    parser.add_argument("--input", required=True, help="Path to raw CSV or ZIP.")
    parser.add_argument(
        "--output-dir",
        default="data/processed",
        help="Directory for processed train/test files.",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--suite-path",
        default="data/expectations/credit_data_suite.json",
        help="Path to expectation suite JSON.",
    )
    args = parser.parse_args()

    prepare_dataset(
        input_path=args.input,
        output_dir=args.output_dir,
        test_size=args.test_size,
        random_state=args.random_state,
        suite_path=args.suite_path,
    )


if __name__ == "__main__":
    main()
