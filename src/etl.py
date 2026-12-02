import re
import shutil
from pathlib import Path

import kagglehub
import pandas as pd

from .database import get_engine
from sqlalchemy import text


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"


def download_data():
    """Download competition data and copy files to data/raw."""

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)

    download_path = Path(
        kagglehub.competition_download(
            "i2a2-peru-bank-credit-risk-evaluation"
        )
    )

    print(f"Downloaded files to: {download_path}")

    for file_path in download_path.iterdir():
        if file_path.is_file():
            shutil.copy2(file_path, RAW_DATA_DIR / file_path.name)

    print("Data successfully copied to data/raw/")


def load_data_to_postgres():
    """Load raw CSV files into PostgreSQL."""

    engine = get_engine()

    train = pd.read_csv(RAW_DATA_DIR / "train.csv")
    test = pd.read_csv(RAW_DATA_DIR / "test_without_labels.csv")

    train.to_sql(
        "credit_applications_train",
        engine,
        schema="raw",
        if_exists="fail",
        index=False
    )

    test.to_sql(
        "credit_applications_test",
        engine,
        schema="raw",
        if_exists="fail",
        index=False
    )

    print(f"Train loaded: {len(train)} records")
    print(f"Test loaded: {len(test)} records")


def load_data_from_postgres(
    schema="raw",
    version=None,
    load_test=True
):
    """Load train and optionally test datasets from PostgreSQL."""

    valid_schemas = {"raw", "processed", "features"}

    if schema not in valid_schemas:
        raise ValueError(
            f"Invalid schema: {schema}. "
            f"Choose from {valid_schemas}."
        )

    # Raw tables are not versioned.
    if schema == "raw":
        if version is not None:
            raise ValueError(
                "The raw schema does not support versions."
            )
        suffix = ""

    # Processed and features tables require a version.
    else:
        if version is None:
            raise ValueError(
                f"Schema '{schema}' requires a version."
            )

        if not re.fullmatch(r"v\d{2}", version):
            raise ValueError(
                "Invalid version format. Use formats like v00, v01, v02."
            )

        suffix = f"_{version}"

    train_table = f"credit_applications_train{suffix}"
    test_table = f"credit_applications_test{suffix}"

    engine = get_engine()

    query_train = text(
        f'SELECT * FROM "{schema}"."{train_table}"'
    )

    train = pd.read_sql(query_train, engine)

    if not load_test:
        return train

    query_test = text(
        f'SELECT * FROM "{schema}"."{test_table}"'
    )

    test = pd.read_sql(query_test, engine)

    return train, test


if __name__ == "__main__":
    download_data()
    # load_data_to_postgres()