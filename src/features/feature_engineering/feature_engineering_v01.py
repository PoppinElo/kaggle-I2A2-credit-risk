"""Create a versioned dataset with deterministic feature engineering."""

import argparse
from pathlib import Path

import pandas as pd
import yaml
from sqlalchemy import inspect

from src.database import get_engine
from src.etl import load_data_from_postgres


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_DIR = PROJECT_ROOT / "configs" / "datasets"

CREDIT_HISTORY_GROUPS = {
    "no credits taken/ all credits paid back duly": "A",
    "all credits at this bank paid back duly": "A",
    "delay in paying off in the past": "B",
    "existing credits paid back duly till now": "B",
    "critical account/ other credits existing (not at this bank)": "C",
}

CREDIT_HISTORY_GROUP_RANKS = {
    "C": 0,
    "B": 1,
    "A": 2,
}

AGE_GROUP_RANKS = {
    "18-34": 0,
    "35-49": 1,
    "50+": 2,
}

CREDIT_AMOUNT_GROUP_RANKS = {
    "0-4000": 0,
    "4000-11000": 1,
    "11000-20000": 2,
}

INSTALLMENT_RATE_GROUPS = {
    1: "1-2",
    2: "1-2",
    3: "3-4",
    4: "3-4",
}

INSTALLMENT_RATE_GROUP_RANKS = {
    "1-2": 0,
    "3-4": 1,
}


def add_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add deterministic FE columns while preserving original columns."""
    result = data.copy()

    # Age: intervals [18, 35), [35, 50), [50, 100).
    age = result["age_in_years"]
    age_group = pd.cut(
        age,
        bins=[18, 35, 50, 100],
        labels=["18-34", "35-49", "50+"],
        right=False,
    )

    if age_group.isna().any():
        invalid = sorted(age[age_group.isna()].dropna().unique().tolist())
        raise ValueError(f"Age values outside defined intervals: {invalid}")

    result["age_gt_50"] = (age > 50).astype("int8")
    result["age_group"] = age_group.astype("string")
    result["age_group_rank"] = (
        result["age_group"].map(AGE_GROUP_RANKS).astype("int8")
    )

    # Credit amount: intervals [0, 4000], (4000, 11000], (11000, 20000].
    amount = result["credit_amount"]
    amount_group = pd.cut(
        amount,
        bins=[0, 4000, 11000, 20000],
        labels=["0-4000", "4000-11000", "11000-20000"],
        right=True,
        include_lowest=True,
    )

    if amount_group.isna().any():
        invalid = sorted(amount[amount_group.isna()].dropna().unique().tolist())
        raise ValueError(
            f"Credit amounts outside defined intervals [0, 20000]: {invalid}"
        )

    result["log_credit_amount"] = (amount + 1).map(
        __import__("math").log
    )
    result["credit_amount_group"] = amount_group.astype("string")
    result["credit_amount_group_rank"] = (
        result["credit_amount_group"]
        .map(CREDIT_AMOUNT_GROUP_RANKS)
        .astype("int8")
    )

    # Fixed mapping based on the previously observed training target rates.
    # It is intentionally not recalculated inside CV folds.
    history_group = result["credit_history"].map(CREDIT_HISTORY_GROUPS)

    if history_group.isna().any():
        unknown = sorted(
            result.loc[history_group.isna(), "credit_history"]
            .dropna()
            .unique()
            .tolist()
        )
        raise ValueError(f"Unmapped credit_history categories: {unknown}")

    result["credit_history_group"] = history_group.astype("string")
    result["credit_history_group_rank"] = (
        result["credit_history_group"]
        .map(CREDIT_HISTORY_GROUP_RANKS)
        .astype("int8")
    )

    # Installment rate: 1-2 versus 3-4.
    installment = result[
        "installment_rate_in_percentage_of_disposable_income"
    ]
    installment_group = installment.map(INSTALLMENT_RATE_GROUPS)

    if installment_group.isna().any():
        unknown = sorted(
            installment[installment_group.isna()].dropna().unique().tolist()
        )
        raise ValueError(f"Unexpected installment-rate values: {unknown}")

    result["installment_rate_group"] = installment_group.astype("string")
    result["installment_rate_group_rank"] = (
        result["installment_rate_group"]
        .map(INSTALLMENT_RATE_GROUP_RANKS)
        .astype("int8")
    )

    return result


def build_manifest(
    source_version: str = "v00",
    target_version: str = "v01",
) -> dict:
    """Return the dataset lineage and FE specification."""
    return {
        "dataset": {
            "name": "credit_applications",
            "schema": "processed",
            "version": target_version,
            "table": f"credit_applications_train_{target_version}",
            "source": "PostgreSQL",
            "target": "good_credit_risk",
            "id_columns": ["id"],
            "feature_engineering": {
                "version": target_version,
                "status": "deterministic_features_added",
                "parent_dataset": f"processed.{source_version}",
                "steps": [
                    {
                        "name": "age_gt_50",
                        "rule": "age_in_years > 50",
                    },
                    {
                        "name": "age_group",
                        "rule": "[18,35), [35,50), [50,100)",
                        "rank_feature": "age_group_rank",
                        "rank_order": {
                            "18-34": 0,
                            "35-49": 1,
                            "50+": 2,
                        },
                    },
                    {
                        "name": "log_credit_amount",
                        "rule": "natural_log(credit_amount + 1)",
                    },
                    {
                        "name": "credit_amount_group",
                        "rule": "[0,4000], (4000,11000], (11000,20000]",
                        "rank_feature": "credit_amount_group_rank",
                        "rank_order": {
                            "0-4000": 0,
                            "4000-11000": 1,
                            "11000-20000": 2,
                        },
                    },
                    {
                        "name": "credit_history_group",
                        "rule": "Fixed mapping to groups A, B, C",
                        "mapping": CREDIT_HISTORY_GROUPS,
                        "rank_feature": "credit_history_group_rank",
                        "rank_order": {
                            "C": 0,
                            "B": 1,
                            "A": 2,
                        },
                        "caveat": (
                            "The grouping was motivated by target rates observed "
                            "on the full training dataset. It is not recalculated "
                            "inside CV folds; CV estimates may therefore be "
                            "somewhat optimistic."
                        ),
                    },
                    {
                        "name": "installment_rate_group",
                        "rule": "1-2 versus 3-4",
                        "rank_feature": "installment_rate_group_rank",
                        "rank_order": {
                            "1-2": 0,
                            "3-4": 1,
                        },
                    },
                ],
                "created_features": [
                    "age_gt_50",
                    "age_group",
                    "age_group_rank",
                    "log_credit_amount",
                    "credit_amount_group",
                    "credit_amount_group_rank",
                    "credit_history_group",
                    "credit_history_group_rank",
                    "installment_rate_group",
                    "installment_rate_group_rank",
                ],
                "modified_features": [],
                "removed_features": [],
                "notes": (
                    "Original columns are preserved. duration_in_years is not "
                    "created; duration_in_month remains available. Ordinal "
                    "group ranks are stored as numeric values. Model-level "
                    "scaling, encoding, and feature selection remain in model "
                    "definitions."
                ),
            },
        }
    }


def create_dataset_versions(
    source_version: str = "v00",
    target_version: str = "v01",
    overwrite: bool = False,
) -> None:
    """Create train/test tables for a new processed dataset version."""
    if source_version == target_version:
        raise ValueError("Source and target versions must be different.")

    train, test = load_data_from_postgres(
        schema="processed",
        version=source_version,
        load_test=True,
    )

    train_fe = add_features(train)
    test_fe = add_features(test)

    train_table = f"credit_applications_train_{target_version}"
    test_table = f"credit_applications_test_{target_version}"

    engine = get_engine()
    inspector = inspect(engine)

    existing = [
        table
        for table in (train_table, test_table)
        if inspector.has_table(table, schema="processed")
    ]

    if existing and not overwrite:
        raise RuntimeError(
            "Target tables already exist: "
            + ", ".join(existing)
            + ". To replace them, rerun with --overwrite."
        )

    # Both table writes and any replacement of existing target tables
    # share one transaction. The source tables are never dropped or changed.
    with engine.begin() as connection:
        if overwrite:
            if inspector.has_table(train_table, schema="processed"):
                connection.exec_driver_sql(
                    f'DROP TABLE processed."{train_table}"'
                )
            if inspector.has_table(test_table, schema="processed"):
                connection.exec_driver_sql(
                    f'DROP TABLE processed."{test_table}"'
                )

        train_fe.to_sql(
            train_table,
            connection,
            schema="processed",
            if_exists="fail",
            index=False,
        )
        test_fe.to_sql(
            test_table,
            connection,
            schema="processed",
            if_exists="fail",
            index=False,
        )

    manifest = build_manifest(
        source_version=source_version,
        target_version=target_version,
    )
    manifest_path = MANIFEST_DIR / f"processed_{target_version}.yaml"
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    with manifest_path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(
            manifest,
            file,
            sort_keys=False,
            allow_unicode=True,
        )

    print(f"Created processed.{train_table}: {len(train_fe)} rows")
    print(f"Created processed.{test_table}: {len(test_fe)} rows")
    print(f"Manifest saved to: {manifest_path}")
    print(f"Train columns: {len(train_fe.columns)}")
    print(f"Test columns: {len(test_fe.columns)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a versioned feature-engineered dataset."
    )
    parser.add_argument("--source-version", default="v00")
    parser.add_argument("--target-version", default="v01")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing target-version tables. Does not modify source tables.",
    )
    args = parser.parse_args()
    create_dataset_versions(
        source_version=args.source_version,
        target_version=args.target_version,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()