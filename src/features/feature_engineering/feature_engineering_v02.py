"""Create processed.v02 with deterministic feature engineering."""

import argparse
from pathlib import Path

import pandas as pd
import yaml
from sqlalchemy import inspect

from src.database import get_engine
from src.etl import load_data_from_postgres


# This file lives in src/feature_engineering/, so three parent levels
# are needed to reach the project root.
# PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
PROJECT_ROOT = Path(__file__).resolve().parents[3]
MANIFEST_DIR = PROJECT_ROOT / "configs" / "datasets"


# Ordinal ranks use ascending values for the agreed conceptual order.
# Special categories are kept outside the ordinal scale and get an indicator.
SAVINGS_ACCOUNT_RANKS = {
    " ... < 100 DM": 0,
    "100 <= ... < 500 DM": 1,
    "500 <= ... < 1000 DM": 2,
    "... >= 1000 DM": 3,
}

SAVINGS_UNKNOWN_CATEGORIES = {
    "unknown/ no savings account",
}

EMPLOYMENT_RANKS = {
    "... < 1 year": 0,
    "1 <= ... < 4 years": 1,
    "4 <= ... < 7 years": 2,
    ".. >= 7 years": 3,
}

UNEMPLOYED_CATEGORIES = {
    "unemployed",
}

PERSONAL_STATUS_GROUPS = {
    "male : single": "male_single",
    "male : married/widowed": "male_partnered_or_previously_partnered",
    "male : divorced/separated": "male_partnered_or_previously_partnered",
    "female : divorced/separated/married": "female_partnered_or_previously_partnered",
}

PERSONAL_STATUS_RANKS = {
    "male_single": 0,
    "male_partnered_or_previously_partnered": 1,
    "female_partnered_or_previously_partnered": 2,
}

PROPERTY_RANKS = {
    "unknown / no property": 0,
    "car or other": 1,
    "building society savings agreement / life insurance": 2,
    "real estate": 3,
}

HOUSING_OWN_MAPPING = {
    "own": 1,
    "rent": 0,
    "for free": 0,
}

JOB_RANKS = {
    "unemployed / unskilled - non-resident": 0,
    "unskilled - resident": 1,
    "skilled employee / official": 2,
    "management / self-employed /highly qualified employee / officer": 3,
}

OTHER_DEBTORS_RANKS = {
    "guarantor": 0,
    "none": 1,
    "co-applicant": 2,
}

OTHER_INSTALLMENT_PLANS_RANKS = {
    "none": 0,
    "stores": 1,
    "bank": 2,
}

# These ranks reflect the previously agreed ordering based on observed GCR.
CHECKING_ACCOUNT_RANKS = {
    "no checking account": 0,
    "... >= 200 DM / salary assignments for at least 1 year": 1,
    "0 <= ... < 200 DM": 2,
    "... < 0 DM": 3,
}

# V02 updates the names of the existing V01 credit-history groups.
CREDIT_HISTORY_GROUPS = {
    "critical account/ other credits existing (not at this bank)":
        "critical_or_other_credits",
    "existing credits paid back duly till now":
        "credits_paid_duly_or_past_delay",
    "delay in paying off in the past":
        "credits_paid_duly_or_past_delay",
    "all credits at this bank paid back duly":
        "all_credits_paid_duly_or_no_credits",
    "no credits taken/ all credits paid back duly":
        "all_credits_paid_duly_or_no_credits",
}

CREDIT_HISTORY_GROUP_RANKS = {
    "critical_or_other_credits": 1,
    "credits_paid_duly_or_past_delay": 2,
    "all_credits_paid_duly_or_no_credits": 3,
}

# Explicit category-to-column mapping keeps train and test schemas identical.
PURPOSE_CATEGORIES = {
    "business": "purpose_business",
    "car (new)": "purpose_car_new",
    "car (used)": "purpose_car_used",
    "domestic appliances": "purpose_domestic_appliances",
    "education": "purpose_education",
    "furniture/equipment": "purpose_furniture_equipment",
    "others": "purpose_others",
    "radio/television": "purpose_radio_television",
    "repairs": "purpose_repairs",
    "retraining": "purpose_retraining",
}

TELEPHONE_MAPPING = {
    "yes": 1,
    "none": 0,
}

FOREIGN_WORKER_MAPPING = {
    "yes": 1,
    "no": 0,
}


def _validate_categories(
    data: pd.DataFrame,
    column: str,
    allowed_categories: set[str] | dict,
    extra_categories: set[str] | None = None,
) -> None:
    """Raise a useful error if source categories are not covered by mappings."""
    observed = set(data[column].dropna().unique())
    allowed = set(allowed_categories) | set(extra_categories or [])
    unknown = observed - allowed

    if unknown:
        raise ValueError(
            f"Unmapped categories in '{column}': {sorted(unknown)}. "
            f"Observed categories: {sorted(observed)}"
        )


def _validate_no_nulls(data: pd.DataFrame, column: str) -> None:
    """Require complete values for features that must be encoded as binary/rank."""
    if data[column].isna().any():
        raise ValueError(f"Column '{column}' contains null values.")


def _map_rank(
    data: pd.DataFrame,
    column: str,
    mapping: dict,
    feature_name: str,
    *,
    extra_categories: set | None = None,
) -> pd.Series:
    """Map categories to ranks, leaving separately handled categories null."""
    _validate_categories(
        data,
        column,
        mapping,
        extra_categories=extra_categories,
    )
    return data[column].map(mapping).astype("float64")


def add_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add/update v02 features while preserving all source columns."""
    result = data.copy()

    # Savings: known monetary intervals are ranked; unknown/no account is separate.
    result["savings_account_rank"] = _map_rank(
        result,
        "savings_account_or_bounds",
        SAVINGS_ACCOUNT_RANKS,
        "savings_account_rank",
        extra_categories=SAVINGS_UNKNOWN_CATEGORIES,
    )
    result["is_unknown_or_no_savings"] = (
        result["savings_account_or_bounds"]
        .isin(SAVINGS_UNKNOWN_CATEGORIES)
        .astype("int8")
    )

    # Employment tenure: employed intervals are ranked; unemployed is separate.
    result["present_employment_since_rank"] = _map_rank(
        result,
        "present_employment_since",
        EMPLOYMENT_RANKS,
        "present_employment_since_rank",
        extra_categories=UNEMPLOYED_CATEGORIES,
    )
    result["is_unemployed"] = (
        result["present_employment_since"]
        .isin(UNEMPLOYED_CATEGORIES)
        .astype("int8")
    )

    # Combine the two male categories before assigning the agreed rank.
    _validate_categories(
        result,
        "personal_status_and_sex",
        PERSONAL_STATUS_GROUPS,
    )
    personal_group = result["personal_status_and_sex"].map(
        PERSONAL_STATUS_GROUPS
    )
    result["personal_status_and_sex_group"] = personal_group.astype("string")
    result["personal_status_and_sex_group_rank"] = (
        personal_group.map(PERSONAL_STATUS_RANKS).astype("int8")
    )

    # Property: conceptual order from less to more financial backing.
    result["property_rank"] = _map_rank(
        result,
        "property",
        PROPERTY_RANKS,
        "property_rank",
    )

    # Housing: own vs rent/free; no order is imposed between rent and free.
    _validate_categories(result, "housing", HOUSING_OWN_MAPPING)
    result["housing_own"] = (
        result["housing"].map(HOUSING_OWN_MAPPING).astype("int8")
    )

    # Job: conceptual order from lower to higher occupational qualification.
    result["job_rank"] = _map_rank(
        result,
        "job",
        JOB_RANKS,
        "job_rank",
    )

    # Other debtors/guarantors: guarantor -> none -> co-applicant.
    result["other_debtors_or_guarantors_rank"] = _map_rank(
        result,
        "other_debtors_or_guarantors",
        OTHER_DEBTORS_RANKS,
        "other_debtors_or_guarantors_rank",
    )

    # Other installment plans: none -> stores -> bank.
    result["other_installment_plans_rank"] = _map_rank(
        result,
        "other_installment_plans",
        OTHER_INSTALLMENT_PLANS_RANKS,
        "other_installment_plans_rank",
    )

    # Checking-account ordering is based on previously observed GCR.
    result["status_of_existing_checking_account_rank"] = _map_rank(
        result,
        "status_of_existing_checking_account",
        CHECKING_ACCOUNT_RANKS,
        "status_of_existing_checking_account_rank",
    )

    # Update the V01 credit-history group definitions without changing column names.
    _validate_no_nulls(result, "credit_history")
    _validate_categories(result, "credit_history", CREDIT_HISTORY_GROUPS)
    history_group = result["credit_history"].map(CREDIT_HISTORY_GROUPS)
    result["credit_history_group"] = history_group.astype("string")
    result["credit_history_group_rank"] = (
        history_group.map(CREDIT_HISTORY_GROUP_RANKS).astype("int8")
    )

    # One-Hot encode every known purpose category; retain the original purpose column.
    _validate_no_nulls(result, "purpose")
    _validate_categories(result, "purpose", PURPOSE_CATEGORIES)
    for category, feature_name in PURPOSE_CATEGORIES.items():
        result[feature_name] = result["purpose"].eq(category).astype("int8")

    # Binary indicators; original source columns are retained.
    _validate_no_nulls(result, "telephone")
    _validate_categories(result, "telephone", TELEPHONE_MAPPING)
    result["telephone_is_yes"] = (
        result["telephone"].map(TELEPHONE_MAPPING).astype("int8")
    )

    _validate_no_nulls(result, "foreign_worker")
    _validate_categories(result, "foreign_worker", FOREIGN_WORKER_MAPPING)
    result["foreign_worker_is_yes"] = (
        result["foreign_worker"].map(FOREIGN_WORKER_MAPPING).astype("int8")
    )

    return result


def build_manifest(
    source_version: str = "v01",
    target_version: str = "v02",
) -> dict:
    """Return dataset lineage and the v02 feature-engineering specification."""
    purpose_features = list(PURPOSE_CATEGORIES.values())
    created_features = [
        "telephone_is_yes",
        "foreign_worker_is_yes",
        *purpose_features,
    ]
    modified_features = [
        "credit_history_group",
        "credit_history_group_rank",
    ]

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
                "status": "deterministic_features_added_and_updated",
                "parent_dataset": f"processed.{source_version}",
                "steps": [
                    {
                        "name": "savings_account_rank",
                        "rule": "Rank known savings intervals from low to high.",
                        "mapping": SAVINGS_ACCOUNT_RANKS,
                        "special_category": "unknown/ no savings account",
                        "special_category_rank": None,
                        "indicator": "is_unknown_or_no_savings",
                    },
                    {
                        "name": "present_employment_since_rank",
                        "rule": "Rank employment-tenure intervals from low to high.",
                        "mapping": EMPLOYMENT_RANKS,
                        "special_category": "unemployed",
                        "special_category_rank": None,
                        "indicator": "is_unemployed",
                    },
                    {
                        "name": "personal_status_and_sex_group_rank",
                        "rule": (
                            "Combine the two male partnered-status categories, "
                            "then rank the three groups."
                        ),
                        "group_mapping": PERSONAL_STATUS_GROUPS,
                        "rank_mapping": PERSONAL_STATUS_RANKS,
                    },
                    {
                        "name": "property_rank",
                        "rule": "Conceptual order from less to more financial backing.",
                        "mapping": PROPERTY_RANKS,
                    },
                    {
                        "name": "housing_own",
                        "rule": "own = 1; rent or for free = 0.",
                        "mapping": HOUSING_OWN_MAPPING,
                    },
                    {
                        "name": "job_rank",
                        "rule": (
                            "Conceptual occupational order from lower to "
                            "higher qualification."
                        ),
                        "mapping": JOB_RANKS,
                    },
                    {
                        "name": "other_debtors_or_guarantors_rank",
                        "rule": "guarantor -> none -> co-applicant.",
                        "mapping": OTHER_DEBTORS_RANKS,
                    },
                    {
                        "name": "other_installment_plans_rank",
                        "rule": "none -> stores -> bank.",
                        "mapping": OTHER_INSTALLMENT_PLANS_RANKS,
                    },
                    {
                        "name": "status_of_existing_checking_account_rank",
                        "rule": "Fixed rank based on previously observed GCR.",
                        "mapping": CHECKING_ACCOUNT_RANKS,
                        "caveat": (
                            "This ordering uses target-rate information observed "
                            "before cross-validation. It is not recalculated within "
                            "CV folds and may make CV estimates optimistic."
                        ),
                    },
                    {
                        "name": "credit_history_group",
                        "rule": "Update the V01 groups using descriptive group names.",
                        "mapping": CREDIT_HISTORY_GROUPS,
                        "rank_feature": "credit_history_group_rank",
                        "rank_mapping": CREDIT_HISTORY_GROUP_RANKS,
                        "caveat": (
                            "The grouping was motivated by target rates observed "
                            "on the full training dataset. It is not recalculated "
                            "inside CV folds; CV estimates may therefore be "
                            "somewhat optimistic."
                        ),
                    },
                    {
                        "name": "purpose_one_hot",
                        "rule": (
                            "Create one binary feature for every purpose category; "
                            "retain the original purpose column."
                        ),
                        "mapping": PURPOSE_CATEGORIES,
                    },
                    {
                        "name": "telephone_is_yes",
                        "rule": "yes = 1; none = 0.",
                        "mapping": TELEPHONE_MAPPING,
                    },
                    {
                        "name": "foreign_worker_is_yes",
                        "rule": "yes = 1; no = 0.",
                        "mapping": FOREIGN_WORKER_MAPPING,
                    },
                ],
                "created_features": created_features,
                "modified_features": modified_features,
                "removed_features": [],
                "notes": (
                    "All source columns and previously engineered V01/V02 "
                    "features are preserved. The two credit-history features "
                    "keep their names but use the updated group labels and "
                    "rank scale. Purpose remains available in its original "
                    "categorical form in addition to its ten binary indicators. "
                    "Train and test use the same explicit purpose-category "
                    "mapping. Ordinal ranks are stored as numeric values. "
                    "Model-level scaling and feature selection remain in "
                    "model definitions. No scaling is performed here."
                ),
            },
        }
    }


def create_dataset_versions(
    source_version: str = "v01",
    target_version: str = "v02",
    overwrite: bool = False,
) -> None:
    """Create train/test tables for a processed dataset version."""
    if source_version == target_version:
        raise ValueError("Source and target versions must be different.")

    train, test = load_data_from_postgres(
        schema="processed",
        version=source_version,
        load_test=True,
    )

    train_fe = add_features(train)
    test_fe = add_features(test)

    target_column = "good_credit_risk"

    train_features = [
        column for column in train_fe.columns
        if column != target_column
    ]

    test_features = list(test_fe.columns)

    if train_features != test_features:
        raise ValueError(
            "Train and test feature columns do not match after feature engineering."
        )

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

    # Both writes and replacement of existing target tables share one transaction.
    # The source tables are never dropped or modified.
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
    parser.add_argument("--source-version", default="v01")
    parser.add_argument("--target-version", default="v02")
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
