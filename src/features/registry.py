FEATURE_REGISTRY = {
    # ==========================================
    # ORIGINAL FEATURES - NUMERIC
    # ==========================================

    "duration_in_month": "numeric",
    "credit_amount": "numeric",
    "age_in_years": "numeric",
    "number_of_existing_credits_at_this_bank": "numeric",
    "number_of_people_being_liable_to_provide_maintenance_for": "numeric",
    "log_credit_amount": "numeric",

    # ==========================================
    # ORIGINAL FEATURES - ORDINAL
    # ==========================================

    "installment_rate_in_percentage_of_disposable_income": "ordinal",
    "present_residence_since": "ordinal",

    # ==========================================
    # ORIGINAL FEATURES - CATEGORICAL
    # ==========================================

    "status_of_existing_checking_account": "categorical",
    "credit_history": "categorical",
    "purpose": "categorical",
    "savings_account_or_bounds": "categorical",
    "present_employment_since": "categorical",
    "personal_status_and_sex": "categorical",
    "other_debtors_or_guarantors": "categorical",
    "property": "categorical",
    "other_installment_plans": "categorical",
    "housing": "categorical",
    "job": "categorical",
    "telephone": "categorical",
    "foreign_worker": "categorical",
    "age_group": "categorical",
    "credit_amount_group": "categorical",
    "credit_history_group": "categorical",
    "installment_rate_group": "categorical",
    "personal_status_and_sex_group": "categorical",

    # ==========================================
    # FEATURE ENGINEERING V01 - ORDINAL
    # ==========================================

    "age_group_rank": "ordinal",
    "credit_amount_group_rank": "ordinal",
    "credit_history_group_rank": "ordinal",
    "installment_rate_group_rank": "ordinal",

    # ==========================================
    # FEATURE ENGINEERING V02 - ORDINAL
    # ==========================================

    "savings_account_rank": "ordinal",
    "present_employment_since_rank": "ordinal",
    "personal_status_and_sex_group_rank": "ordinal",
    "property_rank": "ordinal",
    "job_rank": "ordinal",
    "other_debtors_or_guarantors_rank": "ordinal",
    "other_installment_plans_rank": "ordinal",
    "status_of_existing_checking_account_rank": "ordinal",

    # ==========================================
    # FEATURE ENGINEERING - BINARY
    # ==========================================

    "age_gt_50": "binary",
    "is_unknown_or_no_savings": "binary",
    "is_unemployed": "binary",
    "housing_own": "binary",
    "telephone_is_yes": "binary",
    "foreign_worker_is_yes": "binary",
    "purpose_business": "binary",
    "purpose_car_new": "binary",
    "purpose_car_used": "binary",
    "purpose_domestic_appliances": "binary",
    "purpose_education": "binary",
    "purpose_furniture_equipment": "binary",
    "purpose_others": "binary",
    "purpose_radio_television": "binary",
    "purpose_repairs": "binary",
    "purpose_retraining": "binary",
}
