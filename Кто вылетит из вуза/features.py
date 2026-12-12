"""Схема признаков, доступных к концу первого семестра."""

CATEGORICAL_FEATURES = ["gender", "program"]
BINARY_FEATURES = ["international", "first_generation", "scholarship", "tuition_debt"]
NUMERIC_FEATURES = [
    "age_at_enrollment",
    *BINARY_FEATURES,
    "high_school_gpa",
    "admission_score",
    "attendance_pct",
    "study_hours_week",
    "part_time_job_hours",
    "lms_logins_week",
    "ai_tool_hours_week",
    "stress_index",
    "commute_km",
    "financial_aid_usd_k",
    "sem1_gpa",
    "sem1_credits_passed_pct",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "dropout"
ID = "id"
