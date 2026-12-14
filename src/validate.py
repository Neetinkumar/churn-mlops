"""Data validation rules for the Telco churn dataset.

The pipeline fails loudly if the data breaks these rules, instead of
silently training a bad model.
"""
import pandas as pd
import pandera.pandas as pa

YES_NO = pa.Check.isin(["Yes", "No"])

RAW_SCHEMA = pa.DataFrameSchema(
    {
        "customerID": pa.Column(str, unique=True),
        "gender": pa.Column(str, pa.Check.isin(["Male", "Female"])),
        "SeniorCitizen": pa.Column(int, pa.Check.isin([0, 1])),
        "Partner": pa.Column(str, YES_NO),
        "Dependents": pa.Column(str, YES_NO),
        "tenure": pa.Column(int, pa.Check.ge(0)),
        "PhoneService": pa.Column(str, YES_NO),
        "InternetService": pa.Column(str, pa.Check.isin(["DSL", "Fiber optic", "No"])),
        "Contract": pa.Column(
            str, pa.Check.isin(["Month-to-month", "One year", "Two year"])
        ),
        "PaperlessBilling": pa.Column(str, YES_NO),
        "MonthlyCharges": pa.Column(float, pa.Check.gt(0)),
        # TotalCharges is text in the raw file (blank for brand-new customers),
        # so it is only checked after preprocessing.
        "TotalCharges": pa.Column(str),
        "Churn": pa.Column(str, YES_NO),
    },
    strict=False,  # other columns (MultipleLines, etc.) are allowed
)


def validate_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Validate the raw CSV. Raises pandera.errors.SchemaError(s) on failure."""
    return RAW_SCHEMA.validate(df, lazy=True)  # lazy: report ALL problems at once


PROCESSED_SCHEMA = pa.DataFrameSchema(
    {
        "tenure": pa.Column(int, pa.Check.ge(0)),
        "MonthlyCharges": pa.Column(float, pa.Check.gt(0)),
        "TotalCharges": pa.Column(float, pa.Check.ge(0), nullable=False),
        "Churn": pa.Column(int, pa.Check.isin([0, 1])),
    },
    strict=False,
)


def validate_processed(df: pd.DataFrame) -> pd.DataFrame:
    """Validate the cleaned data before training."""
    if "customerID" in df.columns:
        raise pa.errors.SchemaError(
            PROCESSED_SCHEMA, df, "customerID must be dropped before training"
        )
    return PROCESSED_SCHEMA.validate(df, lazy=True)
