import pandas as pd
import pandera.pandas as pa
import pytest

from src.preprocess import clean
from src.validate import validate_processed, validate_raw


def make_raw() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "customerID": ["A", "B"],
            "gender": ["Male", "Female"],
            "SeniorCitizen": [0, 1],
            "Partner": ["Yes", "No"],
            "Dependents": ["No", "No"],
            "tenure": [12, 0],
            "PhoneService": ["Yes", "No"],
            "InternetService": ["DSL", "No"],
            "Contract": ["Month-to-month", "Two year"],
            "PaperlessBilling": ["Yes", "No"],
            "MonthlyCharges": [50.0, 20.0],
            "TotalCharges": ["600.5", " "],  # blank = new customer
            "Churn": ["Yes", "No"],
        }
    )


def test_valid_raw_passes():
    validate_raw(make_raw())


def test_invalid_churn_value_fails():
    df = make_raw()
    df.loc[0, "Churn"] = "Maybe"
    with pytest.raises(pa.errors.SchemaErrors):
        validate_raw(df)


def test_negative_tenure_fails():
    df = make_raw()
    df.loc[0, "tenure"] = -1
    with pytest.raises(pa.errors.SchemaErrors):
        validate_raw(df)


def test_duplicate_customer_id_fails():
    df = make_raw()
    df.loc[1, "customerID"] = "A"
    with pytest.raises(pa.errors.SchemaErrors):
        validate_raw(df)


def test_missing_column_fails():
    df = make_raw().drop(columns=["Contract"])
    with pytest.raises(pa.errors.SchemaErrors):
        validate_raw(df)


def test_clean_fixes_total_charges_and_target():
    out = clean(make_raw())
    assert out["TotalCharges"].tolist() == [600.5, 0.0]
    assert out["Churn"].tolist() == [1, 0]
    assert "customerID" not in out.columns
    validate_processed(out)
