"""Hand-checked Charlson cases, including the ICD-9 dotless/padded codes the v1 mapping missed."""

from __future__ import annotations

import pandas as pd
import pytest

from rigor.charlson import charlson_by_key, charlson_scalar, normalize_code


@pytest.mark.parametrize(
    "version,code,expected",
    [
        (9, "4280   ", 1),     # heart failure, padded -- v1 returned 0
        (9, "41071", 1),       # subendocardial MI
        (9, "25040", 2),       # diabetes with renal complications
        (9, "25000", 1),       # uncomplicated diabetes
        (9, "5849", 0),        # acute kidney failure is not in the Quan renal category
        (9, "V5631", 2),       # dialysis encounter, renal V56
        (9, "1985 ", 6),       # metastatic bone cancer
        (9, "042", 6),         # HIV
        (9, "49390", 1),
        (10, "I5023", 1),
        (10, "E1122", 2),
        (10, "C7951", 6),      # secondary bone malignancy -- v1 returned 2
        (10, "N179", 0),
        (10, "N189", 2),
        (10, "K7031", 1),      # K703 is mild liver disease in the Quan ICD-10 algorithm
        (10, "I8501", 3),      # esophageal varices -> severe liver
        (10, "B20", 6),
        (10, "C4400", 0),      # other skin cancer excluded
    ],
)
def test_single_code_scores(version: int, code: str, expected: int) -> None:
    assert charlson_scalar([(version, code)]) == expected


def test_categories_count_once_not_per_code() -> None:
    codes = [(9, "4280"), (9, "42831"), (9, "42833"), (9, "4289")]  # four CHF codes
    assert charlson_scalar(codes) == 1  # v1 summed these to 4


def test_hierarchies() -> None:
    assert charlson_scalar([(10, "C509"), (10, "C7951")]) == 6          # mets over cancer
    assert charlson_scalar([(10, "K7469"), (10, "I8501")]) == 3         # severe over mild liver
    assert charlson_scalar([(10, "E119"), (10, "E1122")]) == 2          # complicated over plain DM


def test_mixed_versions_and_by_key() -> None:
    df = pd.DataFrame({
        "k": [1, 1, 1, 2, 3],
        "icd_version": [9, 10, 10, 9, 10],
        "icd_code": ["4280", "J449", "E119", "V5631", "Z0000"],
    })
    out = charlson_by_key(df, "k")
    assert out.loc[1, "charlson"] == 3   # CHF + COPD + DM uncomplicated
    assert out.loc[2, "charlson"] == 2
    assert out.loc[3, "charlson"] == 0


def test_normalize_code_strips_dots_and_padding() -> None:
    assert normalize_code(" 428.0  ") == "4280"
    assert normalize_code("i50.23") == "I5023"
