"""Charlson Comorbidity Index from ICD-9-CM / ICD-10 codes (Quan et al. 2005 coding algorithms).

MIMIC-IV stores codes without decimal points and, for ICD-9, space-padded (``'4280   '``).
Matching is therefore done on stripped, dotless, upper-case prefixes. Each category is counted once
per patient (never once per code), and the usual hierarchies apply: metastatic over any cancer,
severe over mild liver disease, and complicated over uncomplicated diabetes. Weights are the
original Charlson weights.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd

CATEGORIES: tuple[str, ...] = (
    "mi", "chf", "pvd", "cvd", "dementia", "copd", "rheum", "pud", "mild_liver",
    "dm_uncomp", "dm_comp", "hemi", "renal", "cancer", "severe_liver", "mets", "aids",
)

WEIGHTS: dict[str, int] = {
    "mi": 1, "chf": 1, "pvd": 1, "cvd": 1, "dementia": 1, "copd": 1, "rheum": 1, "pud": 1,
    "mild_liver": 1, "dm_uncomp": 1, "dm_comp": 2, "hemi": 2, "renal": 2, "cancer": 2,
    "severe_liver": 3, "mets": 6, "aids": 6,
}


def _span(prefix: str, lo: int, hi: int, width: int = 2) -> list[str]:
    """Prefixes ``prefix+lo`` ... ``prefix+hi`` (zero-padded to ``width``)."""
    return [f"{prefix}{i:0{width}d}" for i in range(lo, hi + 1)]


def _nums(lo: int, hi: int) -> list[str]:
    return [str(i) for i in range(lo, hi + 1)]


# Prefixes are dotless. A code matches a category when it starts with any listed prefix.
ICD9: dict[str, list[str]] = {
    "mi": ["410", "412"],
    "chf": ["39891", "40201", "40211", "40291", "40401", "40403", "40411", "40413", "40491",
            "40493", "4254", "4255", "4256", "4257", "4258", "4259", "428"],
    "pvd": ["0930", "4373", "440", "441", "4431", "4432", "4433", "4434", "4435", "4436",
            "4437", "4438", "4439", "4471", "5571", "5579", "V434"],
    "cvd": ["36234"] + _nums(430, 438),
    "dementia": ["290", "2941", "3312"],
    "copd": ["4168", "4169"] + _nums(490, 505) + ["5064", "5081", "5088"],
    "rheum": ["4465", "7100", "7101", "7102", "7103", "7104", "7140", "7141", "7142", "7148", "725"],
    "pud": ["531", "532", "533", "534"],
    "mild_liver": ["07022", "07023", "07032", "07033", "07044", "07054", "0706", "0709", "570",
                   "571", "5733", "5734", "5738", "5739", "V427"],
    "dm_uncomp": ["2500", "2501", "2502", "2503", "2508", "2509"],
    "dm_comp": ["2504", "2505", "2506", "2507"],
    "hemi": ["3341", "342", "343", "3440", "3441", "3442", "3443", "3444", "3445", "3446", "3449"],
    "renal": ["40301", "40311", "40391", "40402", "40403", "40412", "40413", "40492", "40493",
              "582", "5830", "5831", "5832", "5833", "5834", "5835", "5836", "5837", "585", "586",
              "5880", "V420", "V451", "V56"],
    "cancer": _nums(140, 172) + _nums(174, 195) + _nums(200, 208) + ["2386"],
    "severe_liver": ["4560", "4561", "4562", "5722", "5723", "5724", "5725", "5726", "5727", "5728"],
    "mets": _nums(196, 199),
    "aids": ["042", "043", "044"],
}

ICD10: dict[str, list[str]] = {
    "mi": ["I21", "I22", "I252"],
    "chf": ["I099", "I110", "I130", "I132", "I255", "I420", "I425", "I426", "I427", "I428",
            "I429", "I43", "I50", "P290"],
    "pvd": ["I70", "I71", "I731", "I738", "I739", "I771", "I790", "I792", "K551", "K558",
            "K559", "Z958", "Z959"],
    "cvd": ["G45", "G46", "H340"] + _span("I", 60, 69),
    "dementia": ["F00", "F01", "F02", "F03", "F051", "G30", "G311"],
    "copd": ["I278", "I279"] + _span("J", 40, 47) + _span("J", 60, 67) + ["J684", "J701", "J703"],
    "rheum": ["M05", "M06", "M315", "M32", "M33", "M34", "M351", "M353", "M360"],
    "pud": ["K25", "K26", "K27", "K28"],
    "mild_liver": ["B18", "K700", "K701", "K702", "K703", "K709", "K713", "K714", "K715", "K717",
                   "K73", "K74", "K760", "K762", "K763", "K764", "K768", "K769", "Z944"],
    "dm_uncomp": [f"E{d}{s}" for d in (10, 11, 12, 13, 14) for s in (0, 1, 6, 8, 9)],
    "dm_comp": [f"E{d}{s}" for d in (10, 11, 12, 13, 14) for s in (2, 3, 4, 5, 7)],
    "hemi": ["G041", "G114", "G801", "G802", "G81", "G82", "G830", "G831", "G832", "G833",
             "G834", "G839"],
    "renal": ["I120", "I131", "N032", "N033", "N034", "N035", "N036", "N037", "N052", "N053",
              "N054", "N055", "N056", "N057", "N18", "N19", "N250", "Z490", "Z491", "Z492",
              "Z940", "Z992"],
    "cancer": (_span("C", 0, 26) + _span("C", 30, 34) + _span("C", 37, 41) + ["C43"]
               + _span("C", 45, 58) + _span("C", 60, 76) + _span("C", 81, 85) + ["C88"]
               + _span("C", 90, 97)),
    "severe_liver": ["I850", "I859", "I864", "I982", "K704", "K711", "K721", "K729", "K765",
                     "K766", "K767"],
    "mets": ["C77", "C78", "C79", "C80"],
    "aids": ["B20", "B21", "B22", "B24"],
}


def _invert(mapping: dict[str, list[str]]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for cat, prefixes in mapping.items():
        idx = CATEGORIES.index(cat)
        for p in prefixes:
            out.setdefault(p, []).append(idx)
    return out


_P9 = _invert(ICD9)
_P10 = _invert(ICD10)
_MAXLEN = 7


def normalize_code(code: str) -> str:
    """Strip whitespace and decimal points; upper-case."""
    return str(code).strip().replace(".", "").upper()


def code_categories(icd_version: int, code: str) -> np.ndarray:
    """Boolean vector over ``CATEGORIES`` for one ICD code (before hierarchies)."""
    table = _P9 if int(icd_version) == 9 else _P10
    c = normalize_code(code)
    hit = np.zeros(len(CATEGORIES), dtype=bool)
    for k in range(3, min(len(c), _MAXLEN) + 1):
        for idx in table.get(c[:k], ()):
            hit[idx] = True
    return hit


def apply_hierarchy(flags: np.ndarray) -> np.ndarray:
    """Zero the milder category when its more severe form is present (columns = CATEGORIES)."""
    f = flags.copy()
    ix = {c: i for i, c in enumerate(CATEGORIES)}
    f[f[:, ix["severe_liver"]], ix["mild_liver"]] = False
    f[f[:, ix["dm_comp"]], ix["dm_uncomp"]] = False
    f[f[:, ix["mets"]], ix["cancer"]] = False
    return f


def score_from_flags(flags: np.ndarray) -> np.ndarray:
    """Weighted Charlson score from hierarchy-resolved category flags."""
    w = np.array([WEIGHTS[c] for c in CATEGORIES])
    return apply_hierarchy(flags).astype(int) @ w


def charlson_by_key(
    codes: pd.DataFrame, key: str, version_col: str = "icd_version", code_col: str = "icd_code"
) -> pd.DataFrame:
    """Charlson score and category flags per ``key`` (each category counted once per key).

    ``codes`` has one row per (key, ICD code). Returns a frame indexed by ``key`` with columns
    ``charlson`` plus one boolean column per category.
    """
    distinct = codes[[version_col, code_col]].drop_duplicates()
    lookup = {
        (int(v), c): code_categories(v, c)
        for v, c in zip(distinct[version_col], distinct[code_col])
    }
    mat = np.vstack([lookup[(int(v), c)] for v, c in zip(codes[version_col], codes[code_col])]) \
        if len(codes) else np.zeros((0, len(CATEGORIES)), dtype=bool)
    flags = pd.DataFrame(mat, columns=list(CATEGORIES))
    flags[key] = codes[key].to_numpy()
    agg = flags.groupby(key, sort=False).max()
    resolved = apply_hierarchy(agg[list(CATEGORIES)].to_numpy())
    out = pd.DataFrame(resolved, index=agg.index, columns=list(CATEGORIES))
    out["charlson"] = score_from_flags(agg[list(CATEGORIES)].to_numpy())
    return out


def charlson_scalar(codes: Iterable[tuple[int, str]]) -> int:
    """Charlson score for one patient's list of (icd_version, icd_code)."""
    codes = list(codes)
    if not codes:
        return 0
    flags = np.vstack([code_categories(v, c) for v, c in codes]).any(axis=0, keepdims=True)
    return int(score_from_flags(flags)[0])
