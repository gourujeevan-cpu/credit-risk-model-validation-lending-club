"""Preprocessing utilities for the Lending Club probability-of-default model.

The functions in this module deliberately separate *data preparation* from
model fitting.  In particular, outcome variables are derived only from loans
with resolved statuses and post-origination fields are identified explicitly
so that they cannot accidentally enter a model intended for use at approval.
"""

from __future__ import annotations

import gzip
import re
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DEFAULT_STATUSES: tuple[str, ...] = (
    "Charged Off",
    "Default",
    "Does not meet the credit policy. Status:Charged Off",
)

NON_DEFAULT_STATUSES: tuple[str, ...] = (
    "Fully Paid",
    "Does not meet the credit policy. Status:Fully Paid",
)

# These fields are observed, updated, or created after loan origination.  They
# would make a retrospective model look unrealistically powerful.
POST_ORIGINATION_COLUMNS: frozenset[str] = frozenset(
    {
        "collection_recovery_fee",
        "debt_settlement_flag",
        "debt_settlement_flag_date",
        "deferral_term",
        "hardship_amount",
        "hardship_dpd",
        "hardship_end_date",
        "hardship_flag",
        "hardship_last_payment_amount",
        "hardship_length",
        "hardship_loan_status",
        "hardship_payoff_balance_amount",
        "hardship_reason",
        "hardship_start_date",
        "hardship_status",
        "hardship_type",
        "last_credit_pull_d",
        "last_fico_range_high",
        "last_fico_range_low",
        "last_pymnt_amnt",
        "last_pymnt_d",
        "loan_status",
        "next_pymnt_d",
        "orig_projected_additional_accrued_interest",
        "out_prncp",
        "out_prncp_inv",
        "payment_plan_start_date",
        "recoveries",
        "settlement_amount",
        "settlement_date",
        "settlement_percentage",
        "settlement_status",
        "settlement_term",
        "total_pymnt",
        "total_pymnt_inv",
        "total_rec_int",
        "total_rec_late_fee",
        "total_rec_prncp",
    }
)

POST_ORIGINATION_PATTERNS: tuple[str, ...] = (
    r"^hardship_",
    r"^settlement_",
    r"^last_pymnt",
    r"^next_pymnt",
    r"^total_pymnt",
    r"^total_rec_",
    r"^out_prncp",
)

# A compact, economically interpretable application-time specification.  The
# helper ``available_model_features`` safely intersects these with a given file.
BASE_NUMERIC_FEATURES: tuple[str, ...] = (
    "loan_amnt",
    "int_rate",
    "log_annual_inc",
    "dti",
    "fico_average",
    "emp_length_years",
    "term_months",
    "delinq_2yrs",
    "revol_util",
    "open_acc",
    "pub_rec",
)

BASE_CATEGORICAL_FEATURES: tuple[str, ...] = (
    "home_ownership",
    "purpose",
    "grade",
)


def find_lending_club_data_files(
    project_root: str | Path | None = None,
) -> list[Path]:
    """Locate Lending Club source files in reproducible priority order.

    Accepted-loan CSVs beneath ``data/raw`` are preferred. If none is present,
    common single-file names and the documented yearly reference-sample names
    are accepted. Multiple annual extracts are returned together.
    """

    root = (
        Path(project_root).expanduser().resolve()
        if project_root is not None
        else Path(__file__).resolve().parents[1]
    )
    raw_directory = root / "data" / "raw"
    raw_files: list[Path] = []
    if raw_directory.exists():
        csv_files = [
            path
            for path in raw_directory.rglob("*")
            if path.is_file()
            and (
                path.name.lower().endswith(".csv")
                or path.name.lower().endswith(".csv.gz")
            )
        ]
        # Do not concatenate a full accepted-loan extract with a convenience
        # sample merely because both are present locally.
        preferred = [path for path in csv_files if "accepted" in path.name.lower()]
        fallback = [
            path
            for path in csv_files
            if path.name.lower() in {"loan.csv", "loans.csv"}
            or "lc_loan_sample_" in path.name.lower()
        ]
        raw_files = sorted(preferred or fallback, key=lambda path: str(path).lower())
    if raw_files:
        return raw_files

    return []


def _detect_csv_header_row(path: Path, max_lines: int = 10) -> int:
    """Find the header after an optional Lending Club metadata preamble."""

    opener = gzip.open if path.name.lower().endswith(".gz") else open
    with opener(path, mode="rt", encoding="utf-8-sig", errors="replace") as handle:
        for line_number, line in enumerate(handle):
            if line_number >= max_lines:
                break
            normalized = line.lower()
            if "loan_amnt" in normalized and "loan_status" in normalized:
                return line_number
    # Normal CSV files should have their header on row zero.  Let pandas provide
    # a useful parse error later if neither required marker is present.
    return 0


def load_lending_club_data(
    project_root: str | Path | None = None,
    *,
    usecols: Sequence[str] | None = None,
    nrows: int | None = None,
    return_source: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, dict[str, Any]]:
    """Load preferred raw Lending Club extracts.

    Parameters
    ----------
    project_root:
        Repository root.  When omitted, it is inferred from this module.
    usecols:
        Optional columns to load.  Names are matched after snake-case
        normalisation and absent release-specific fields are tolerated.
    nrows:
        Optional total row cap across all source files, useful for quick tests.
    return_source:
        If true, return ``(data, metadata)``.  Metadata is also stored in
        ``data.attrs['source']`` regardless.

    Notes
    -----
    Lending Club downloads sometimes contain a descriptive line before the
    header and a one-cell footer after the data.  Both are handled here.  Badly
    formed physical lines are skipped by pandas; target construction later
    reports the separate, economically important removal of unresolved loans.
    """

    if nrows is not None and nrows <= 0:
        raise ValueError("nrows must be positive when supplied.")
    files = find_lending_club_data_files(project_root)
    if not files:
        root = (
            Path(project_root).expanduser().resolve()
            if project_root is not None
            else Path(__file__).resolve().parents[1]
        )
        raise FileNotFoundError(
            "No Lending Club data found. Add accepted*.csv[.gz], loan[s].csv, "
            f"or LC_Loan_sample_*.csv under {root / 'data' / 'raw'}."
        )

    requested = (
        set(standardize_column_names(usecols)) if usecols is not None else None
    )
    frames: list[pd.DataFrame] = []
    loaded_files: list[Path] = []
    skipped_headers: dict[str, int] = {}
    remaining = nrows
    for path in files:
        if remaining is not None and remaining <= 0:
            break
        header_row = _detect_csv_header_row(path)
        read_options: dict[str, Any] = {
            "skiprows": header_row,
            "nrows": remaining,
            "low_memory": False,
            "on_bad_lines": "skip",
        }
        if requested is not None:
            read_options["usecols"] = (
                lambda column, requested=requested: standardize_column_names([column])[0]
                in requested
            )
        frame = pd.read_csv(path, **read_options)
        frame.columns = standardize_column_names(frame.columns)
        if frame.columns.duplicated().any():
            duplicates = frame.columns[frame.columns.duplicated()].tolist()
            raise ValueError(f"Duplicate columns after normalisation: {duplicates}")

        # Official extracts can end with a descriptive footer.  A valid loan
        # must have a status; if status was not requested, a numeric loan amount
        # is the next safest record marker.
        if "loan_status" in frame:
            frame = frame.loc[frame["loan_status"].notna()].copy()
        elif "loan_amnt" in frame:
            valid_amount = pd.to_numeric(frame["loan_amnt"], errors="coerce").notna()
            frame = frame.loc[valid_amount].copy()
        else:
            frame = frame.dropna(how="all").copy()

        frames.append(frame)
        loaded_files.append(path)
        skipped_headers[str(path)] = header_row
        if remaining is not None:
            remaining -= len(frame)

    if not frames:
        raise ValueError("Source files were found but contained no usable loan rows.")
    data = pd.concat(frames, ignore_index=True, sort=False)
    if nrows is not None:
        data = data.iloc[:nrows].copy()
    # Release-specific optional fields are deliberately tolerated here. The
    # notebook performs a separate explicit check for its truly required fields.

    source_kind = (
        "downloaded_reference_sample"
        if loaded_files
        and all("lc_loan_sample_" in path.name.lower() for path in loaded_files)
        else "user_raw_extract"
    )
    metadata: dict[str, Any] = {
        "source_kind": source_kind,
        "files": [str(path) for path in loaded_files],
        "rows_loaded": len(data),
        "columns_loaded": len(data.columns),
        "header_rows_skipped": skipped_headers,
    }
    data.attrs["source"] = metadata
    return (data, metadata) if return_source else data


def standardize_column_names(columns: Iterable[Any]) -> list[str]:
    """Return lowercase snake-case column names.

    Lending Club releases have appeared with small naming differences.  A
    single naming convention makes the remaining utilities version-agnostic.
    """

    cleaned: list[str] = []
    for column in columns:
        name = re.sub(r"[^0-9a-zA-Z]+", "_", str(column).strip().lower())
        cleaned.append(name.strip("_"))
    return cleaned


def parse_percentage(series: pd.Series) -> pd.Series:
    """Parse values such as ``'13.56%'`` into percentage points (13.56)."""

    text = series.astype("string").str.strip().str.replace("%", "", regex=False)
    return pd.to_numeric(text, errors="coerce")


def parse_employment_length(series: pd.Series) -> pd.Series:
    """Convert Lending Club employment strings to completed years.

    ``'< 1 year'`` is represented as 0 and ``'10+ years'`` is capped at 10.
    Missing, ``'n/a'``, and malformed values remain missing for later imputation.
    """

    text = series.astype("string").str.strip().str.lower()
    years = pd.to_numeric(text.str.extract(r"(\d+)", expand=False), errors="coerce")
    years = years.mask(text.str.contains(r"<\s*1", na=False), 0.0)
    years = years.mask(text.isin({"n/a", "na", "none", ""}), np.nan)
    return years.astype(float)


def parse_term_months(series: pd.Series) -> pd.Series:
    """Convert values such as ``' 36 months'`` to the number of months."""

    return pd.to_numeric(
        series.astype("string").str.extract(r"(\d+)", expand=False),
        errors="coerce",
    )


def _coerce_currency_or_number(series: pd.Series) -> pd.Series:
    """Coerce common comma- or currency-formatted numeric values."""

    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    text = (
        series.astype("string")
        .str.replace(",", "", regex=False)
        .str.replace("$", "", regex=False)
        .str.strip()
    )
    return pd.to_numeric(text, errors="coerce")


def _parse_lending_club_date(series: pd.Series) -> pd.Series:
    """Parse Lending Club month-year dates without assuming one release format."""

    # Lending Club's standard representation is ``Dec-2015``.  Try it first to
    # avoid pandas' element-wise inference warning, then recover any alternative
    # release formats with the general parser.
    parsed = pd.to_datetime(series, format="%b-%Y", errors="coerce")
    missing = parsed.isna() & series.notna()
    if missing.any():
        parsed.loc[missing] = pd.to_datetime(series.loc[missing], errors="coerce")
    return parsed


def engineer_origination_features(data: pd.DataFrame) -> pd.DataFrame:
    """Clean common Lending Club fields and create origination-time features.

    The input is not mutated.  Created fields include average application FICO,
    numeric employment length and term, log income, and credit-history length.
    No repayment-performance information is used.
    """

    frame = data.copy()
    frame.columns = standardize_column_names(frame.columns)

    numeric_columns = (
        "loan_amnt",
        "annual_inc",
        "dti",
        "delinq_2yrs",
        "open_acc",
        "pub_rec",
        "total_acc",
        "fico_range_low",
        "fico_range_high",
    )
    for column in numeric_columns:
        if column in frame:
            frame[column] = _coerce_currency_or_number(frame[column])

    for column in ("int_rate", "revol_util"):
        if column in frame:
            frame[column] = parse_percentage(frame[column])

    if "emp_length" in frame:
        frame["emp_length_years"] = parse_employment_length(frame["emp_length"])

    if "term" in frame:
        frame["term_months"] = parse_term_months(frame["term"])

    if {"fico_range_low", "fico_range_high"}.issubset(frame.columns):
        frame["fico_average"] = frame[["fico_range_low", "fico_range_high"]].mean(
            axis=1
        )
    elif "fico" in frame:
        frame["fico_average"] = _coerce_currency_or_number(frame["fico"])
    elif "fico_score" in frame:
        frame["fico_average"] = _coerce_currency_or_number(frame["fico_score"])

    if "annual_inc" in frame:
        # Log income reduces the leverage of a small number of very high-income
        # applications while retaining the ordering that matters economically.
        frame["log_annual_inc"] = np.log1p(frame["annual_inc"].clip(lower=0))

    if "issue_d" in frame:
        frame["issue_d"] = _parse_lending_club_date(frame["issue_d"])

    if "earliest_cr_line" in frame:
        frame["earliest_cr_line"] = _parse_lending_club_date(frame["earliest_cr_line"])
        if "issue_d" in frame:
            age_days = (frame["issue_d"] - frame["earliest_cr_line"]).dt.days
            frame["credit_history_years"] = (age_days / 365.25).clip(lower=0)

    for column in ("home_ownership", "purpose", "grade"):
        if column in frame:
            frame[column] = frame[column].astype("string").str.strip().str.upper()

    return frame


def construct_default_target(
    data: pd.DataFrame,
    *,
    status_col: str = "loan_status",
    target_col: str = "default",
    default_statuses: Sequence[str] = DEFAULT_STATUSES,
    non_default_statuses: Sequence[str] = NON_DEFAULT_STATUSES,
    drop_unresolved: bool = True,
) -> pd.DataFrame:
    """Construct a binary realised-default target from loan status.

    By default only terminal outcomes are retained: charged-off/default loans
    map to 1 and fully-paid loans map to 0.  Current, grace-period and late loans
    are censored rather than assumed to be non-default.  Callers may provide an
    expanded bad-status definition if their modelling policy treats severe
    delinquency as default.
    """

    if status_col not in data:
        raise KeyError(f"Required status column {status_col!r} is not present.")

    frame = data.copy()

    def normalize(values: Sequence[str]) -> set[str]:
        return {re.sub(r"\s+", " ", str(value).strip().lower()) for value in values}

    status = (
        frame[status_col]
        .astype("string")
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
    )
    bad = normalize(default_statuses)
    good = normalize(non_default_statuses)
    overlap = bad.intersection(good)
    if overlap:
        raise ValueError(f"Status definitions overlap: {sorted(overlap)}")

    resolved = status.isin(bad | good)
    target = pd.Series(pd.NA, index=frame.index, dtype="Int8", name=target_col)
    target.loc[status.isin(bad)] = 1
    target.loc[status.isin(good)] = 0
    frame[target_col] = target

    if drop_unresolved:
        frame = frame.loc[resolved].copy()
        frame[target_col] = frame[target_col].astype("int8")
    return frame


def identify_leakage_columns(
    columns: Iterable[str], additional_columns: Iterable[str] | None = None
) -> list[str]:
    """Identify known post-origination columns in ``columns``."""

    additional = {
        str(column).strip().lower() for column in (additional_columns or ())
    }
    leakage = set(POST_ORIGINATION_COLUMNS) | additional
    patterns = tuple(re.compile(pattern) for pattern in POST_ORIGINATION_PATTERNS)
    matches: list[str] = []
    for original in columns:
        column = str(original).strip().lower()
        if column in leakage or any(pattern.search(column) for pattern in patterns):
            matches.append(original)
    return matches


def drop_leakage_columns(
    data: pd.DataFrame,
    *,
    preserve: Iterable[str] = ("default", "issue_d"),
    additional_columns: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Drop post-origination fields and return both the frame and audit list."""

    preserved = set(preserve)
    candidates = identify_leakage_columns(data.columns, additional_columns)
    removed = [column for column in candidates if column not in preserved]
    return data.drop(columns=removed, errors="ignore").copy(), removed


def prepare_lending_club_data(
    raw_data: pd.DataFrame,
    *,
    status_col: str = "loan_status",
    target_col: str = "default",
    drop_unresolved: bool = True,
    remove_leakage: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run the standard feature, target, and leakage workflow.

    Returns
    -------
    prepared_data, audit_report
        The report records row attrition, the realised default rate, and every
        excluded post-origination field for model-governance documentation.
    """

    prepared = engineer_origination_features(raw_data)
    normalized_status = standardize_column_names([status_col])[0]
    rows_before = len(prepared)
    prepared = construct_default_target(
        prepared,
        status_col=normalized_status,
        target_col=target_col,
        drop_unresolved=drop_unresolved,
    )
    rows_resolved = int(prepared[target_col].notna().sum())

    removed: list[str] = []
    if remove_leakage:
        prepared, removed = drop_leakage_columns(
            prepared, preserve=(target_col, "issue_d")
        )

    report: dict[str, Any] = {
        "rows_input": rows_before,
        "rows_output": len(prepared),
        "rows_resolved": rows_resolved,
        "rows_excluded_unresolved": rows_before - rows_resolved,
        "default_rate": (
            float(prepared[target_col].mean()) if rows_resolved else np.nan
        ),
        "leakage_columns_removed": removed,
    }
    return prepared, report


def available_model_features(
    data: pd.DataFrame,
    *,
    numeric_candidates: Sequence[str] = BASE_NUMERIC_FEATURES,
    categorical_candidates: Sequence[str] = BASE_CATEGORICAL_FEATURES,
) -> tuple[list[str], list[str]]:
    """Return the recommended model columns that exist in ``data``."""

    numeric = [column for column in numeric_candidates if column in data.columns]
    categorical = [
        column for column in categorical_candidates if column in data.columns
    ]
    if not numeric and not categorical:
        raise ValueError("None of the requested model features are present.")
    return numeric, categorical


class QuantileWinsorizer(BaseEstimator, TransformerMixin):
    """Clip each numeric feature to quantiles estimated on training data only."""

    def __init__(self, lower_quantile: float = 0.01, upper_quantile: float = 0.99):
        self.lower_quantile = lower_quantile
        self.upper_quantile = upper_quantile

    def fit(self, X: Any, y: Any = None) -> "QuantileWinsorizer":  # noqa: N803
        del y
        if not 0 <= self.lower_quantile < self.upper_quantile <= 1:
            raise ValueError("Quantiles must satisfy 0 <= lower < upper <= 1.")
        values = np.asarray(X, dtype=float)
        if values.ndim != 2:
            raise ValueError("QuantileWinsorizer expects a two-dimensional matrix.")
        self.n_features_in_ = values.shape[1]
        self.lower_bounds_ = np.nanquantile(values, self.lower_quantile, axis=0)
        self.upper_bounds_ = np.nanquantile(values, self.upper_quantile, axis=0)
        return self

    def transform(self, X: Any) -> np.ndarray:  # noqa: N803
        if not hasattr(self, "lower_bounds_"):
            raise RuntimeError("QuantileWinsorizer must be fitted before transform.")
        values = np.asarray(X, dtype=float)
        if values.ndim != 2 or values.shape[1] != self.n_features_in_:
            raise ValueError("Input feature count differs from fitted data.")
        return np.clip(values, self.lower_bounds_, self.upper_bounds_)

    def get_feature_names_out(
        self, input_features: Sequence[str] | None = None
    ) -> np.ndarray:
        if input_features is None:
            input_features = [f"x{i}" for i in range(self.n_features_in_)]
        return np.asarray(input_features, dtype=object)


def build_preprocessor(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    *,
    winsor_limits: tuple[float, float] = (0.01, 0.99),
    scale_numeric: bool = True,
    drop_first_category: bool = True,
) -> ColumnTransformer:
    """Build a leakage-safe sklearn preprocessing transformer.

    Medians, clipping bounds, scaling parameters, category modes and encoding
    levels are all learned inside the pipeline from each training fold.
    """

    if not numeric_features and not categorical_features:
        raise ValueError("At least one numeric or categorical feature is required.")

    numeric_steps: list[tuple[str, Any]] = [
        ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
        (
            "winsorizer",
            QuantileWinsorizer(
                lower_quantile=winsor_limits[0], upper_quantile=winsor_limits[1]
            ),
        ),
    ]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    transformers: list[tuple[str, Any, Sequence[str]]] = []
    if numeric_features:
        transformers.append(("numeric", Pipeline(numeric_steps), list(numeric_features)))
    if categorical_features:
        categorical_pipeline = Pipeline(
            [
                (
                    "imputer",
                    SimpleImputer(
                        strategy="most_frequent", keep_empty_features=True
                    ),
                ),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        drop="first" if drop_first_category else None,
                        sparse_output=False,
                    ),
                ),
            ]
        )
        transformers.append(
            ("categorical", categorical_pipeline, list(categorical_features))
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )


def temporal_train_validation_test_split(
    data: pd.DataFrame,
    *,
    date_col: str = "issue_d",
    train_fraction: float = 0.60,
    validation_fraction: float = 0.20,
    group_by_period: str | None = "M",
) -> dict[str, pd.DataFrame]:
    """Create chronological development, validation, and test samples.

    With the default monthly grouping, loans originated in the same calendar
    month always remain in one sample.  This is preferable to a random split for
    detecting temporal deterioration and macroeconomic sensitivity.
    """

    if date_col not in data:
        raise KeyError(f"Required date column {date_col!r} is not present.")
    if not 0 < train_fraction < 1 or not 0 < validation_fraction < 1:
        raise ValueError("Split fractions must be strictly between zero and one.")
    if train_fraction + validation_fraction >= 1:
        raise ValueError("Train and validation fractions must sum to less than one.")

    frame = data.copy()
    frame[date_col] = pd.to_datetime(frame[date_col], errors="coerce")
    if frame[date_col].isna().any():
        raise ValueError("Temporal splitting requires non-missing, parseable dates.")
    frame = frame.sort_values(date_col, kind="stable")

    if group_by_period is None:
        n_rows = len(frame)
        train_end = int(np.floor(n_rows * train_fraction))
        validation_end = int(
            np.floor(n_rows * (train_fraction + validation_fraction))
        )
        splits = {
            "development": frame.iloc[:train_end].copy(),
            "validation": frame.iloc[train_end:validation_end].copy(),
            "test": frame.iloc[validation_end:].copy(),
        }
    else:
        periods = frame[date_col].dt.to_period(group_by_period)
        unique_periods = periods.drop_duplicates().sort_values().tolist()
        if len(unique_periods) < 3:
            raise ValueError("At least three distinct time periods are required.")
        train_periods = max(1, int(np.floor(len(unique_periods) * train_fraction)))
        validation_end = max(
            train_periods + 1,
            int(
                np.floor(
                    len(unique_periods) * (train_fraction + validation_fraction)
                )
            ),
        )
        validation_end = min(validation_end, len(unique_periods) - 1)
        development_periods = set(unique_periods[:train_periods])
        holdout_periods = set(unique_periods[train_periods:validation_end])
        splits = {
            "development": frame.loc[periods.isin(development_periods)].copy(),
            "validation": frame.loc[periods.isin(holdout_periods)].copy(),
            "test": frame.loc[periods.isin(unique_periods[validation_end:])].copy(),
        }

    if any(sample.empty for sample in splits.values()):
        raise ValueError("The requested fractions produced an empty sample.")
    return splits
