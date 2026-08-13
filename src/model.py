"""Interpretable logistic-regression PD modelling utilities.

The primary estimator is an sklearn pipeline so every imputation, clipping,
scaling and encoding parameter is estimated within the development sample (and
within each cross-validation fold).  Companion functions expose coefficients,
odds ratios, multicollinearity diagnostics and statsmodels inference.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from statsmodels.stats.outliers_influence import variance_inflation_factor

try:  # Supports both ``import src.model`` and notebook-style ``import model``.
    from .preprocessing import build_preprocessor
except ImportError:  # pragma: no cover - exercised when src is placed on sys.path
    from preprocessing import build_preprocessor


def build_logistic_pd_pipeline(
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    *,
    c: float = 1.0,
    penalty: str | None = "l2",
    solver: str = "lbfgs",
    class_weight: str | dict[int, float] | None = None,
    max_iter: int = 2_000,
    random_state: int = 42,
    winsor_limits: tuple[float, float] = (0.01, 0.99),
    scale_numeric: bool = True,
) -> Pipeline:
    """Build an application-time logistic-regression PD pipeline.

    ``class_weight=None`` is intentional: reweighting can improve a fixed
    classification threshold but changes raw probabilities and often harms PD
    calibration.  Class weighting remains available for sensitivity analysis.
    """

    if c <= 0:
        raise ValueError("The inverse regularisation strength c must be positive.")
    preprocessor = build_preprocessor(
        numeric_features,
        categorical_features,
        winsor_limits=winsor_limits,
        scale_numeric=scale_numeric,
        drop_first_category=True,
    )
    classifier_kwargs: dict[str, Any] = {
        "C": c,
        "solver": solver,
        "class_weight": class_weight,
        "max_iter": max_iter,
        "random_state": random_state,
    }
    # Scikit-learn 1.8 deprecated passing the default L2 penalty explicitly.
    # Omitting it preserves the same estimator and keeps the notebook clean on
    # both older and newer supported releases.
    if penalty not in {"l2", None}:
        classifier_kwargs["penalty"] = penalty
    elif penalty is None:
        classifier_kwargs["C"] = np.inf
    classifier = LogisticRegression(**classifier_kwargs)
    return Pipeline([("preprocessor", preprocessor), ("model", classifier)])


def fit_logistic_pd_model(
    X: pd.DataFrame,  # noqa: N803
    y: pd.Series | np.ndarray,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    **model_kwargs: Any,
) -> Pipeline:
    """Build and fit the standard logistic PD pipeline."""

    expected = list(numeric_features) + list(categorical_features)
    missing = [column for column in expected if column not in X.columns]
    if missing:
        raise KeyError(f"Model features are missing from X: {missing}")
    _validate_binary_target(y)
    pipeline = build_logistic_pd_pipeline(
        numeric_features, categorical_features, **model_kwargs
    )
    pipeline.fit(X[expected], y)
    return pipeline


def predict_pd(estimator: Any, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
    """Return the probability assigned to the default class (label 1)."""

    if not hasattr(estimator, "predict_proba"):
        raise TypeError("The estimator must implement predict_proba.")
    probabilities = np.asarray(estimator.predict_proba(X))
    classes = np.asarray(estimator.classes_)
    matches = np.flatnonzero(classes == 1)
    if len(matches) != 1:
        raise ValueError("The fitted estimator does not contain default class 1.")
    return probabilities[:, matches[0]]


def _validate_binary_target(y: pd.Series | np.ndarray) -> None:
    target = pd.Series(y)
    if target.isna().any():
        raise ValueError("The target cannot contain missing values.")
    values = target.unique()
    if len(values) != 2 or not set(values).issubset({0, 1, False, True}):
        raise ValueError("The target must contain both binary classes 0 and 1.")


def _fitted_pipeline_parts(fitted_pipeline: Pipeline) -> tuple[Any, Any]:
    if not isinstance(fitted_pipeline, Pipeline):
        raise TypeError("Expected a fitted sklearn Pipeline.")
    if "preprocessor" not in fitted_pipeline.named_steps or "model" not in fitted_pipeline.named_steps:
        raise KeyError("Pipeline must contain 'preprocessor' and 'model' steps.")
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    classifier = fitted_pipeline.named_steps["model"]
    if not hasattr(classifier, "coef_"):
        raise RuntimeError("The pipeline has not been fitted.")
    return preprocessor, classifier


def transformed_feature_names(fitted_pipeline: Pipeline) -> list[str]:
    """Return readable output names from the fitted ColumnTransformer."""

    preprocessor, _ = _fitted_pipeline_parts(fitted_pipeline)
    names = preprocessor.get_feature_names_out()
    return [
        str(name)
        .replace("numeric__", "")
        .replace("categorical__", "")
        for name in names
    ]


def coefficient_table(
    fitted_pipeline: Pipeline,
    *,
    include_intercept: bool = True,
    sort_by_magnitude: bool = True,
) -> pd.DataFrame:
    """Return logistic coefficients, odds ratios and directional interpretation.

    For scaled numeric variables, an odds ratio is the multiplicative change in
    default odds for a one-standard-deviation increase (after winsorisation).
    For dummy variables it is relative to the omitted reference category.
    """

    _, classifier = _fitted_pipeline_parts(fitted_pipeline)
    if classifier.coef_.shape[0] != 1:
        raise ValueError("Coefficient reporting expects a binary classifier.")
    names = transformed_feature_names(fitted_pipeline)
    coefficients = classifier.coef_[0].astype(float)
    if len(names) != len(coefficients):
        raise RuntimeError("Feature names and coefficient count are inconsistent.")

    table = pd.DataFrame({"feature": names, "coefficient": coefficients})
    if include_intercept:
        intercept = pd.DataFrame(
            {"feature": ["Intercept"], "coefficient": [classifier.intercept_[0]]}
        )
        table = pd.concat([intercept, table], ignore_index=True)
    table["odds_ratio"] = np.exp(table["coefficient"].clip(-700, 700))
    table["odds_change_pct"] = (table["odds_ratio"] - 1.0) * 100.0
    table["risk_direction"] = np.select(
        [table["coefficient"] > 0, table["coefficient"] < 0],
        ["Higher default risk", "Lower default risk"],
        default="Neutral",
    )
    table["absolute_coefficient"] = table["coefficient"].abs()
    if sort_by_magnitude:
        intercept_rows = table[table["feature"] == "Intercept"]
        feature_rows = table[table["feature"] != "Intercept"].sort_values(
            "absolute_coefficient", ascending=False
        )
        table = pd.concat([intercept_rows, feature_rows], ignore_index=True)
    return table


def correlation_matrix(
    data: pd.DataFrame,
    numeric_features: Sequence[str],
    *,
    method: str = "pearson",
) -> pd.DataFrame:
    """Return a numeric correlation matrix after safe coercion."""

    missing = [column for column in numeric_features if column not in data]
    if missing:
        raise KeyError(f"Correlation features are missing: {missing}")
    numeric = data[list(numeric_features)].apply(pd.to_numeric, errors="coerce")
    return numeric.corr(method=method)


def calculate_vif(
    data: pd.DataFrame,
    numeric_features: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Calculate variance inflation factors for continuous predictors.

    Missing values are median-imputed for this diagnostic only.  A constant is
    included in the auxiliary regressions but omitted from the returned table.
    Constant and all-missing predictors are reported separately instead of
    causing a linear-algebra failure.
    """

    if numeric_features is None:
        numeric_features = list(data.select_dtypes(include=np.number).columns)
    missing = [column for column in numeric_features if column not in data]
    if missing:
        raise KeyError(f"VIF features are missing: {missing}")
    if not numeric_features:
        raise ValueError("At least one numeric feature is required for VIF.")

    numeric = data[list(numeric_features)].apply(pd.to_numeric, errors="coerce")
    unusable = [
        column
        for column in numeric
        if numeric[column].notna().sum() == 0 or numeric[column].nunique(dropna=True) <= 1
    ]
    usable = [column for column in numeric if column not in unusable]

    rows: list[dict[str, Any]] = [
        {"feature": column, "vif": np.nan, "diagnostic": "constant_or_all_missing"}
        for column in unusable
    ]
    if usable:
        complete = numeric[usable].fillna(numeric[usable].median())
        design = sm.add_constant(complete.astype(float), has_constant="add")
        values = design.to_numpy()
        design_columns = list(design.columns)
        for column in usable:
            location = design_columns.index(column)
            try:
                vif = float(variance_inflation_factor(values, location))
                diagnostic = (
                    "high_multicollinearity" if np.isfinite(vif) and vif >= 10 else "ok"
                )
            except (np.linalg.LinAlgError, ValueError, ZeroDivisionError):
                vif = np.inf
                diagnostic = "singular_design"
            rows.append({"feature": column, "vif": vif, "diagnostic": diagnostic})

    return pd.DataFrame(rows).sort_values("vif", ascending=False, na_position="last")


def statsmodels_inference_table(
    fitted_pipeline: Pipeline,
    X: pd.DataFrame,  # noqa: N803
    y: pd.Series | np.ndarray,
    *,
    max_iter: int = 200,
) -> pd.DataFrame:
    """Refit an unpenalised statsmodels binomial logit on the design matrix.

    This companion fit supplies standard errors and p-values; it does not replace
    out-of-sample validation.  If the sklearn model uses material L2 shrinkage,
    coefficients will differ because conventional statsmodels inference here is
    unpenalised.
    """

    _validate_binary_target(y)
    preprocessor, _ = _fitted_pipeline_parts(fitted_pipeline)
    transformed = preprocessor.transform(X)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    feature_names = transformed_feature_names(fitted_pipeline)
    design = pd.DataFrame(
        np.asarray(transformed, dtype=float),
        columns=feature_names,
        index=X.index,
    )
    design = sm.add_constant(design, has_constant="add")
    target = pd.Series(np.asarray(y, dtype=float), index=X.index)

    try:
        result = sm.GLM(target, design, family=sm.families.Binomial()).fit(
            maxiter=max_iter
        )
    except (np.linalg.LinAlgError, ValueError) as exc:
        raise RuntimeError(
            "Statsmodels inference failed, usually because of perfect separation "
            "or a rank-deficient transformed design. Review sparse categories."
        ) from exc

    confidence = result.conf_int()
    table = pd.DataFrame(
        {
            "feature": result.params.index,
            "coefficient": result.params.values,
            "std_error": result.bse.values,
            "z_statistic": result.tvalues.values,
            "p_value": result.pvalues.values,
            "conf_int_low": confidence.iloc[:, 0].values,
            "conf_int_high": confidence.iloc[:, 1].values,
        }
    )
    table["odds_ratio"] = np.exp(table["coefficient"].clip(-700, 700))
    table["significant_5pct"] = table["p_value"] < 0.05
    return table.sort_values("p_value", kind="stable").reset_index(drop=True)


def compare_expected_signs(
    coefficients: pd.DataFrame,
    expected_signs: dict[str, int],
) -> pd.DataFrame:
    """Annotate coefficient signs against documented economic expectations.

    ``expected_signs`` maps a feature-name substring to +1 (risk increasing) or
    -1 (risk reducing).  Unexpected signs are review triggers, not automatic
    exclusion rules.
    """

    required = {"feature", "coefficient"}
    if not required.issubset(coefficients.columns):
        raise KeyError(f"Coefficient table must contain {sorted(required)}.")
    if any(sign not in {-1, 1} for sign in expected_signs.values()):
        raise ValueError("Expected signs must be encoded as -1 or +1.")

    table = coefficients.copy()

    def expected(feature: str) -> float:
        matches = [sign for name, sign in expected_signs.items() if name in feature]
        return float(matches[0]) if matches else np.nan

    table["expected_sign"] = table["feature"].astype(str).map(expected)
    actual = np.sign(table["coefficient"])
    table["sign_consistent"] = np.where(
        table["expected_sign"].isna(), pd.NA, actual == table["expected_sign"]
    )
    return table
