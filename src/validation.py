"""Validation and scorecard utilities for a binary probability-of-default model."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    auc,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold


def _validated_arrays(
    y_true: Sequence[int] | pd.Series,
    predicted_pd: Sequence[float] | pd.Series,
) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(y_true)
    probability = np.asarray(predicted_pd, dtype=float)
    if y.ndim != 1 or probability.ndim != 1 or len(y) != len(probability):
        raise ValueError("y_true and predicted_pd must be equally sized 1-D arrays.")
    if len(y) == 0:
        raise ValueError("Validation arrays cannot be empty.")
    if pd.isna(y).any() or np.isnan(probability).any():
        raise ValueError("Validation arrays cannot contain missing values.")
    if not set(np.unique(y)).issubset({0, 1, False, True}):
        raise ValueError("y_true must be binary with values 0 and 1.")
    if not np.all(np.isfinite(probability)) or np.any(
        (probability < 0) | (probability > 1)
    ):
        raise ValueError("Predicted PD values must be finite and within [0, 1].")
    return y.astype(int), probability


def discrimination_metrics(
    y_true: Sequence[int] | pd.Series,
    predicted_pd: Sequence[float] | pd.Series,
) -> dict[str, float]:
    """Calculate ROC AUC, Gini and the Kolmogorov-Smirnov separation statistic."""

    y, probability = _validated_arrays(y_true, predicted_pd)
    if len(np.unique(y)) < 2:
        raise ValueError("Discrimination metrics require both target classes.")
    roc_auc = float(roc_auc_score(y, probability))
    fpr, tpr, _ = roc_curve(y, probability)
    return {
        "auc": roc_auc,
        "gini": 2.0 * roc_auc - 1.0,
        "ks": float(np.max(tpr - fpr)),
    }


def classification_metrics(
    y_true: Sequence[int] | pd.Series,
    predicted_pd: Sequence[float] | pd.Series,
    *,
    threshold: float = 0.50,
) -> dict[str, float]:
    """Calculate threshold-dependent classification metrics.

    The threshold should be tied to a business loss function; 0.50 is supplied
    only as a transparent baseline and is rarely the optimal underwriting cut.
    """

    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be within [0, 1].")
    y, probability = _validated_arrays(y_true, predicted_pd)
    prediction = (probability >= threshold).astype(int)
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, prediction)),
        "precision": float(precision_score(y, prediction, zero_division=0)),
        "recall": float(recall_score(y, prediction, zero_division=0)),
        "f1": float(f1_score(y, prediction, zero_division=0)),
    }


def confusion_matrix_table(
    y_true: Sequence[int] | pd.Series,
    predicted_pd: Sequence[float] | pd.Series,
    *,
    threshold: float = 0.50,
) -> pd.DataFrame:
    """Return a labelled 2x2 confusion matrix."""

    y, probability = _validated_arrays(y_true, predicted_pd)
    prediction = (probability >= threshold).astype(int)
    matrix = confusion_matrix(y, prediction, labels=[0, 1])
    return pd.DataFrame(
        matrix,
        index=pd.Index(["Actual non-default", "Actual default"], name="actual"),
        columns=pd.Index(
            ["Predicted non-default", "Predicted default"], name="predicted"
        ),
    )


def select_youden_threshold(
    y_true: Sequence[int] | pd.Series,
    predicted_pd: Sequence[float] | pd.Series,
) -> dict[str, float]:
    """Return the ROC threshold maximising Youden's J (TPR - FPR)."""

    y, probability = _validated_arrays(y_true, predicted_pd)
    if len(np.unique(y)) < 2:
        raise ValueError("Threshold selection requires both target classes.")
    fpr, tpr, thresholds = roc_curve(y, probability)
    finite = np.isfinite(thresholds)
    index_within_finite = int(np.argmax((tpr - fpr)[finite]))
    index = np.flatnonzero(finite)[index_within_finite]
    return {
        "threshold": float(thresholds[index]),
        "youden_j": float(tpr[index] - fpr[index]),
        "true_positive_rate": float(tpr[index]),
        "false_positive_rate": float(fpr[index]),
    }


def calibration_table(
    y_true: Sequence[int] | pd.Series,
    predicted_pd: Sequence[float] | pd.Series,
    *,
    n_bins: int = 10,
) -> pd.DataFrame:
    """Aggregate predicted and realised default rates into equal-count PD bands."""

    if n_bins < 2:
        raise ValueError("n_bins must be at least 2.")
    y, probability = _validated_arrays(y_true, predicted_pd)
    effective_bins = min(n_bins, len(y))
    # Rank first so tied PDs do not collapse deciles.  The min/max columns make
    # any tied boundaries visible in the validation output.
    ranks = pd.Series(probability).rank(method="first")
    band = pd.qcut(ranks, q=effective_bins, labels=False) + 1
    frame = pd.DataFrame(
        {"actual_default": y, "predicted_pd": probability, "pd_band": band}
    )
    table = (
        frame.groupby("pd_band", observed=True)
        .agg(
            observations=("actual_default", "size"),
            defaults=("actual_default", "sum"),
            mean_predicted_pd=("predicted_pd", "mean"),
            observed_default_rate=("actual_default", "mean"),
            minimum_pd=("predicted_pd", "min"),
            maximum_pd=("predicted_pd", "max"),
        )
        .reset_index()
    )
    table["population_share"] = table["observations"] / table["observations"].sum()
    table["calibration_gap"] = (
        table["observed_default_rate"] - table["mean_predicted_pd"]
    )
    return table


def hosmer_lemeshow_test(
    y_true: Sequence[int] | pd.Series,
    predicted_pd: Sequence[float] | pd.Series,
    *,
    n_bins: int = 10,
) -> dict[str, float]:
    """Calculate the grouped Hosmer-Lemeshow calibration diagnostic.

    With large datasets even immaterial deviations can be statistically
    significant, so this test should be read alongside calibration plots,
    absolute calibration error and the Brier score.
    """

    table = calibration_table(y_true, predicted_pd, n_bins=n_bins)
    expected_defaults = table["observations"] * table["mean_predicted_pd"]
    variance = (
        table["observations"]
        * table["mean_predicted_pd"]
        * (1.0 - table["mean_predicted_pd"])
    ).clip(lower=1e-12)
    statistic = float(
        np.sum((table["defaults"] - expected_defaults) ** 2 / variance)
    )
    degrees_of_freedom = max(len(table) - 2, 1)
    return {
        "hl_statistic": statistic,
        "hl_degrees_of_freedom": float(degrees_of_freedom),
        "hl_p_value": float(chi2.sf(statistic, degrees_of_freedom)),
    }


def calibration_metrics(
    y_true: Sequence[int] | pd.Series,
    predicted_pd: Sequence[float] | pd.Series,
    *,
    n_bins: int = 10,
) -> dict[str, float]:
    """Return Brier score, calibration-in-the-large, slope and grouped error."""

    y, probability = _validated_arrays(y_true, predicted_pd)
    table = calibration_table(y, probability, n_bins=n_bins)
    expected_calibration_error = float(
        np.sum(table["population_share"] * table["calibration_gap"].abs())
    )
    maximum_calibration_error = float(table["calibration_gap"].abs().max())

    epsilon = np.finfo(float).eps
    clipped = np.clip(probability, epsilon, 1.0 - epsilon)
    log_odds = np.log(clipped / (1.0 - clipped))
    calibration_design = sm.add_constant(log_odds, has_constant="add")
    try:
        fit = sm.GLM(y, calibration_design, family=sm.families.Binomial()).fit()
        intercept, slope = (float(value) for value in fit.params)
    except (np.linalg.LinAlgError, ValueError, RuntimeError):
        intercept, slope = np.nan, np.nan

    metrics = {
        "brier_score": float(brier_score_loss(y, probability)),
        "mean_predicted_pd": float(np.mean(probability)),
        "observed_default_rate": float(np.mean(y)),
        "calibration_in_the_large": intercept,
        "calibration_slope": slope,
        "expected_calibration_error": expected_calibration_error,
        "maximum_calibration_error": maximum_calibration_error,
    }
    metrics.update(hosmer_lemeshow_test(y, probability, n_bins=n_bins))
    return metrics


def evaluate_predictions(
    y_true: Sequence[int] | pd.Series,
    predicted_pd: Sequence[float] | pd.Series,
    *,
    threshold: float = 0.50,
    n_calibration_bins: int = 10,
) -> dict[str, float]:
    """Return one combined discrimination, calibration and classification record."""

    y, probability = _validated_arrays(y_true, predicted_pd)
    result: dict[str, float] = {
        "observations": int(len(y)),
        "defaults": int(np.sum(y)),
        "default_rate": float(np.mean(y)),
    }
    result.update(discrimination_metrics(y, probability))
    result.update(classification_metrics(y, probability, threshold=threshold))
    result.update(calibration_metrics(y, probability, n_bins=n_calibration_bins))
    return result


def evaluate_model_samples(
    estimator: Any,
    samples: Mapping[str, tuple[pd.DataFrame, Sequence[int] | pd.Series]],
    *,
    threshold: float = 0.50,
    n_calibration_bins: int = 10,
) -> pd.DataFrame:
    """Evaluate one fitted estimator on development, validation and test samples."""

    records: list[dict[str, Any]] = []
    for sample_name, (X, y) in samples.items():  # noqa: N806
        probabilities = _positive_class_probability(estimator, X)
        record: dict[str, Any] = {"sample": sample_name}
        record.update(
            evaluate_predictions(
                y,
                probabilities,
                threshold=threshold,
                n_calibration_bins=n_calibration_bins,
            )
        )
        records.append(record)
    return pd.DataFrame(records).set_index("sample")


def _positive_class_probability(estimator: Any, X: pd.DataFrame) -> np.ndarray:  # noqa: N803
    probabilities = np.asarray(estimator.predict_proba(X))
    classes = np.asarray(estimator.classes_)
    locations = np.flatnonzero(classes == 1)
    if len(locations) != 1:
        raise ValueError("Estimator must contain default class 1.")
    return probabilities[:, locations[0]]


def stratified_auc_cross_validation(
    estimator: Any,
    X: pd.DataFrame,  # noqa: N803
    y: pd.Series | np.ndarray,
    *,
    n_splits: int = 5,
    shuffle: bool = True,
    random_state: int = 42,
) -> pd.DataFrame:
    """Run stratified k-fold validation and return every fold's AUC and Gini."""

    target = pd.Series(y, index=X.index)
    class_counts = target.value_counts()
    if len(class_counts) != 2:
        raise ValueError("Cross-validation requires both target classes.")
    if n_splits < 2 or n_splits > int(class_counts.min()):
        raise ValueError("n_splits must be between 2 and the minority-class count.")
    splitter = StratifiedKFold(
        n_splits=n_splits,
        shuffle=shuffle,
        random_state=random_state if shuffle else None,
    )

    records: list[dict[str, float]] = []
    for fold, (train_index, validation_index) in enumerate(
        splitter.split(X, target), start=1
    ):
        fold_model = clone(estimator)
        X_train = X.iloc[train_index]  # noqa: N806
        X_validation = X.iloc[validation_index]  # noqa: N806
        y_train = target.iloc[train_index]
        y_validation = target.iloc[validation_index]
        fold_model.fit(X_train, y_train)
        probability = _positive_class_probability(fold_model, X_validation)
        fold_auc = float(roc_auc_score(y_validation, probability))
        records.append(
            {
                "fold": float(fold),
                "train_observations": int(len(train_index)),
                "validation_observations": int(len(validation_index)),
                "validation_default_rate": float(y_validation.mean()),
                "auc": fold_auc,
                "gini": 2.0 * fold_auc - 1.0,
            }
        )
    return pd.DataFrame(records).set_index("fold")


def cross_validation_summary(fold_scores: pd.DataFrame) -> dict[str, float]:
    """Summarise a fold-level table returned by stratified AUC validation."""

    if "auc" not in fold_scores:
        raise KeyError("fold_scores must contain an 'auc' column.")
    scores = pd.to_numeric(fold_scores["auc"], errors="coerce").dropna()
    if scores.empty:
        raise ValueError("No valid fold AUC values are available.")
    return {
        "cv_mean_auc": float(scores.mean()),
        "cv_std_auc": float(scores.std(ddof=1)) if len(scores) > 1 else 0.0,
        "cv_min_auc": float(scores.min()),
        "cv_max_auc": float(scores.max()),
        "cv_mean_gini": float(2.0 * scores.mean() - 1.0),
    }


def psi_interpretation(psi: float) -> str:
    """Map PSI to standard monitoring thresholds."""

    if pd.isna(psi):
        return "Not available"
    if psi < 0.10:
        return "Stable"
    if psi <= 0.25:
        return "Moderate shift"
    return "Potentially significant shift"


def _normalised_proportions(counts: np.ndarray, epsilon: float) -> np.ndarray:
    proportions = counts.astype(float) / max(float(np.sum(counts)), 1.0)
    proportions = np.maximum(proportions, epsilon)
    return proportions / proportions.sum()


def population_stability_index(
    expected: Sequence[float] | pd.Series,
    actual: Sequence[float] | pd.Series,
    *,
    n_bins: int = 10,
    epsilon: float = 1e-6,
) -> tuple[float, pd.DataFrame]:
    """Calculate PSI for a continuous feature or model score.

    Quantile breakpoints are learned solely from the expected/development
    distribution.  Missing observations are monitored in a separate bucket.
    """

    if n_bins < 2:
        raise ValueError("n_bins must be at least 2.")
    if not 0 < epsilon < 0.1:
        raise ValueError("epsilon must be positive and small.")
    expected_series = pd.to_numeric(pd.Series(expected), errors="coerce")
    actual_series = pd.to_numeric(pd.Series(actual), errors="coerce")
    expected_nonmissing = expected_series.dropna().to_numpy(dtype=float)
    actual_nonmissing = actual_series.dropna().to_numpy(dtype=float)
    if len(expected_nonmissing) == 0 or len(actual_nonmissing) == 0:
        raise ValueError("Both samples need at least one non-missing numeric value.")

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    inner_edges = np.unique(np.quantile(expected_nonmissing, quantiles))[1:-1]
    edges = np.concatenate(([-np.inf], inner_edges, [np.inf]))
    expected_counts, _ = np.histogram(expected_nonmissing, bins=edges)
    actual_counts, _ = np.histogram(actual_nonmissing, bins=edges)
    expected_counts = np.append(expected_counts, expected_series.isna().sum())
    actual_counts = np.append(actual_counts, actual_series.isna().sum())

    expected_pct = _normalised_proportions(expected_counts, epsilon)
    actual_pct = _normalised_proportions(actual_counts, epsilon)
    contribution = (actual_pct - expected_pct) * np.log(actual_pct / expected_pct)

    interval_labels = [
        f"({edges[index]:.6g}, {edges[index + 1]:.6g}]"
        for index in range(len(edges) - 1)
    ] + ["Missing"]
    detail = pd.DataFrame(
        {
            "bucket": interval_labels,
            "expected_count": expected_counts,
            "actual_count": actual_counts,
            "expected_share": expected_pct,
            "actual_share": actual_pct,
            "psi_contribution": contribution,
        }
    )
    psi = float(np.sum(contribution))
    return psi, detail


def categorical_population_stability_index(
    expected: Sequence[Any] | pd.Series,
    actual: Sequence[Any] | pd.Series,
    *,
    epsilon: float = 1e-6,
) -> tuple[float, pd.DataFrame]:
    """Calculate PSI for a categorical feature, including a missing bucket."""

    expected_series = pd.Series(expected, dtype="object").fillna("<MISSING>")
    actual_series = pd.Series(actual, dtype="object").fillna("<MISSING>")
    categories = sorted(
        set(expected_series.astype(str)).union(actual_series.astype(str))
    )
    expected_counts = (
        expected_series.astype(str).value_counts().reindex(categories, fill_value=0)
    )
    actual_counts = (
        actual_series.astype(str).value_counts().reindex(categories, fill_value=0)
    )
    expected_pct = _normalised_proportions(expected_counts.to_numpy(), epsilon)
    actual_pct = _normalised_proportions(actual_counts.to_numpy(), epsilon)
    contribution = (actual_pct - expected_pct) * np.log(actual_pct / expected_pct)
    detail = pd.DataFrame(
        {
            "bucket": categories,
            "expected_count": expected_counts.to_numpy(),
            "actual_count": actual_counts.to_numpy(),
            "expected_share": expected_pct,
            "actual_share": actual_pct,
            "psi_contribution": contribution,
        }
    )
    return float(np.sum(contribution)), detail


def feature_psi_summary(
    expected_data: pd.DataFrame,
    actual_data: pd.DataFrame,
    features: Sequence[str],
    *,
    categorical_features: Sequence[str] = (),
    n_bins: int = 10,
) -> pd.DataFrame:
    """Calculate a concise PSI monitoring table for several model features."""

    missing = [
        feature
        for feature in features
        if feature not in expected_data or feature not in actual_data
    ]
    if missing:
        raise KeyError(f"PSI features are missing from one or both samples: {missing}")
    categorical = set(categorical_features)
    records: list[dict[str, Any]] = []
    for feature in features:
        if feature in categorical:
            psi, detail = categorical_population_stability_index(
                expected_data[feature], actual_data[feature]
            )
        else:
            psi, detail = population_stability_index(
                expected_data[feature], actual_data[feature], n_bins=n_bins
            )
        records.append(
            {
                "feature": feature,
                "psi": psi,
                "interpretation": psi_interpretation(psi),
                "largest_bucket_contribution": float(
                    detail["psi_contribution"].max()
                ),
            }
        )
    return pd.DataFrame(records).sort_values("psi", ascending=False).reset_index(
        drop=True
    )


def pd_to_credit_score(
    predicted_pd: Sequence[float] | pd.Series,
    *,
    base_score: float = 600.0,
    base_odds: float = 50.0,
    points_to_double_odds: float = 20.0,
    minimum_score: float | None = 300.0,
    maximum_score: float | None = 850.0,
) -> np.ndarray:
    """Convert PDs to an illustrative score using non-default/default odds.

    ``Score = Offset + Factor * log(odds)``, where ``odds=(1-PD)/PD``,
    ``Factor=PDO/log(2)`` and ``Offset=base_score-Factor*log(base_odds)``.
    Higher scores therefore indicate lower default risk.
    """

    probability = np.asarray(predicted_pd, dtype=float)
    if probability.ndim != 1 or len(probability) == 0:
        raise ValueError("predicted_pd must be a non-empty one-dimensional array.")
    if np.isnan(probability).any() or np.any((probability < 0) | (probability > 1)):
        raise ValueError("Predicted PD values must be within [0, 1].")
    if base_odds <= 0 or points_to_double_odds <= 0:
        raise ValueError("base_odds and points_to_double_odds must be positive.")
    epsilon = np.finfo(float).eps
    probability = np.clip(probability, epsilon, 1.0 - epsilon)
    factor = points_to_double_odds / np.log(2.0)
    offset = base_score - factor * np.log(base_odds)
    odds = (1.0 - probability) / probability
    scores = offset + factor * np.log(odds)
    if minimum_score is not None or maximum_score is not None:
        scores = np.clip(
            scores,
            -np.inf if minimum_score is None else minimum_score,
            np.inf if maximum_score is None else maximum_score,
        )
    return scores


def assign_score_bands(
    scores: Sequence[float] | pd.Series,
    *,
    cut_points: Sequence[float] = (500.0, 525.0, 550.0, 575.0),
    labels: Sequence[str] = (
        "Very High Risk",
        "High Risk",
        "Moderate",
        "Good",
        "Excellent",
    ),
) -> pd.Categorical:
    """Assign increasing scores to ordered risk bands."""

    if len(labels) != len(cut_points) + 1:
        raise ValueError("There must be exactly one more label than cut point.")
    if list(cut_points) != sorted(set(cut_points)):
        raise ValueError("cut_points must be unique and strictly increasing.")
    values = np.asarray(scores, dtype=float)
    bins = [-np.inf, *cut_points, np.inf]
    return pd.cut(values, bins=bins, labels=labels, include_lowest=True, ordered=True)


def score_band_summary(
    y_true: Sequence[int] | pd.Series,
    scores: Sequence[float] | pd.Series,
    *,
    predicted_pd: Sequence[float] | pd.Series | None = None,
    cut_points: Sequence[float] = (500.0, 525.0, 550.0, 575.0),
    labels: Sequence[str] = (
        "Very High Risk",
        "High Risk",
        "Moderate",
        "Good",
        "Excellent",
    ),
) -> pd.DataFrame:
    """Show realised default rates and optional average PD within score bands."""

    target = np.asarray(y_true)
    score_values = np.asarray(scores, dtype=float)
    if target.ndim != 1 or score_values.ndim != 1 or len(target) != len(score_values):
        raise ValueError("y_true and scores must be equally sized 1-D arrays.")
    data: dict[str, Any] = {
        "default": target,
        "score": score_values,
        "score_band": assign_score_bands(
            score_values, cut_points=cut_points, labels=labels
        ),
    }
    if predicted_pd is not None:
        probability = np.asarray(predicted_pd, dtype=float)
        if len(probability) != len(target):
            raise ValueError("predicted_pd must have the same length as y_true.")
        data["predicted_pd"] = probability
    frame = pd.DataFrame(data)
    aggregations: dict[str, tuple[str, str]] = {
        "observations": ("default", "size"),
        "defaults": ("default", "sum"),
        "observed_default_rate": ("default", "mean"),
        "minimum_score": ("score", "min"),
        "maximum_score": ("score", "max"),
        "average_score": ("score", "mean"),
    }
    if predicted_pd is not None:
        aggregations["mean_predicted_pd"] = ("predicted_pd", "mean")
    summary = (
        frame.groupby("score_band", observed=False)
        .agg(**aggregations)
        .reset_index()
    )
    # Present safest-to-riskiest, the convention used in credit committee packs.
    return summary.iloc[::-1].reset_index(drop=True)


def model_validation_summary(
    sample_results: pd.DataFrame,
    *,
    cross_validation_scores: pd.DataFrame | None = None,
    score_psi: float | None = None,
) -> pd.DataFrame:
    """Build a compact model-validation table from sample-level results."""

    required = {"auc", "gini", "brier_score"}
    if not required.issubset(sample_results.columns):
        raise KeyError(f"sample_results must contain {sorted(required)}.")
    metric_order = [
        "auc",
        "gini",
        "brier_score",
        "expected_calibration_error",
        "calibration_in_the_large",
        "calibration_slope",
        "default_rate",
    ]
    available = [metric for metric in metric_order if metric in sample_results.columns]
    summary = sample_results[available].T.copy()
    summary.index.name = "metric"
    summary = summary.reset_index()

    overall_rows: list[dict[str, Any]] = []
    if cross_validation_scores is not None:
        cv = cross_validation_summary(cross_validation_scores)
        overall_rows.extend(
            [
                {"metric": "cross_validation_mean_auc", "overall": cv["cv_mean_auc"]},
                {"metric": "cross_validation_std_auc", "overall": cv["cv_std_auc"]},
            ]
        )
    if score_psi is not None:
        overall_rows.append(
            {
                "metric": "score_psi",
                "overall": float(score_psi),
                "interpretation": psi_interpretation(float(score_psi)),
            }
        )
    if overall_rows:
        summary = pd.concat([summary, pd.DataFrame(overall_rows)], ignore_index=True)
    return summary


def plot_roc_curves(
    samples: Mapping[str, tuple[Sequence[int], Sequence[float]]],
    *,
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Plot professional ROC curves for one or more validation samples."""

    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 5.5))
    for sample_name, (y_true, predicted_pd) in samples.items():
        y, probability = _validated_arrays(y_true, predicted_pd)
        fpr, tpr, _ = roc_curve(y, probability)
        sample_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, linewidth=2, label=f"{sample_name} (AUC={sample_auc:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="0.55", label="Random")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    return ax


def plot_calibration(
    y_true: Sequence[int] | pd.Series,
    predicted_pd: Sequence[float] | pd.Series,
    *,
    n_bins: int = 10,
    sample_name: str = "Model",
    ax: plt.Axes | None = None,
) -> plt.Axes:
    """Plot predicted PD against observed default frequency."""

    y, probability = _validated_arrays(y_true, predicted_pd)
    observed, predicted = calibration_curve(
        y, probability, n_bins=n_bins, strategy="quantile"
    )
    if ax is None:
        _, ax = plt.subplots(figsize=(7.5, 5.5))
    ax.plot(predicted, observed, marker="o", linewidth=2, label=sample_name)
    ax.plot([0, 1], [0, 1], linestyle="--", color="0.55", label="Perfect calibration")
    upper = max(float(np.max(predicted)), float(np.max(observed))) * 1.08
    upper = min(max(upper, 0.05), 1.0)
    ax.set(
        xlim=(0, upper),
        ylim=(0, upper),
        xlabel="Mean predicted probability of default",
        ylabel="Observed default rate",
        title="PD calibration",
    )
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    return ax
