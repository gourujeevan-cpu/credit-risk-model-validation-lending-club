# Credit Risk Modeling and Validation Using Lending Club Loan Data

An end-to-end, reproducible Probability of Default (PD) modelling project built for a credit-risk, model-validation, quantitative-risk, or banking portfolio. The project develops an interpretable logistic-regression model from loan-origination information, then challenges it through discrimination, calibration, cross-validation, out-of-time testing, and stability analysis.

> **Evidence note:** with no local input, the notebook first downloads documented empirical reference samples. If that source is unavailable, it creates a deterministic demonstration dataset. Synthetic fallback results prove only that the workflow executes; they are **not** evidence about Lending Club borrowers.

## Project overview

Lenders need an estimate of the probability that a borrower will default over a defined horizon. That estimate supports underwriting, risk-based pricing, limit setting, portfolio monitoring, stress testing, impairment, and capital decisions. This project frames default as a binary outcome and estimates

$$
\Pr(Y_i=1\mid X_i)=\frac{1}{1+\exp[-(\beta_0+X_i^{\mathsf T}\beta)]},
$$

where $Y_i=1$ denotes default and $X_i$ contains information available at loan origination.

Logistic regression is the primary model because it produces bounded PD estimates, is transparent enough for effective challenge, and allows each coefficient to be interpreted through an odds ratio, $\exp(\beta_j)$. The project treats interpretability as a complement to—not a substitute for—validation.

## Methodology

The notebook follows a model-development and independent-challenge style workflow:

1. **Define the target and eligible population.** Default is constructed from resolved loan outcomes. Unresolved loans are excluded so that borrowers still in performance do not become false non-defaults.
2. **Prevent leakage.** Only attributes that would reasonably have been known at origination are candidates. Post-origination payment, recovery, hardship, settlement, and final-outcome fields are excluded before modelling.
3. **Profile and clean the data.** Missingness, distributions, category levels, and univariate default rates are reviewed. Numeric features receive train-fitted imputation and controlled tail treatment; categorical features receive train-fitted imputation and one-hot encoding.
4. **Split through time.** Earlier vintages form the development sample, followed by validation and final out-of-time test samples. This is more representative of model use than a purely random holdout.
5. **Estimate the PD model.** A regularised logistic regression is fitted through a preprocessing pipeline. A companion statistical specification supports coefficient, odds-ratio, significance, correlation, and variance-inflation-factor review.
6. **Measure discrimination.** ROC AUC, Gini ($2\times\mathrm{AUC}-1$), confusion-matrix statistics, precision, recall, F1, and accuracy are reported. Threshold metrics are treated as decision-policy diagnostics, not intrinsic properties of the rank-ordering model.
7. **Assess calibration.** Calibration curves, PD buckets, observed-versus-predicted default rates, calibration intercept/slope, and Brier score test whether estimated PD levels agree with outcomes.
8. **Challenge robustness.** Stratified cross-validation, sample-by-sample performance, and Population Stability Index (PSI) quantify resampling variability, out-of-time generalisation, and distribution shift.
9. **Illustrate scorecard use.** Model PDs are mapped to an illustrative score and risk bands. If good-to-bad odds are used, the convention is

   $$
   \mathrm{Score}=\mathrm{Offset}+\mathrm{Factor}\times\log\left(\frac{1-\mathrm{PD}}{\mathrm{PD}}\right),
   $$

   so a higher score represents lower predicted risk.

All preprocessing parameters are learned on the development data and then applied unchanged to later samples.

## Dataset

The intended input is Lending Club's accepted-loan, loan-level history. When no local input is present, the notebook downloads three compact 2014--2016 reference samples from a documented academic mirror. For a larger run, place one of the following under `data/raw/`:

- `accepted_2007_to_2018Q4.csv.gz` (preferred),
- any `accepted*.csv` / `accepted*.csv.gz` file, or
- `loan.csv` / `loans.csv` from a verified Lending Club source.

The workflow looks for common origination variables such as loan amount, interest rate, annual income, debt-to-income ratio, FICO range, employment length, term, home ownership, purpose, delinquency history, revolving utilisation, and loan grade. The loader tolerates common formatting found in Lending Club extracts, including percentage strings and a two-row metadata footer.

The raw dataset is intentionally excluded from Git because of its size and provenance requirements. See [data/README.md](data/README.md) for placement, expected fields, target construction, and data-governance guidance.

If no matching raw file exists, the notebook attempts the documented reference download and reports that source prominently. If the download is unavailable, its final fallback is a fixed-seed, schema-compatible synthetic sample, labelled accordingly; synthetic results are never presented as Lending Club evidence.

## Leakage controls

Examples of fields excluded because they arise after credit approval or reveal the final outcome include:

- payment and balance fields (`total_pymnt`, `total_rec_prncp`, `out_prncp`, and similar);
- recoveries, collection fees, and last-payment information;
- hardship, settlement, and payment-plan attributes;
- secondary loan-status fields and the target source after target creation;
- issue-dependent identifiers or free text that do not represent stable borrower risk characteristics.

The notebook displays the actual feature set used. Leakage review remains a governance judgement: adding a field requires evidence that it was available, reliable, and permissible at the model's decision point.

## Validation measures

| Dimension | Measure | Interpretation |
|---|---|---|
| Discrimination | ROC AUC and Gini | Ability to rank defaults above non-defaults; Gini = $2\mathrm{AUC}-1$ |
| Classification | Precision, recall, F1, accuracy | Threshold-dependent decision diagnostics |
| Calibration | Calibration intercept/slope and PD buckets | Agreement between predicted PD and realised default frequency |
| Probability error | Brier score | Mean squared error of PD predictions; lower is better |
| Resampling robustness | Stratified k-fold AUC | Mean, dispersion, and individual fold scores |
| Temporal generalisation | Development, validation, and test metrics | Performance degradation on later vintages |
| Stability | PSI | `<0.10` stable; `0.10–0.25` moderate shift; `>0.25` potentially significant shift |

PSI for expected shares $e_b$ and actual shares $a_b$ across bins $b$ is calculated as

$$
\mathrm{PSI}=\sum_b(a_b-e_b)\log\left(\frac{a_b}{e_b}\right),
$$

with small-count safeguards documented in the implementation.

## Key results and figures

The checked-in reference run uses 2014 for development, 2015 for validation, and 2016 for final OOT testing after retaining only resolved outcomes. The executed notebook remains the source of record; these figures change when the input extract or eligibility rules change.

| Sample | Loans | Default rate | AUC | Gini | Brier score |
|---|---:|---:|---:|---:|---:|
| Development (2014) | 5,942 | 18.88% | 0.706 | 0.411 | 0.140 |
| Validation (2015) | 10,624 | 20.70% | 0.721 | 0.441 | 0.147 |
| OOT test (2016) | 9,168 | 23.33% | 0.686 | 0.371 | 0.168 |

Five-fold development CV produced mean AUC **0.696** with standard deviation **0.016**. OOT model-score PSI was **0.029 (stable)**. The main validation finding is level drift: mean test PD was **17.64%** versus a **23.33%** realised default rate, with calibration slope **0.844**. Rank ordering remains useful, but the model underpredicts the later vintage and would require representative-horizon recalibration before use. Fixed score bands show the expected monotonic risk ordering, from roughly 5% default in `Excellent` to above 50% in `Very High Risk`.

| Discrimination and operating point | Calibration and PD deciles |
|:---:|:---:|
| ![ROC curves and OOT confusion matrix](outputs/figures/roc_curve.png) | ![OOT calibration curve and PD deciles](outputs/figures/calibration_curve.png) |

| Stability monitoring | Illustrative scorecard |
|:---:|:---:|
| ![Population stability monitoring](outputs/figures/population_stability.png) | ![Credit-score distribution and band default rates](outputs/figures/score_band_default_rates.png) |

After execution, the principal artifacts are written to `outputs/` for review and versioning:

- discrimination and threshold diagnostics, including the ROC curve and confusion matrix;
- calibration curve and observed-versus-predicted PD buckets;
- default-rate profiles by FICO, grade, DTI, income, and purpose;
- score distributions, PSI summaries, and score-band performance;
- coefficient/odds-ratio and consolidated validation tables.

When generated, representative figures can be opened directly from [outputs/figures](outputs/figures), and machine-readable results from [outputs/tables](outputs/tables). The notebook also renders every headline chart inline with a title, labelled axes, sample context, and interpretation.

## Repository structure

```text
credit-risk-model-validation-lending-club/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── README.md
│   └── raw/                         # optional local input; ignored by Git
├── notebooks/
│   └── credit_risk_model.ipynb     # end-to-end analysis
├── src/
│   ├── __init__.py
│   ├── preprocessing.py            # loading, target, cleaning, transforms
│   ├── model.py                    # estimation, inference, scoring
│   └── validation.py               # performance, calibration, PSI
└── outputs/
    ├── figures/                    # publication-ready charts
    └── tables/                     # reusable validation results
```

## How to run

Python 3.10 or later is recommended.

```bash
git clone <repository-url>
cd credit-risk-model-validation-lending-club

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Start Jupyter directly; the notebook downloads the documented reference samples when no eligible local file is present. For a controlled empirical run, first add your accepted-loan extract as described in [data/README.md](data/README.md).

```bash
jupyter lab notebooks/credit_risk_model.ipynb
```

Run all cells from top to bottom. To perform a non-interactive reproducibility check from the repository root:

```bash
jupyter nbconvert \
  --to notebook \
  --execute notebooks/credit_risk_model.ipynb \
  --output credit_risk_model.executed.ipynb \
  --ExecutePreprocessor.timeout=0
```

The code resolves project paths from the repository rather than relying on a user-specific working directory. Generated artifacts are deterministic for a fixed input file, package environment, and random seed.

## Skills demonstrated

- Credit-risk target design, observation-window awareness, and leakage prevention
- Interpretable PD modelling and economic coefficient-sign review
- Train-fitted preprocessing, missing-data treatment, winsorisation, and categorical encoding
- Multicollinearity, VIF, statistical-significance, and economic-intuition assessment
- Discrimination, calibration, threshold, and out-of-time model validation
- Stratified cross-validation and population-stability monitoring
- Credit-score scaling and risk-band analysis
- Reproducible Python engineering with reusable modules and auditable outputs
- Clear communication of model limitations, selection bias, regime risk, and regulatory constraints

## Limitations and responsible use

Lending Club loans are not a representative sample of bank applicants or exposures. Historical platform underwriting, accepted-only sampling, incomplete borrower information, class imbalance, economic-regime changes, and changing servicing practices can all distort performance. A linear log-odds model may also miss interactions and non-linear risk effects. PSI detects distribution shift but does not diagnose its cause, and strong discrimination does not imply sound calibration.

This is an educational portfolio project, not a production rating system, regulatory submission, or lending policy. Production use would require documented data lineage, representative samples, protected-class and fairness review, independent validation, calibration to the intended portfolio and horizon, stress testing, monitoring thresholds, overrides governance, implementation verification, and applicable legal/regulatory approval.

## Reproducibility checklist

- Record the input filename, extract date, source, licence/terms, and checksum.
- Preserve the executed notebook and generated tables for the reviewed run.
- Record Python and package versions (`python -m pip freeze`).
- Confirm that the notebook identifies whether it used real or demonstration data.
- Re-run from a clean environment before publishing results.
