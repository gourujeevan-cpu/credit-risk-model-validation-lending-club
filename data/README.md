# Data instructions

This project is designed for Lending Club accepted-loan history. Raw loan-level data is not included in the repository because the extract is large and may be subject to source-specific licence or access terms.

## Expected location

Create `data/raw/` if it does not already exist and place the accepted-loan file there:

```text
data/
├── README.md
└── raw/
    └── accepted_2007_to_2018Q4.csv.gz
```

The preferred filename is:

```text
data/raw/accepted_2007_to_2018Q4.csv.gz
```

The loader also detects files matching:

```text
data/raw/accepted*.csv
data/raw/accepted*.csv.gz
data/raw/loan.csv
data/raw/loans.csv
```

Keep only the intended analytical extract in `data/raw/` when possible. If several files match, check the filename printed by the notebook before relying on its results.

## Obtaining and recording the data

Accepted-loan history has been redistributed through public data portals and archives. Download it only from a source whose terms allow your intended use. Do not commit the raw file to Git.

For an auditable empirical run, record the following outside or alongside the controlled model evidence:

- source page and access date;
- filename, coverage period, and row count;
- licence or applicable terms of use;
- any source-side filtering or preprocessing;
- a cryptographic checksum.

For example, on macOS or Linux:

```bash
shasum -a 256 data/raw/accepted_2007_to_2018Q4.csv.gz
```

## Variables used

The exact column set is displayed by the notebook. It is designed around common Lending Club fields available near origination:

| Risk concept | Common source field(s) |
|---|---|
| Requested exposure | `loan_amnt` |
| Contract price | `int_rate` |
| Stated income | `annual_inc` |
| Debt burden | `dti` |
| Credit score | `fico_range_low`, `fico_range_high` |
| Employment stability | `emp_length` |
| Maturity | `term` |
| Housing status | `home_ownership` |
| Use of funds | `purpose` |
| Delinquency history | `delinq_2yrs` |
| Revolving utilisation | `revol_util` |
| Lending Club risk tier | `grade` |
| Origination vintage | `issue_d` |
| Outcome source | `loan_status` |

Common percentage strings such as `13.56%`, employment-length labels, and month-year issue dates are parsed in preprocessing. The FICO midpoint may be derived from the reported lower and upper range.

## Target construction and eligible outcomes

The binary target is created from `loan_status` only after defining an eligible, resolved population:

- **default (`1`)**: a resolved default/charge-off outcome;
- **non-default (`0`)**: a resolved fully-paid outcome;
- **excluded**: unresolved or ambiguous statuses such as current, issued, in-grace-period, or late loans.

The notebook prints its exact status mapping and exclusions. Review this mapping against the version and semantics of your extract before treating results as evidence. This project models an illustrative resolved-loan default outcome; it does not by itself establish a regulatory default definition, a fixed 12-month horizon, or IFRS 9/CECL compliance.

## Leakage policy

The target source is removed immediately after target construction. The model must not use information created after the credit decision, including payment totals, outstanding principal, recoveries, collection fees, last-payment fields, hardship records, settlement records, or other servicing outcomes. Identifiers and unstructured descriptions are also unsuitable unless their availability, stability, and permissible use are established.

Feature availability is a point-in-time question. A field appearing in the CSV does not prove that it was known to the original decision system. Treat the notebook's leakage blocklist as a documented minimum and independently review any added field.

## Reproducible reference download and demonstration fallback

If no eligible file is present under `data/raw/`, the notebook downloads the 2014, 2015, and 2016 `LC_Loan_sample_*.csv` files from DePaul University's [Lending Club data mirror](https://bigblue.depaul.edu/jlee141/econdata/LendingClub_LoanData/): [2014](https://bigblue.depaul.edu/jlee141/econdata/LendingClub_LoanData/LC_Loan_sample_2014.csv), [2015](https://bigblue.depaul.edu/jlee141/econdata/LendingClub_LoanData/LC_Loan_sample_2015.csv), and [2016](https://bigblue.depaul.edu/jlee141/econdata/LendingClub_LoanData/LC_Loan_sample_2016.csv). The files contain 32,035 loans before resolved-outcome filtering and all fields used in this project. They are cached locally under `data/raw/`, which Git ignores.

The academic mirror does not state a licence. The notebook links to the source instead of committing its files. Review the mirror's current terms and the original provider's applicable terms before using or redistributing the data. For controlled evidence, replace the reference samples with a properly licensed, checksummed extract whose lineage you have recorded.

If the reference download is unavailable, the notebook generates a deterministic, schema-compatible demonstration dataset using a fixed random seed. This final fallback exists so reviewers can execute the complete pipeline—including plots, tables, calibration, cross-validation, out-of-time testing, PSI, and score bands—without distributing a raw extract.

The demo data:

- approximates plausible ranges and relationships for teaching purposes;
- is clearly labelled in notebook output;
- is generated the same way for a fixed code version and seed;
- is **synthetic and not Lending Club evidence**;
- must not be used to make claims about real portfolio performance, model fitness, fairness, capital, pricing, or lending decisions.

To obtain empirical results, add a valid raw accepted-loan extract and restart/run all notebook cells. Confirm the data-source banner before interpreting or publishing any metric.

## Data quality checks

Before relying on a run, review at least:

- duplicate or malformed records;
- status counts and target mapping;
- issue-date coverage and chronological split sizes;
- missingness by vintage and outcome;
- impossible or extreme income, DTI, utilisation, FICO, and loan-amount values;
- category drift and rare levels;
- whether source fields were restated after origination.

Raw data is ignored by Git through the repository `.gitignore`. Generated figures and aggregate tables may be versioned, but inspect them for sensitive or disclosive content before publishing.
