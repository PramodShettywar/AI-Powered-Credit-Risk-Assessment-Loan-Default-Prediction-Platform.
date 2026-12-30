# Data dictionary

## Datasets

| | LendingClub accepted loans | Statlog German Credit |
|---|---|---|
| Used for | All models, scores and portfolio results | Separate age and sex audit only |
| Size | 2,260,668 loans, issued June 2007 to December 2018 | 1,000 applicants |
| Source | [Kaggle, wordsforthewise/lending-club](https://www.kaggle.com/datasets/wordsforthewise/lending-club) | [OpenML dataset 31](https://www.openml.org/d/31) |
| Licence | CC0 (public domain) | See the OpenML page |
| Checked by | SHA-256 in `scripts/download_data.py` | SHA-256 in `scripts/download_data.py` |

The LendingClub file has about 150 columns. The pipeline reads the 41 listed here. The two datasets have different fields, so the main model cannot score German Credit applicants.

## Target

`default_36m` is 1 when the loan was charged off and the borrower's last payment came within 36 months of issue. Otherwise it is 0.

- Only loans issued up to October 2015 have a label: 805,567 loans, of which 16.1% defaulted. Later loans had not had enough time to show their outcome.
- Counting only finished loans would mislead. For 2016 loans that shortcut gives a 23% default rate, because loans that end early are more often defaults.
- The file has no default date, so the last payment date stands in for it.

![Exploratory analysis](docs/figures/eda.png)

## Splits

Each period is later than the one before.

| Split | Issue dates | Loans | Default rate | Used for |
|---|---|---|---|---|
| Train | Oct 2012 to Jun 2014 | 256,284 | 14.8% | Fitting and tuning |
| Calibration | Jul to Sep 2014 | 58,726 | 16.4% | Turning scores into probabilities |
| Validation | Oct to Dec 2014 | 74,144 | 16.7% | Choosing the model and risk categories |
| Test | Jan to Oct 2015 | 339,148 | 17.3% | Final results |

Training starts in October 2012 because several credit bureau fields are empty before then.

## Model inputs

Statistics are from the training split. "PD direction" shows a rule built into the model: a higher value can only raise, or only lower, the probability of default.

| Field | Meaning | Unit | Median | 1st to 99th percentile | Missing | PD direction |
|---|---|---|---|---|---|---|
| `loan_amnt` | Amount requested | $ | 13,000 | 2,000 to 35,000 | 0.0% | - |
| `term` | Repayment term, 36 or 60 | months | 36 | 36 to 60 | 0.0% | raises |
| `annual_inc` | Income stated by the borrower | $ | 64,514 | 20,000 to 240,000 | 0.0% | lowers |
| `emp_length` | Years in current job; 10 means 10 or more | years | 7 | 0 to 10 | 4.7% | - |
| `dti` | Monthly debt payments, excluding mortgage and this loan, divided by monthly income | % | 17.0 | 2.2 to 33.7 | 0.0% | raises |
| `fico_score` | Midpoint of the FICO range at application | points | 692 | 662 to 797 | 0.0% | lowers |
| `credit_history_years` | Time from first credit line to loan issue | years | 14.8 | 4.3 to 39 | 0.0% | lowers |
| `delinq_2yrs` | Payments 30 or more days late in the last 2 years | count | 0 | 0 to 4 | 0.0% | raises |
| `inq_last_6mths` | Credit inquiries in the last 6 months | count | 0 | 0 to 4 | 0.0% | raises |
| `open_acc` | Open credit lines | count | 11 | 3 to 26 | 0.0% | - |
| `total_acc` | All credit lines ever opened | count | 24 | 6 to 59 | 0.0% | - |
| `pub_rec` | Derogatory public records | count | 0 | 0 to 2 | 0.0% | raises |
| `pub_rec_bankruptcies` | Bankruptcies on record | count | 0 | 0 to 1 | 0.0% | raises |
| `revol_bal` | Total revolving credit balance | $ | 12,202 | 567 to 76,256 | 0.0% | - |
| `revol_util` | Revolving balance divided by revolving limit | % | 58.9 | 4 to 97.4 | 0.1% | - |
| `mths_since_last_delinq` | Time since last late payment; empty means none on record | months | 31 | 2 to 81 | 53.0% | - |
| `mort_acc` | Mortgage accounts | count | 1 | 0 to 9 | 0.0% | - |
| `acc_open_past_24mths` | Accounts opened in the last 24 months | count | 4 | 0 to 12 | 0.0% | raises |
| `tot_cur_bal` | Total balance across all accounts | $ | 82,523 | 3,566 to 639,334 | 0.0% | - |
| `total_rev_hi_lim` | Total revolving credit limit | $ | 22,700 | 3,100 to 131,600 | 0.0% | - |
| `bc_util` | Bankcard balance divided by bankcard limit | % | 71 | 0.5 to 101 | 0.9% | - |
| `mths_since_recent_inq` | Time since the last credit inquiry; empty means none on record | months | 6 | 0 to 23 | 10.0% | - |
| `purpose` | Stated loan purpose, 13 categories | text | | | 0.0% | - |
| `home_ownership` | Mortgage, rent, own or other | text | | | 0.0% | - |

## Engineered features

| Field | Meaning | Formula | PD direction |
|---|---|---|---|
| `loan_to_income` | Loan-to-income ratio | `loan_amnt / annual_inc` | raises |
| `principal_to_income` | Monthly principal vs income | `(loan_amnt / term) / (annual_inc / 12)` | raises |
| `revol_bal_to_income` | Revolving balance vs income | `revol_bal / annual_inc` | - |
| `total_balance_to_income` | Total balance vs income | `tot_cur_bal / annual_inc` | - |
| `open_account_share` | Share of accounts still open | `open_acc / total_acc` | - |
| `ever_delinquent` | Any recorded delinquency | 1 if `mths_since_last_delinq` is present, otherwise 0 | - |

Each formula uses only the borrower's own row. Median values, clipping limits and scales are learned from the training split only.

## Missing and invalid values

- Values outside these ranges become missing: income $1,000 to $10 million, debt-to-income 0 to 100%, utilisation 0 to 200%, credit history 0 to 80 years. This affected 1,819 income, 2,563 debt-to-income and 14 utilisation values.
- Inputs missing in 2% or fewer training rows are filled with the training median. The app names every value it assumed.
- Inputs that are often missing stay missing, because the gap carries information. For example, no last delinquency means a clean record.

## Fields that are never model inputs

| Fields | Reason |
|---|---|
| `loan_status`, `last_pymnt_d`, `total_rec_prncp`, `recoveries`, `collection_recovery_fee`, `out_prncp` and other payment fields | Recorded after the loan was issued. Used only for labels and losses. |
| `int_rate`, `grade`, `sub_grade`, `installment` | The lender's own risk opinion. Used only for comparison and portfolio views. |
| `verification_status` | Set by the lender's process, not a borrower attribute |
| `addr_state`, `zip_code`, `emp_title` | Possible stand-ins for protected characteristics |
| Age, sex, nationality, personal status | Protected characteristics. LendingClub has none of them. In German Credit they are used only to audit results. |

## Model outputs

| Field | Meaning | Kind |
|---|---|---|
| `probability_of_default` | Chance of default within 36 months, 0 to 1 | Estimated |
| `risk_category` | Low under 13.2%, Medium 13.2% to under 22.3%, High 22.3% or more | Estimated |
| `credit_score` | 300 to 850. 650 means 5 to 1 odds of repaying, and every 50 points doubles the odds. **This is not a FICO score.** | Estimated |
| `score_points` | How many score points each feature added or removed | Estimated |
| `expected_loss` | PD x exposure at default x loss given default | Estimated PD, observed averages |
