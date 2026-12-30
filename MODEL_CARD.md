# Model card: CreditWise PD model 1.0.0

## Summary

| | |
|---|---|
| Predicts | Probability that a loan is charged off, with the last payment within 36 months of issue |
| Model | LightGBM with sigmoid calibration |
| Training data | 256,284 LendingClub loans issued October 2012 to June 2014 |
| Tested on | 339,148 loans issued January to October 2015 |
| Inputs | 24 application and credit bureau fields, plus 6 ratios built from them |

## Intended use

- **For:** helping an analyst review consumer loan applications, learning, and demonstrating credit risk methods.
- **Not for:** automatic approval or rejection, pricing, business loans, or borrowers unlike LendingClub's.
- **A person decides.** Every result carries this notice and suggests what to verify.

No regulatory compliance assessment has been done, so none is claimed.

## Results on the test period

| Model | ROC-AUC (95% interval) | PR-AUC | Precision | Recall | F1 | Brier | Calibration error | KS |
|---|---|---|---|---|---|---|---|---|
| **LightGBM** | 0.6899 (0.688 to 0.692) | 0.3100 | 27.4% | 61.2% | 0.378 | 0.1339 | 0.0068 | 0.274 |
| XGBoost | 0.6896 (0.687 to 0.692) | 0.3102 | 28.4% | 56.4% | 0.378 | 0.1339 | 0.0064 | 0.274 |
| CatBoost | 0.6896 (0.687 to 0.692) | 0.3096 | 27.4% | 61.3% | 0.379 | 0.1339 | 0.0070 | 0.275 |
| Logistic regression | 0.6853 (0.683 to 0.687) | 0.3047 | 27.3% | 60.0% | 0.375 | 0.1343 | 0.0065 | 0.269 |
| Random forest | 0.6818 (0.679 to 0.684) | 0.3000 | 27.1% | 58.7% | 0.371 | 0.1347 | 0.0036 | 0.261 |
| LendingClub sub-grade | 0.6842 | 0.2939 | | | | | | |

Precision, recall and F1 use each model's best-F1 limit, chosen on validation data. A random ranking would score 0.5 ROC-AUC and 0.173 PR-AUC. Predicting the average for everyone would give a Brier score of 0.1434.

**Accuracy misleads here.** Approving everyone would be 82.7% accurate and catch no defaults. At the High risk limit the model is 73.5% accurate and catches 43.4% of defaults.

Confusion matrix at the High risk limit (PD of 22.3% or more):

| | Not flagged | Flagged |
|---|---|---|
| Repaid | 223,695 | 56,620 |
| Defaulted | 33,292 | 25,541 |

About 31% of flagged loans defaulted, so most flagged borrowers repaid. High risk means "look closer", not "reject".

![ROC and calibration](docs/figures/performance.png)

## How the model was chosen

The rule was written in code before the test period was scored:

1. Keep models within 0.003 ROC-AUC of the best on validation data.
2. Prefer logistic regression if it qualifies, because it is simplest. It did not qualify (0.6762 against 0.6816).
3. Otherwise take the lowest validation log loss among models that support direction rules and exact SHAP values.

LightGBM won, but the three boosted models are statistically tied. A later full rebuild reproduced LightGBM exactly but chose CatBoost, because tiny run-to-run differences decide the tie.

Tuning used Optuna with three time-ordered folds: 12 trials for LightGBM and XGBoost, 8 for CatBoost and logistic regression, and 6 for random forest. Each trial used 60,000 rows per fold (30,000 for random forest).

### Design experiments (validation data)

| Change | ROC-AUC | Calibration error | Decision |
|---|---|---|---|
| Model as designed | 0.6816 | 0.008 | |
| No direction rules | 0.6824 | 0.008 | Kept the rules: tiny cost, sensible explanations |
| With class weighting | 0.6817 | 0.321 | Rejected: ruins the probabilities |
| Add lender rate and sub-grade | 0.6985 | 0.015 | Rejected: copies the lender's own decision |
| Remove home ownership and employment length | 0.6795 | 0.007 | Kept both, but see Fairness |

## Risk categories

Limits come from validation data. Low is the widest range whose default rate stays at or below half the average. High is the widest range at the top whose default rate is at least 1.75 times the average.

| Category | PD | Share of test loans | Average PD | Observed default | Share of defaults |
|---|---|---|---|---|---|
| Low | under 13.2% | 41.8% | 8.5% | 8.6% | 20.6% |
| Medium | 13.2% to under 22.3% | 33.9% | 17.3% | 18.4% | 35.9% |
| High | 22.3% or more | 24.2% | 30.6% | 31.1% | 43.4% |

To change a limit, edit `config/risk_config.json` or set `CREDITWISE_LOW_MAX_PD` and `CREDITWISE_HIGH_MIN_PD`. A lender should set these from its own costs and risk appetite.

## Explanations

SHAP values show how much each feature moved an estimate away from the model's average. They add up exactly to the served PD. **They show associations, not causes.**

![Most influential features](docs/figures/shap_global.png)

## Expected loss

Expected loss = PD x exposure at default x loss given default.

| Value | Source | Kind |
|---|---|---|
| PD | This model | Estimated |
| Loss given default: 89.2% (36 months), 89.1% (60 months) | 71,169 defaults on loans issued before 2015 | Observed average |
| Exposure at default: 58.0% and 77.9% of the amount funded | The same loans | Observed average |
| Mild (PD x0.8, loss -5 points) and stress (PD x1.5, loss +5 points) | Chosen for illustration | **Assumed** |

For the test period the base estimate is $552.9M (10.7% of funded). The recorded loss was $574.4M. The mild and stress cases give $417.5M and $875.8M. This is a simple 36-month calculation, not an IFRS 9 or CECL provision.

## Fairness

Age, sex, nationality and location are never inputs. We compared how often groups are flagged as High risk. A ratio under 80% is a common prompt for review, not a legal finding.

| Group | Lowest flag rate as a share of the highest | What we saw |
|---|---|---|
| Income | 12% | Flagged 48.0% of the time under $30K, 5.9% at $150K and over |
| Employment length | 51% | "Not reported" is flagged most, at 40% |
| Home ownership | 54% | Renters 32%, mortgage holders 17% |
| Region | 88% | Similar across US regions |

Observed default also falls as income rises (22.0% to 12.2%), but the model catches fewer defaults among high earners (16% against 63%).

LendingClub has no age or sex data, so a **separate model** was audited on German Credit (1,000 applicants, 1970s):

- **Sex:** ratio 90% (women flagged 32.3%, men 29.0%).
- **Age:** ratio 61%. Applicants aged 25 and under were flagged 41.6% of the time, against 25.3% for those over 45, even though age was withheld.

Removing a protected field does not remove a difference in outcomes. Income, home ownership and employment length can also act as stand-ins for protected groups. A real lender would need a legal and statistical review on its own applicants.

## Drift

- **Predicted risk was stable:** its stability index stayed at or below 0.035 up to the end of 2018. Above 0.25 is usually treated as a large shift.
- **Card utilisation shifted:** its index reached 0.32 to 0.38 from late 2017. This should be investigated before the model is used on newer loans.
- Accuracy cannot be checked after October 2015, because outcomes are incomplete.

## Limitations

1. **Approved loans only.** Rejected applicants are not in the data, so results may not hold for the full range of applicants.
2. **Moderate ranking power.** 57% of defaults fall outside the High category.
3. **Old, US-only data.** The training period, 2012 to 2014, had no recession. Expect a refit before any other use.
4. **The label is approximate.** The last payment date stands in for the default date.
5. **Outcomes overlap in time.** Splits are ordered by issue date, but 36-month outcomes for training loans were not known when the test loans were issued. A live system would have to train on older loans.
6. **The test period was scored more than once.** After the first full evaluation, models were refitted with the same settings to handle missing inputs better. ROC-AUC went from 0.6900 to 0.6899. The change was made for reliable scoring, not to improve the result, but the test is not strictly single-use. A later rebuild scored it again as a check and changed nothing in the shipped model.
7. **Recoveries may be incomplete** for recent defaults, so observed loss given default may be slightly high.
8. **Borrower segments overlap.** Clustering is weak (silhouette 0.17), so segments are descriptive only.
9. **Verification steps are written rules,** not learned from data.

## Upkeep

Check drift each quarter. Retrain when calibration error passes about 0.02, when a key input's stability index passes 0.25, or when new outcomes are complete. These are suggested limits, not tested ones.
