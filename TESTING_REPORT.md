# Testing report

Every result below comes from an actual run on 30 December 2026, on Linux with Python 3.13, Node.js 22 and 4 processor cores.

## Summary

| Check | Result |
|---|---|
| Backend tests (SQLite) | 95 of 95 passed |
| Interface component tests | 9 of 9 passed |
| Browser tests, local server | 13 of 13 passed |
| Browser tests, Docker with SQLite | 13 of 13 passed |
| Browser tests, Docker with PostgreSQL 16 | 13 of 13 passed |
| API and assistant tests on PostgreSQL 16 | 54 of 54 passed, on an earlier build |
| Fresh clone: install, backend tests, component tests, build | Passed (94 backend tests at that commit) |
| Full rebuild from raw data | Completed in 9 minutes; see below |
| TypeScript check and production build | No errors |

## What the tests cover

| Area | Examples |
|---|---|
| Data | 36-month label, invalid values become missing, splits never overlap, the validation gate catches bad data |
| Leakage | No post-origination or protected field is an input; changing a loan's outcome never changes its inputs |
| Features | Ratios are correct, rows do not affect each other, statistics come from training rows only |
| Training | Each of the five models trains, learns and gives the same result twice; calibration and selection rules work |
| Training and serving match | The served PD equals the PD computed offline |
| SHAP | Contributions add up to the served PD |
| Scoring | A higher FICO score never raises risk; missing inputs are disclosed and do not look safe |
| API | Invalid input is rejected, missing records return 404, breakdowns add up to portfolio totals |
| Assistant | Answers the business questions, never recommends a decision, flags invented figures, falls back if the language model fails |
| Interface | Form, errors, charts, tables, report download, dark theme, phone width, no browser errors |

## Full rebuild

The whole pipeline was run again from the raw file in a separate folder, including tuning.

| Model | Original ROC-AUC | Rebuilt ROC-AUC | Same settings chosen |
|---|---|---|---|
| Logistic regression | 0.68532 | 0.68532 | Yes |
| XGBoost | 0.68962 | 0.68962 | Yes |
| LightGBM | 0.68985 | 0.68985 | Yes |
| CatBoost | 0.68961 | 0.68967 | Yes |
| Random forest | 0.68178 | 0.68019 | No |

The rebuild chose CatBoost, because the boosted models are nearly tied. The scoring, API and assistant tests also passed with that model, except the one that checks for packages missing from the app image. That failure was correct, and the pipeline now prints a warning in that case.

## Problems the tests and checks found

All of these are fixed. Details are in the [development log](DEVELOPMENT_LOG.md).

- The container could not start with only the runtime packages.
- A source folder was missing from git.
- Some `.env` values were ignored.
- Missing credit bureau fields lowered the estimated risk.
- The page layout was broken although the browser tests passed.

## Not tested

- **A live language model.** No key was available. That path was tested with simulated responses only.
- **The Docker build on an open network.** The build network needs a security certificate, so the image was built from a copy of the `Dockerfile` with two certificate lines added to each stage. The other steps were identical.
- **Windows and macOS,** and browsers other than Chromium.
- **Many users at once,** and security beyond input validation.
- **Screen readers.** Labels and keyboard focus styles are in place, but no assistive technology was used.
