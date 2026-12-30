# Development log

What was built, what went wrong and why choices were made, in order.

## 1. Data

- Considered Home Credit, LendingClub, German Credit and Give Me Some Credit. Chose **LendingClub** because it has issue dates, real outcomes and recoveries, which allow time-based testing and observed losses.
- Added **German Credit** for one purpose: LendingClub has no age or sex data to audit.
- The first download mirror was blocked by the build network. Switched to the original Kaggle page, which needs no key. The uncompressed content matches the mirror's.

## 2. Label and splits

- "Default among finished loans" looked simple but is biased for recent loans. Replaced it with a fixed 36-month outcome on loans old enough to show it.
- Used time-ordered splits instead of random ones.
- A validation gate stops the pipeline on bad values, missing labels or overlapping splits.

## 3. Features and models

- Inputs are an allow-list. The lender's rate and grade were left out: they add 0.017 ROC-AUC but copy the lender's own judgement.
- Direction rules were added so that, for example, a higher FICO score never raises risk. The cost was 0.001 ROC-AUC.
- Class weighting was tested and rejected because it ruined calibration.
- **Bug fixed:** the logistic pipeline lost its column names in one step and crashed.

## 4. Scoring

- **Problem found:** leaving out bureau fields made borrowers look *safer*, because the model had almost never seen those gaps. Rarely missing inputs are now filled with the training median, and the app names each value it assumed.
- **Consequence:** this changed the pipeline, so all models were refitted with the same settings and **the test period was scored a second time**. ROC-AUC went from 0.6900 to 0.6899, the High limit from 22.4% to 22.3%, and expected loss from $553.2M to $552.9M.

## 5. Portfolio, loss, drift and fairness

- Loss given default and exposure are observed averages from older defaults. The mild and stress cases are labelled as assumed.
- Clustering gave weak separation (silhouette 0.17), so segments are shown as descriptive only.
- Card utilisation drifts from late 2017. It is reported, not hidden.

## 6. Assistant

- Works without a key by using rules over the same functions as the dashboard.
- A figure check lists any number in a language model's answer that is not in the data it read.
- **Bugs fixed:** two business questions were routed to the wrong answer.
- No key was available, so the language model path was tested only with simulated responses.

## 7. Interface

- Browser checks passed while the layout was visibly broken: cards had collapsed into narrow columns. Screenshots showed it. Fixed the styles and added a layout check to the browser tests.
- Later screenshots showed cut-off table columns, missing axis labels and overlapping text. All fixed.

## 8. Packaging

Running the real container found three faults that the development setup had hidden:

- **The server could not start with only the runtime packages,** because scoring imported a module that needs `pyarrow`. Moved the shared code and added a test that blocks training packages.
- **The `creditwise/data` source folder was missing from git,** because the ignore rule `data/` matched it. The rule now covers only the top-level folder.
- **Some `.env` values were ignored** outside Docker: the API key and the risk limits. The file is now loaded for all settings.

## 9. Full rebuild

- Rebuilt everything from the raw files in a separate folder. LightGBM, XGBoost and logistic regression gave identical results.
- CatBoost and random forest changed slightly. The cause was not traced. CatBoost's change was enough to win the near-tie, so the rebuild chose **CatBoost instead of LightGBM**, with the same ROC-AUC to three decimals and a Low limit of 13.1% instead of 13.2%.
- Kept the original LightGBM model. The rebuild was a check, not a new selection.
- CatBoost is not a runtime package, so deploying that rebuild would have failed. The pipeline now warns about this.

## Open items

See the limitations in [MODEL_CARD.md](MODEL_CARD.md#limitations) and the next steps in [README.md](README.md#limitations-and-next-steps).
