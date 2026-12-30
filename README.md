# CreditWise AI

**Credit risk and loan default prediction for analysts.** CreditWise estimates the probability that a borrower defaults within 36 months, explains why, suggests what to verify, and shows how risk and loss are spread across a loan portfolio.

It is trained and tested on public data: 2.26 million LendingClub loans issued from 2007 to 2018.

> **Decision support only.** CreditWise never approves or rejects a loan. It is a portfolio and learning project, and it has not been assessed for regulatory compliance.

![Executive overview](docs/figures/app-overview.png)

## What it does

| Page | What you can do |
|---|---|
| Executive overview | See default rates, risk categories, expected loss and segments that need attention |
| Credit assessment | Score one application and get its main factors and verification steps |
| Explainability | See SHAP explanations for one borrower or the whole model |
| Portfolio analytics | Break defaults down by 11 dimensions and by month, test loss scenarios, view borrower segments and drift |
| Model performance | Compare five models, and review calibration, fairness and design experiments |
| AI credit analyst | Ask questions in plain language and generate reports |

## Results

All figures come from 339,148 loans issued from January to October 2015, after every loan used for training and tuning.

| Model | ROC-AUC | PR-AUC | Best F1 | Brier | Calibration error |
|---|---|---|---|---|---|
| **LightGBM (in use)** | **0.690** | **0.310** | 0.378 | 0.1339 | 0.007 |
| XGBoost | 0.690 | 0.310 | 0.378 | 0.1339 | 0.006 |
| CatBoost | 0.690 | 0.310 | 0.379 | 0.1339 | 0.007 |
| Logistic regression | 0.685 | 0.305 | 0.375 | 0.1343 | 0.007 |
| Random forest | 0.682 | 0.300 | 0.371 | 0.1347 | 0.004 |
| *LendingClub's own sub-grade* | *0.684* | *0.294* | | | |

- **How good is 0.69?** It is moderate. It slightly beats the lender's own risk grade without using the lender's grade or interest rate. The three boosted models are statistically tied.
- **The probabilities are reliable.** The model predicted a 16.8% default rate and 17.3% was observed.
- **The categories separate risk.** Observed default was 8.6% for Low, 18.4% for Medium and 31.1% for High. High covers 24% of loans and 43% of defaults.
- **Expected loss was close.** The estimate was $552.9M and the recorded loss was $574.4M, so it was 3.7% too low.

![ROC and calibration](docs/figures/performance.png)

See [MODEL_CARD.md](MODEL_CARD.md) for method, fairness and limitations.

## Run it

The trained model is in the repository, so you do not need the dataset to run the app.

### With Docker

```bash
# Build the image and start the app with SQLite
docker compose up --build
```

Open <http://localhost:8000>. To use PostgreSQL instead:

```bash
# Create your settings file, then set POSTGRES_PASSWORD in it
cp .env.example .env
# Start the app together with a PostgreSQL database
docker compose -f docker-compose.yml -f docker-compose.postgres.yml up --build
```

### Without Docker

You need Python 3.13 and Node.js 22.

```bash
# Create an isolated Python environment and turn it on (Windows: .venv\Scripts\activate)
python3 -m venv .venv
source .venv/bin/activate
# Install the packages needed to run the app
pip install -r requirements.txt
# Install and build the web interface
cd frontend && npm ci && npm run build && cd ..
# Start the server, which also serves the interface
cd backend && uvicorn creditwise.api.main:app --port 8000
```

Open <http://localhost:8000>, or <http://localhost:8000/docs> for the interactive API reference.

On a Mac, LightGBM also needs `brew install libomp`. On a minimal Linux system it needs the `libgomp1` package.

For interface development, keep the server running and start `npm run dev` in `frontend/`. It opens on port 5173 and forwards API calls.

### Optional: a language model for the assistant

Without any key, the assistant answers with built-in rules and costs nothing. To use a Claude model, set `ANTHROPIC_API_KEY` and `CREDITWISE_LLM_MODEL` in `.env`. Calls are billed by the provider. The model can only read this platform's results, and the interface flags any figure in its answer that is not in them.

## Retrain the models

```bash
# Install training packages (run from the repository root, with .venv active)
pip install -r requirements-dev.txt
# Download the data (about 390 MB), then prepare, tune, evaluate and analyse
python scripts/run_pipeline.py
# Optional: redraw the figures in docs/figures
python scripts/make_figures.py
```

A full run took about 9 minutes on 4 processor cores. Results are written over `artifacts/`.

The top models are so close that a rebuild can choose a different one. Ours chose CatBoost. If the pipeline prints a warning, add the named package to `requirements.txt` before you deploy.

Add `--quick` for a short trial run. If the download fails, `scripts/download_data.py` prints the page to download from by hand.

## Test it

```bash
# Backend: data, features, training, scoring, API and assistant
cd backend && python -m pytest -q
# Interface components
cd ../frontend && npm test
# Real browser tests: start the server first
npm install --no-save playwright && npx playwright install chromium
npm run e2e
```

Results are in [TESTING_REPORT.md](TESTING_REPORT.md).

## Deploy it

The app is one container that listens on port 8000, uses about 170 MB of memory when idle, and needs one database URL.

1. Push the image to any container host.
2. Set `CREDITWISE_DATABASE_URL` to a PostgreSQL database. SQLite is fine for one instance with a persistent disk at `/app/runtime`.
3. Use `/api/health` as the health check.
4. **Put a sign-in proxy and HTTPS in front of it.** The API has no user accounts, so do not expose it to the internet as it is.

## Project layout

```text
backend/creditwise/   data, features, models, scoring, analytics, assistant, api
backend/tests/        backend tests
frontend/             React and TypeScript interface, component and browser tests
artifacts/            trained model and saved results (1.1 MB)
config/               risk categories, score scale and loss scenarios
scripts/              data download, full pipeline, figures
```

## Limitations and next steps

The most important limits are below. The full list is in the [model card](MODEL_CARD.md#limitations).

- The data covers approved US loans from 2007 to 2018. Results will not transfer to another lender, country or period without new validation.
- The language model path was tested with simulated responses only, not a live model.
- There are no user accounts, roles or rate limits.

Next steps: add sign-in and roles, correct for rejected applicants, add macroeconomic data, predict loss given default for each loan, and schedule drift checks with alerts.

## More documentation

[Architecture](ARCHITECTURE.md) · [Model card](MODEL_CARD.md) · [Data dictionary](DATA_DICTIONARY.md) · [Testing report](TESTING_REPORT.md) · [Development log](DEVELOPMENT_LOG.md)

## Data sources

- [LendingClub loans](https://www.kaggle.com/datasets/wordsforthewise/lending-club), CC0
- [Statlog German Credit](https://www.openml.org/d/31), used only for a separate age and sex audit
