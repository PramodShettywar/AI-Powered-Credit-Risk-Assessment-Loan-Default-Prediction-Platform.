# Architecture

```mermaid
flowchart LR
  subgraph Offline["Offline pipeline (run when retraining)"]
    A[Public loan files] --> B[Ingest and validate] --> C[Label and time splits] --> D[Tune and calibrate 5 models] --> E[Evaluate, SHAP, fairness, portfolio]
  end
  E --> F[(artifacts/)]
  subgraph Online["Online app (one container)"]
    F --> G[Scoring engine]
    F --> H[(SQLite or PostgreSQL)]
    G --> I[FastAPI]
    H --> I
    I --> J[React interface]
    I --> K[Assistant]
  end
  K -. optional .-> L[Language model]
```

Training and serving meet only in `artifacts/`. The server never reads the raw data or needs the training packages.

## Components

| Part | Location | Responsibility |
|---|---|---|
| Data | `backend/creditwise/data` | Allow-list of columns, cleaning, 36-month label, time splits, validation gate |
| Features | `backend/creditwise/features` | One preprocessing pipeline, saved inside the model and used for training and serving |
| Models | `backend/creditwise/models` | Tuning, calibration, selection rule, evaluation, design experiments |
| Scoring | `backend/creditwise/scoring` | PD, risk category, score, SHAP, warnings, verification steps, expected loss |
| Analytics | `backend/creditwise/analytics` | Portfolio facts, loss parameters, clustering, drift, fairness |
| Assistant | `backend/creditwise/assistant` | Read-only tools, optional language model, built-in rules, figure check |
| API | `backend/creditwise/api` | Validation, routes, and serving the built interface |
| Interface | `frontend/src` | Six pages that show API results. It contains no risk logic. |

## Main design decisions

| Decision | Reason |
|---|---|
| Model inputs are an allow-list | A new column cannot leak in by accident. Tests fail if a post-origination or protected field appears. |
| Out-of-time splits | Random splits would let the model learn from the future and overstate results. |
| Preprocessing is saved with the model | Training and serving cannot drift apart. A test checks that served PDs match offline ones. |
| No class weighting or resampling | They distort probabilities. In our experiment, weighting raised calibration error from 0.008 to 0.321 with no gain in ROC-AUC. |
| Sigmoid calibration | It keeps SHAP contributions exactly additive to the served PD. |
| Portfolio facts are aggregated in advance | 2.26 million loans become 1,741 rows, so any filter is answered quickly from SQLite or PostgreSQL. |
| Reports and the assistant read the same service functions | A figure cannot differ between the dashboard, a report and a chat answer. |

## API

Interactive reference: `/docs`.

| Method and path | Purpose |
|---|---|
| `POST /api/predict` | Score one application and save it |
| `POST /api/predict/batch` | Score many applications |
| `POST /api/explain/what-if` | Score an application without saving it, to test changes |
| `GET /api/assessments`, `/api/assessments/{id}` | Saved assessments |
| `GET /api/borrowers`, `/api/explain/borrower/{loan_id}` | Public sample loans and their explanations |
| `GET /api/explain/global` | Global SHAP results |
| `GET /api/portfolio/summary`, `breakdown/{dimension}`, `trend`, `risk`, `ecl`, `drift` | Portfolio analytics |
| `GET /api/models/performance`, `experiments`, `fairness`, `data` | Model evaluation |
| `GET /api/reports/assessment/{id}`, `borrower/{loan_id}`, `portfolio`, `model` | Markdown reports |
| `POST /api/assistant/chat` | Assistant |
| `GET /api/health`, `/api/config` | Health check and interface settings |

## Database

| Table | Content |
|---|---|
| `assessments` | Inputs, full result, category, PD and time of every saved assessment |
| `band_facts` | Aggregated loan counts and amounts by dimension, group, year and term |
| `sample_loans` | 5,000 public test-period loans for browsing |

Tables are created and filled on first start. Set `CREDITWISE_DATABASE_URL` to switch from SQLite to PostgreSQL. There is no migration tool yet, so a change to a table needs a manual migration.

## Assistant

1. The question goes to the language model if a key and model are set. Otherwise it goes to the built-in rules.
2. Both can only call the same read-only functions. Neither can change a prediction.
3. Every figure in a language model's answer is compared with the data it read. The interface lists any that do not match.
4. If the language model fails, the built-in rules answer and the interface says so.

Text sent to the provider includes the question, recent messages and the results the model reads, which can include a saved assessment's inputs. Leave the key empty to keep everything local.

## Settings

Settings come from environment variables or `.env` (see `.env.example`). Real environment variables win. Risk limits, the score scale and loss scenarios are in `config/risk_config.json`.

## Security

- Inputs are validated for type, range and size, and unknown borrower fields are rejected.
- Database access uses SQLAlchemy with bound parameters.
- The container runs without root rights. Compose publishes the port on the local machine only.
- **Missing:** sign-in, roles, rate limits, encryption at rest and a record of who viewed what. Add these before any shared use.
- `model.joblib` is a Python pickle, which can run code when loaded. Load only files you built or trust.
