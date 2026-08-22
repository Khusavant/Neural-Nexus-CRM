# Neural Nexus CRM — Backend

FastAPI backend with SQLite database and Groq LLM integration.

## Tech Stack

| Layer | Choice |
|---|---|
| Framework | FastAPI |
| Database | SQLite (via SQLAlchemy ORM) |
| LLM | Groq (`llama-3.3-70b-versatile`) via OpenAI-compatible client |
| Python | 3.10+ |

## First-Time Setup

```bash
cd Frontend_BackEnd/backend

# 1. Create and activate a virtual environment
python3 -m venv venv
source venv/bin/activate        # Linux/macOS
# venv\Scripts\activate         # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Set your Groq API key
cp .env.example .env
# Edit .env and paste your real GROQ_API_KEY
# Get a free key at https://console.groq.com

# 4. Seed the database (creates crm.db with 20 mock customers)
python seed.py

# 5. Start the server
uvicorn main:app --reload
```

The API will be available at **http://127.0.0.1:8000**

Interactive docs: **http://127.0.0.1:8000/docs**

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/customers` | List all customers (sorted by churn probability) |
| `GET` | `/customers/{id}/context` | Get prediction + SHAP explanation + segment |
| `POST` | `/customers/{id}/generate-email` | Generate retention email via Groq |
| `POST` | `/customers/{id}/generate-call-script` | Generate call script via Groq |
| `PATCH` | `/customers/{id}/status` | Update retention status |

## LLM Guardrails

Both the email and call script generators share a single `APPROVED_OFFERS` list
(defined in `llm_email_generator.py`). The LLM is explicitly instructed to
only reference items from this list — it cannot invent its own discounts or promises.

## Connecting to the Frontend

The frontend Vite dev server runs on `http://localhost:5173`.
CORS is locked to that origin in `main.py` — do not widen it to `*`.

## Re-seeding

```bash
python seed.py   # safe to run multiple times — clears and reinserts
```

## Notes

- `crm.db` is gitignored — it lives only on your local machine.
- When Rutvik/Divya's real model artifacts are ready, swap `get_full_customer_context()`
  in `mock_shap_data.py` for real model inference — no other files need to change.
