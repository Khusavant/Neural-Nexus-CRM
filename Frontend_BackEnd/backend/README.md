# Neural Nexus CRM — Backend

FastAPI backend with SQLite database, real ML/DL model bridge, SHAP explainability, K-Means clustering, and Groq LLM integration.

## Tech Stack

| Layer | Choice |
|---|---|
| Framework | FastAPI |
| Database | SQLite (via SQLAlchemy ORM) |
| Models | XGBoost (`xgboost.pkl`), PyTorch MLP (`best_model.pt`), K-Means (`kmeans.pkl`) |
| Explainability | SHAP (`shap.TreeExplainer`) |
| LLM Generator | Groq API (`groq/compound-mini`) |
| Python | 3.10+ |

## Quick Setup Guide

Follow these steps to get the backend running locally:

### 1. Get a Free Groq API Key
- Go to [console.groq.com](https://console.groq.com)
- Sign up or log in
- Navigate to **API Keys** and click **Create API Key** *(free, takes ~2 minutes)*

### 2. Configure Environment Variables
```bash
cd Frontend_BackEnd/backend

# Copy environment template to .env
cp .env.example .env
```

Open `.env` in your editor and paste your API key:
```env
GROQ_API_KEY=your_actual_groq_key_here
USE_REAL_DATA=true
```

> **Security Note**: Never commit your real `.env` file — it's already gitignored, keep it that way.

### 3. Install Dependencies & Seed Database
```bash
# Install required Python packages
pip install -r requirements.txt

# Seed 10,000 dataset records into SQLite crm.db (1-to-1 sequential mapping)
python seed.py
```

### 4. Start the Backend Server
```bash
uvicorn main:app --reload
```

- API Base URL: **http://127.0.0.1:8000**
- Interactive Docs (Swagger): **http://127.0.0.1:8000/docs**

---

## API Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/` | Health check & model integration status |
| `GET` | `/customers` | List customers (`?limit=10000` for full dataset) |
| `GET` | `/customers/{id}/context` | Get prediction + SHAP explanation + K-Means segment |
| `POST` | `/customers/{id}/generate-email` | Generate personalized retention email via Groq LLM |
| `POST` | `/customers/{id}/generate-call-script` | Generate rep talking points via Groq LLM |
| `PATCH` | `/customers/{id}/status` | Update customer retention status |

---

## LLM Guardrails

Both retention email and call script generators enforce a single `APPROVED_OFFERS` list (defined in `llm_email_generator.py`). The LLM is strictly constrained to approved retention offers.
