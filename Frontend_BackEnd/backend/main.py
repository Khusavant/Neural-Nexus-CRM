"""
main.py

FastAPI application entry point for the Neural Nexus CRM backend.

Responsibilities:
  - Initialise the SQLite database tables on startup
  - Load the GROQ_API_KEY from the .env file
  - Mount the customers and generate routers
  - Configure CORS to allow only the local Vite dev server
"""

import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

# Load .env file (GROQ_API_KEY lives here — never committed to git)
load_dotenv()

from database import engine, Base
from routers import customers, generate

# Create all tables defined in models.py if they don't exist yet
Base.metadata.create_all(bind=engine)

from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

app = FastAPI(
    title="Neural Nexus CRM API",
    description="Customer Churn Prediction & Retention Platform — Backend",
    version="1.0.0",
)

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc: RequestValidationError):
    errors = exc.errors()
    formatted_errors = []
    for err in errors:
        loc_parts = [str(x) for x in err.get("loc", []) if str(x) != "body"]
        loc = " -> ".join(loc_parts) if loc_parts else "field"
        msg = err.get("msg", "Invalid value")
        formatted_errors.append(f"[{loc}]: {msg}")
    error_msg = "; ".join(formatted_errors)
    return JSONResponse(
        status_code=400,
        content={"detail": f"Validation Error: {error_msg}"},
    )


# ─── CORS ─────────────────────────────────────────────────────────────────────
# Locked to the Vite dev server only. Do NOT widen to "*" — that would expose
# the API to any origin once deployed.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH"],
    allow_headers=["*"],
)

# ─── Routers ──────────────────────────────────────────────────────────────────
app.include_router(customers.router)
app.include_router(generate.router)



@app.get("/", tags=["health"])
def health_check():
    use_real = os.environ.get("USE_REAL_DATA", "false").lower() == "true"
    groq_key_set = bool(os.environ.get("GROQ_API_KEY"))
    return {
        "status": "ok",
        "service": "Neural Nexus CRM API",
        "integration": {
            "use_real_data": use_real,
            "groq_api_configured": groq_key_set,
            "default_serving_model": "XGBoost Classifier (supervised, ~35ms latency)",
            "available_models": {
                "supervised_model": "XGBoost Classifier (xgboost.pkl)",
                "deep_learning_model": "PyTorch ChurnMLP (best_model.pt)",
                "unsupervised_model": "K-Means Clustering (kmeans.pkl)",
            },
            "database": "SQLite crm.db",
        }
    }

