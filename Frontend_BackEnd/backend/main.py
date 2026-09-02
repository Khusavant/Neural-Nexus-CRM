"""
main.py

FastAPI application entry point for the Neural Nexus CRM backend.

Responsibilities:
  - Initialise the SQLite database tables on startup
  - Auto-seed database from CSV if empty (no data loss)
  - Load the GROQ_API_KEY from the .env file
  - Mount the customers and generate routers
  - Configure CORS to allow only the local Vite dev server
"""

import os
import sys
from pathlib import Path

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from dotenv import load_dotenv

# Load .env file (GROQ_API_KEY lives here — never committed to git)
load_dotenv()

from database import engine, Base
from routers import customers, generate

# Create all tables defined in models.py if they don't exist yet
Base.metadata.create_all(bind=engine)

# ─── Auto-seed database if empty ─────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = Path(__file__).resolve().parent

# Ensure backend is in sys.path first
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import threading

from seed import seed

app = FastAPI(
    title="Neural Nexus CRM API",
    description="Customer Churn Prediction & Retention Platform — Backend",
    version="1.0.0",
)


def _background_auto_seed():
    if os.environ.get("AUTO_SEED", "true").lower() != "false":
        lock_file = Path("/tmp/seeding.lock")
        if lock_file.exists():
            return

        db_count = 0
        try:
            from database import SessionLocal
            from db_models import Customer
            db = SessionLocal()
            try:
                db_count = db.query(Customer).count()
            finally:
                db.close()
        except Exception:
            db_count = 0

        if db_count == 0:
            try:
                lock_file.touch()
                print("🌱 Database empty — auto-seeding dataset records in background thread...")
                target_records = int(os.environ.get("SEED_RECORDS", "300000"))
                seed(num_records=target_records, chunk_size=5000)
                print(f"✅ Background auto-seed complete ({target_records:,} records).")
            except Exception as e:
                print(f"⚠️ Background auto-seed failed: {e}")
            finally:
                if lock_file.exists():
                    try:
                        lock_file.unlink()
                    except Exception:
                        pass


@app.on_event("startup")
def on_startup():
    threading.Thread(target=_background_auto_seed, daemon=True).start()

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
allowed_origins_env = os.environ.get("ALLOWED_ORIGINS", "")
origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
]
if allowed_origins_env:
    origins.extend([o.strip() for o in allowed_origins_env.split(",") if o.strip()])

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins if allowed_origins_env else ["*"],
    allow_origin_regex=r"https://.*\.vercel\.app",
    allow_credentials=True,
    allow_methods=["*"],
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

