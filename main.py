"""
Root entry point for Render / Cloud deployment.
Exposes FastAPI 'app' from Frontend_BackEnd/backend/main.py.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKEND_DIR = ROOT / "Frontend_BackEnd" / "backend"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import Frontend_BackEnd.backend.main as backend_main

app = backend_main.app
