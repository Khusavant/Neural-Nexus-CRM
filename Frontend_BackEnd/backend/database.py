"""
database.py

SQLAlchemy engine + session factory for the Neural Nexus CRM.
Points at a local SQLite file (crm.db) so there's no external DB server needed.

Usage in FastAPI routes:
    from database import get_db
    def some_route(db: Session = Depends(get_db)): ...
"""

from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker

import os
from pathlib import Path

# DB URL: reads DATABASE_URL env var (PostgreSQL in production/cloud) or defaults to local SQLite
DB_PATH = Path(__file__).resolve().parent / "crm.db"
DATABASE_URL = os.environ.get("DATABASE_URL", f"sqlite:///{DB_PATH}")

# Render/Heroku provide URLs starting with "postgres://" -> fix to "postgresql://" for SQLAlchemy
if DATABASE_URL.startswith("postgres://"):
    DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql://", 1)

connect_args = {}
if DATABASE_URL.startswith("sqlite"):
    connect_args["check_same_thread"] = False

engine = create_engine(DATABASE_URL, connect_args=connect_args)


SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


def get_db():
    """FastAPI dependency — yields a DB session and always closes it."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
