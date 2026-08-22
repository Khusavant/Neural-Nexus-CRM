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

from pathlib import Path

# SQLite file lives next to main.py inside backend/
DB_PATH = Path(__file__).resolve().parent / "crm.db"
DATABASE_URL = f"sqlite:///{DB_PATH}"


engine = create_engine(
    DATABASE_URL,
    # Required for SQLite — prevents "check_same_thread" error when FastAPI
    # runs multiple threads per request.
    connect_args={"check_same_thread": False},
)

SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()


def get_db():
    """FastAPI dependency — yields a DB session and always closes it."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
