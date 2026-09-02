"""
models.py

SQLAlchemy ORM model for the customers table in crm.db.
This is the CRM record for each customer — it stores the prediction
outputs (risk tier, churn probability) alongside CRM-specific state
(retention_status, last_contacted_at) that the reps update after acting.
"""

from sqlalchemy import Column, String, Float, Text, Index
from database import Base


class Customer(Base):
    __tablename__ = "customers"

    customer_id = Column(String, primary_key=True, index=True)
    name = Column(String, nullable=False, index=True)
    risk_tier = Column(String, nullable=False, index=True)          # "High" | "Medium" | "Low"
    churn_probability = Column(Float, nullable=False, index=True)
    segment_name = Column(String, nullable=False, index=True)
    last_contacted_at = Column(String, nullable=True)   # ISO datetime string, nullable
    retention_status = Column(
        String,
        nullable=False,
        default="not_contacted",
        index=True,
    )
    # Allowed values: "not_contacted" | "email_sent" | "call_scheduled" | "resolved"
    features_json = Column(Text, nullable=True)  # Real dataset customer features stored as JSON string

    __table_args__ = (
        Index("idx_risk_churn", "risk_tier", "churn_probability"),
        Index("idx_retention_churn", "retention_status", "churn_probability"),
    )

