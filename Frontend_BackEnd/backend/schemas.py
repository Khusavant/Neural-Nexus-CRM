"""
schemas.py

Pydantic models for FastAPI request/response validation.
Keeps the API contract explicit and separate from the ORM layer.
"""

from pydantic import BaseModel
from typing import Optional, List


# ─── Customer (CRM list) ──────────────────────────────────────────────────────

class CustomerOut(BaseModel):
    customer_id: str
    name: str
    risk_tier: str
    churn_probability: float
    segment_name: str
    last_contacted_at: Optional[str] = None
    retention_status: str

    class Config:
        from_attributes = True  # allows building from SQLAlchemy ORM objects


class StatusUpdate(BaseModel):
    status: str
    # Allowed: "not_contacted" | "email_sent" | "call_scheduled" | "resolved"


# ─── Customer Context (prediction + SHAP + segment) ───────────────────────────

class Prediction(BaseModel):
    customer_id: str
    churn_probability: float
    risk_tier: str
    model_used: Optional[str] = "deep_learning"
    supervised_probability: Optional[float] = None
    supervised_risk_tier: Optional[str] = None
    deep_learning_probability: Optional[float] = None
    deep_learning_risk_tier: Optional[str] = None



class Factor(BaseModel):
    feature: str
    impact: float
    business_meaning: str


class Explanation(BaseModel):
    customer_id: str
    top_factors: List[Factor]


class Segment(BaseModel):
    id: int
    name: str
    description: str


class CustomerContext(BaseModel):
    prediction: Prediction
    explanation: Explanation
    segment: Segment


# ─── LLM Outputs ──────────────────────────────────────────────────────────────

class EmailContent(BaseModel):
    subject: str
    body: str


class EmailResponse(BaseModel):
    customer_id: str
    context_used: CustomerContext
    email: EmailContent


class CallScriptResponse(BaseModel):
    customer_id: str
    context_used: CustomerContext
    call_script: str  # bullet-point talking points as a single formatted string
