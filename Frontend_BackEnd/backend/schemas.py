"""
schemas.py

Pydantic models for FastAPI request/response validation.
Keeps the API contract explicit and separate from the ORM layer.
"""

from pydantic import BaseModel, Field
from typing import Optional, List, Literal


# ─── Customer (CRM list) ──────────────────────────────────────────────────────

class CustomerOut(BaseModel):
    customer_id: str
    name: str
    risk_tier: str
    churn_probability: float
    segment_name: str
    last_contacted_at: Optional[str] = None
    retention_status: str
    features_json: Optional[str] = None

    class Config:
        from_attributes = True  # allows building from SQLAlchemy ORM objects


class PaginatedCustomerResponse(BaseModel):
    items: List[CustomerOut]
    total: int
    page: int
    page_size: int
    total_pages: int


class CustomerStatsResponse(BaseModel):
    total: int
    high: int
    medium: int
    low: int
    not_contacted: int
    email_sent: int
    call_scheduled: int
    resolved: int
    at_risk_revenue_k: str
    top_risk_segment: str
    top_segment_pct: int
    engagement_rate: int
    avg_risk_score: str
    segments: List[dict] = []
    drivers: List[dict] = []




class StatusUpdate(BaseModel):
    status: str
    # Allowed: "not_contacted" | "email_sent" | "call_scheduled" | "resolved"


class NewCustomerCreate(BaseModel):
    name: str = Field(..., min_length=1, description="Customer full name")
    Gender: Literal["Male", "Female"]
    Age: int = Field(..., ge=18, le=100)
    MaritalStatus: Literal["Single", "Married", "Divorced"]
    Dependents: int = Field(..., ge=0)
    Occupation: Literal["Salaried", "Self-Employed", "Student", "Retired", "Unemployed"]
    IncomeGroup: Literal["Low", "Lower-Mid", "Upper-Mid", "High"]
    Education: Literal["High School", "Diploma", "Bachelor", "Master", "PhD"]
    Region: Literal["North", "South", "East", "West", "Central"]
    CityType: Literal["Urban", "Suburban", "Rural"]
    ContractType: Literal["Month-to-Month", "One Year", "Two Year"]
    PlanType: Literal["Prepaid", "Postpaid"]
    InternetType: Literal["None", "DSL", "Fiber", "5G"]
    MonthlyCharges: float = Field(..., ge=0.0)
    Tenure_Months: int = Field(1, ge=1)
    PaymentMethod: Literal["Credit Card", "Bank Transfer", "UPI", "Cash", "Debit Card"]
    AutoPay: Literal["Yes", "No"]
    VoicePlan: Literal["Yes", "No"]
    SMSPlan: Literal["Yes", "No"]
    OTTSubscription: Literal["Yes", "No"]
    InternationalCalling: Literal["Yes", "No"]
    FamilyPlan: Literal["Yes", "No"]
    CustomerSatisfactionScore: float = Field(4.0, ge=1.0, le=5.0)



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
