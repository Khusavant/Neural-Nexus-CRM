"""
routers/customers.py

Handles all customer-related API routes:
  GET  /customers               → list all from DB, ordered by churn_probability desc
  GET  /customers/{id}/context  → real SHAP + segment context for the detail view
  PATCH /customers/{id}/status  → update retention_status + last_contacted_at
"""

import json
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from database import get_db
from db_models import Customer
from schemas import CustomerOut, StatusUpdate, CustomerContext, NewCustomerCreate

from mock_shap_data import get_full_customer_context

router = APIRouter(prefix="/customers", tags=["customers"])

ALLOWED_STATUSES = {"not_contacted", "email_sent", "call_scheduled", "resolved"}

DEFAULT_CUSTOMER_FEATURES = {
    # Usage & Activity
    "MonthlyCallMinutes": 200.0,
    "MonthlySMS": 30.0,
    "MonthlyDataUsageGB": 10.0,
    "PeakHourUsagePct": 35.0,
    "RoamingUsageMinutes": 0.0,
    "InternationalCallsCount": 0,
    "NightUsagePct": 15.0,
    "WeekendUsagePct": 25.0,
    "AvgSessionDurationMin": 15.0,
    "ActiveDaysPerMonth": 20,
    "MobileAppSessionsPerMonth": 5,
    "WebsiteLoginFrequency": 3,
    # Payment & Financial History
    "LatePaymentsCount": 0,
    "OutstandingBalance": 0.0,
    "DiscountReceivedPct": 0.0,
    "RechargeFrequency": 1,
    "LastRechargeAmount": 65.0,
    "PaymentDelayDays": 0,
    # Support & Complaints
    "BillingComplaintsCount": 0,
    "NumComplaints": 0,
    "ComplaintResolutionTimeHrs": 0.0,
    "SupportCallsCount": 0,
    "TicketEscalationsCount": 0,
    # Network Quality SLA
    "AvgSignalStrengthPct": 85.0,
    "CallDropRatePct": 1.0,
    "NetworkDowntimeHrs": 0.5,
    "AvgInternetSpeedMbps": 50.0,
    "CoverageRating": 4.0,
    # Loyalty & Marketing
    "LoyaltyProgramMember": "No",
    "RewardPoints": 0.0,
    "ReferralCount": 0,
    "MarketingEmailOpenRatePct": 20.0,
    "PromotionAcceptance": "No",
}


def _generate_new_customer_id(db: Session) -> str:
    rows = db.query(Customer.customer_id).filter(Customer.customer_id.like("CUST-%")).all()
    max_num = 0
    for (cid,) in rows:
        try:
            num = int(cid.split("-")[1])
            if num > max_num:
                max_num = num
        except (IndexError, ValueError):
            pass
    return f"CUST-{max_num + 1:05d}"



@router.get("", response_model=list[CustomerOut])
def list_customers(limit: int = 100, offset: int = 0, db: Session = Depends(get_db)):
    """
    Return customers ordered by churn probability (highest risk first).
    Defaults to limit=100 for API safety when called without parameters.
    Pass limit=10000 to fetch full dataset records.
    """
    query = db.query(Customer).order_by(Customer.churn_probability.desc())
    if limit is not None:
        query = query.offset(offset).limit(limit)
    return query.all()


@router.post("", response_model=CustomerContext, status_code=201)
def create_customer(body: NewCustomerCreate, db: Session = Depends(get_db)):
    """
    Create a new customer, fill defaults, run real ML/DL prediction pipeline
    (XGBoost risk, K-Means segment, SHAP explanation), save to crm.db, and return CustomerContext.
    """
    customer_id = _generate_new_customer_id(db)

    user_dict = body.model_dump() if hasattr(body, "model_dump") else body.dict()
    features_dict = DEFAULT_CUSTOMER_FEATURES.copy()
    features_dict.update(user_dict)
    features_dict["LastRechargeAmount"] = float(user_dict.get("MonthlyCharges", 65.0))
    features_dict["customer_id"] = customer_id

    # Run real prediction + SHAP + segment inference
    context = get_full_customer_context(
        customer_id=customer_id,
        customer_features=features_dict,
        model_type="supervised",
    )

    new_customer = Customer(
        customer_id=customer_id,
        name=body.name,
        risk_tier=context["prediction"]["risk_tier"],
        churn_probability=context["prediction"]["churn_probability"],
        segment_name=context["segment"]["name"],
        last_contacted_at=None,
        retention_status="not_contacted",
        features_json=json.dumps(features_dict),
    )
    db.add(new_customer)
    db.commit()
    db.refresh(new_customer)

    return context




@router.get("/{customer_id}/context", response_model=CustomerContext)
def get_customer_context(customer_id: str, db: Session = Depends(get_db)):
    """
    Return full churn context for one customer:
      real prediction (probability + risk tier) + real SHAP explanation + real segment.
    """
    customer = db.query(Customer).filter(Customer.customer_id == customer_id).first()
    if not customer:
        raise HTTPException(status_code=404, detail=f"Customer '{customer_id}' not found.")

    customer_features = json.loads(customer.features_json) if customer.features_json else {"customer_id": customer_id}

    context = get_full_customer_context(
        customer_id,
        churn_probability=customer.churn_probability,
        risk_tier=customer.risk_tier,
        segment_name=customer.segment_name,
        customer_features=customer_features,
    )
    return context



@router.patch("/{customer_id}/status", response_model=CustomerOut)
def update_customer_status(
    customer_id: str,
    body: StatusUpdate,
    db: Session = Depends(get_db),
):
    """
    Update a customer's retention_status after a rep takes action.
    Also stamps last_contacted_at with the current UTC time.
    """
    if body.status not in ALLOWED_STATUSES:
        raise HTTPException(
            status_code=422,
            detail=f"Invalid status '{body.status}'. Allowed: {sorted(ALLOWED_STATUSES)}",
        )

    customer = db.query(Customer).filter(Customer.customer_id == customer_id).first()
    if not customer:
        raise HTTPException(status_code=404, detail=f"Customer '{customer_id}' not found.")

    customer.retention_status = body.status
    customer.last_contacted_at = datetime.now(timezone.utc).isoformat()
    db.commit()
    db.refresh(customer)
    return customer
