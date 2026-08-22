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
from models import Customer
from schemas import CustomerOut, StatusUpdate, CustomerContext
from mock_shap_data import get_full_customer_context

router = APIRouter(prefix="/customers", tags=["customers"])

ALLOWED_STATUSES = {"not_contacted", "email_sent", "call_scheduled", "resolved"}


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
