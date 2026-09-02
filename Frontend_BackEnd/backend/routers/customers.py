"""
routers/customers.py

Handles all customer-related API routes:
  GET  /customers               → list all from DB, ordered by churn_probability desc
  GET  /customers/{id}/context  → real SHAP + segment context for the detail view
  PATCH /customers/{id}/status  → update retention_status + last_contacted_at
"""

import json
import math
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session
from sqlalchemy import func, or_

from database import get_db
from db_models import Customer
from schemas import (
    CustomerOut,
    StatusUpdate,
    CustomerContext,
    NewCustomerCreate,
    PaginatedCustomerResponse,
    CustomerStatsResponse,
)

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


from sqlalchemy.orm import Session, defer

@router.get("", response_model=PaginatedCustomerResponse)
def list_customers(
    page: int = Query(1, ge=1, description="Page number (1-indexed)"),
    page_size: int = Query(100, ge=1, le=50000, description="Page size"),
    search: Optional[str] = Query(None, description="Search by customer name or ID"),
    risk_tier: Optional[str] = Query(None, description="Filter by risk tier (High, Medium, Low)"),
    segment_name: Optional[str] = Query(None, description="Filter by segment name"),
    retention_status: Optional[str] = Query(None, description="Filter by retention status"),
    sort_by: str = Query("churn_probability", description="Column to sort by"),
    sort_order: str = Query("desc", description="Sort direction ('asc' or 'desc')"),
    db: Session = Depends(get_db),
):
    """
    Return paginated customers with server-side search, filtering, and sorting.
    Defaults to 100 customers per page. Defers loading heavy JSON features for maximum speed.
    """
    query = db.query(Customer).options(defer(Customer.features_json))

    if search and search.strip():
        s_val = search.strip()
        if s_val.upper().startswith("CUST-"):
            query = query.filter(Customer.customer_id == s_val.upper())
        else:
            pattern = f"%{s_val}%"
            query = query.filter(
                or_(
                    Customer.name.like(pattern),
                    Customer.customer_id.like(pattern),
                )
            )

    if risk_tier and risk_tier.lower() != "all":
        tier_normalized = risk_tier.capitalize()
        query = query.filter(Customer.risk_tier == tier_normalized)

    if segment_name and segment_name.lower() != "all":
        query = query.filter(Customer.segment_name == segment_name)

    if retention_status and retention_status.lower() != "all":
        query = query.filter(Customer.retention_status == retention_status)

    total = query.count()

    valid_sort_fields = {
        "customer_id": Customer.customer_id,
        "name": Customer.name,
        "risk_tier": Customer.risk_tier,
        "churn_probability": Customer.churn_probability,
        "segment_name": Customer.segment_name,
        "retention_status": Customer.retention_status,
        "last_contacted_at": Customer.last_contacted_at,
    }
    sort_col = valid_sort_fields.get(sort_by, Customer.churn_probability)
    if sort_order.lower() == "asc":
        query = query.order_by(sort_col.asc())
    else:
        query = query.order_by(sort_col.desc())

    offset = (page - 1) * page_size
    items = query.offset(offset).limit(page_size).all()
    total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 1

    return PaginatedCustomerResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


@router.get("/stats", response_model=CustomerStatsResponse)
def get_customer_stats(db: Session = Depends(get_db)):
    """
    Return global aggregate statistics across the full customer database
    using indexed GROUP BY queries for maximum performance on 300,000 rows.
    """
    total = db.query(Customer).count()
    if total == 0:
        return CustomerStatsResponse(
            total=0, high=0, medium=0, low=0,
            not_contacted=0, email_sent=0, call_scheduled=0, resolved=0,
            at_risk_revenue_k="0.0", top_risk_segment="None",
            top_segment_pct=0, engagement_rate=0, avg_risk_score="0.0"
        )

    # Fast indexed GROUP BY aggregation across 300k rows
    risk_counts = dict(db.query(Customer.risk_tier, func.count(Customer.customer_id)).group_by(Customer.risk_tier).all())
    status_counts = dict(db.query(Customer.retention_status, func.count(Customer.customer_id)).group_by(Customer.retention_status).all())

    high = risk_counts.get("High", 0) + risk_counts.get("high", 0)
    medium = risk_counts.get("Medium", 0) + risk_counts.get("medium", 0)
    low = risk_counts.get("Low", 0) + risk_counts.get("low", 0)

    not_contacted = status_counts.get("not_contacted", 0)
    email_sent = status_counts.get("email_sent", 0)
    call_scheduled = status_counts.get("call_scheduled", 0)
    resolved = status_counts.get("resolved", 0)

    # Fast tuple query (uses B-Tree index idx_risk_churn)
    high_rows = db.query(Customer.churn_probability, Customer.features_json, Customer.segment_name)\
                  .filter(Customer.risk_tier == "High").limit(2500).all()
    
    raw_at_risk_rev = 0.0
    segment_counts = {}
    complaint_cnt = 0
    csat_cnt = 0
    mtm_cnt = 0
    tenure_cnt = 0

    for prob, f_json, seg_name in high_rows:
        mc = 65.0
        if f_json:
            try:
                parsed = json.loads(f_json)
                if "MonthlyCharges" in parsed:
                    mc = float(parsed["MonthlyCharges"])
                if float(parsed.get("NumComplaints", 0)) > 0 or float(parsed.get("BillingComplaintsCount", 0)) > 0:
                    complaint_cnt += 1
                if float(parsed.get("CustomerSatisfactionScore", 5.0)) <= 3.0:
                    csat_cnt += 1
                if parsed.get("ContractType") == "Month-to-Month":
                    mtm_cnt += 1
                if float(parsed.get("Tenure_Months", 12)) < 12:
                    tenure_cnt += 1
            except Exception:
                pass
        raw_at_risk_rev += mc * (prob or 0.0)

        seg = seg_name or "Standard"
        segment_counts[seg] = segment_counts.get(seg, 0) + 1

    top_risk_segment = "Standard"
    max_count = 0
    for seg, cnt in segment_counts.items():
        if cnt > max_count:
            max_count = cnt
            top_risk_segment = seg

    # Scale total estimated at-risk revenue based on high risk count ratio
    high_sample_count = max(1, len(high_rows))
    scale_factor = high / high_sample_count if high_sample_count > 0 else 1.0
    scaled_at_risk_rev = raw_at_risk_rev * scale_factor


    h_total = max(1, len(high_rows))
    drivers_list = [
        {"label": "Customer complaints & support escalations", "pct": round((complaint_cnt / h_total) * 100, 1)},
        {"label": "Low satisfaction rating (CSAT ≤ 3.0)", "pct": round((csat_cnt / h_total) * 100, 1)},
        {"label": "Lack of long-term contract (Month-to-Month)", "pct": round((mtm_cnt / h_total) * 100, 1)},
        {"label": "Short customer tenure (<12 months)", "pct": round((tenure_cnt / h_total) * 100, 1)},
    ]
    drivers_list.sort(key=lambda x: x["pct"], reverse=True)

    top_segment_pct = round((max_count / h_total) * 100) if h_total > 0 else 0
    contacted_count = total - not_contacted
    engagement_rate = round((contacted_count / total) * 100) if total > 0 else 0
    avg_score_query = db.query(func.avg(Customer.churn_probability)).scalar()

    avg_risk_score = f"{((avg_score_query or 0.0) * 100):.1f}"

    # Query real segment breakdown across all DB customer rows
    seg_query = db.query(Customer.segment_name, func.count(Customer.customer_id))\
                  .group_by(Customer.segment_name).all()

    segments_list = []
    for seg_name, cnt in sorted(seg_query, key=lambda x: x[1], reverse=True):
        if seg_name:
            pct = round((cnt / total) * 100, 1) if total > 0 else 0.0
            segments_list.append({
                "name": seg_name,
                "count": cnt,
                "pct": pct
            })

    return CustomerStatsResponse(
        total=total,
        high=high,
        medium=medium,
        low=low,
        not_contacted=not_contacted,
        email_sent=email_sent,
        call_scheduled=call_scheduled,
        resolved=resolved,
        at_risk_revenue_k=f"{(scaled_at_risk_rev / 1000):.1f}",
        top_risk_segment=top_risk_segment,
        top_segment_pct=top_segment_pct,
        engagement_rate=engagement_rate,
        avg_risk_score=avg_risk_score,
        segments=segments_list,
        drivers=drivers_list,
    )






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
