"""
routers/generate.py

LLM generation endpoints — email and call script.
Both use the real model context (prediction + SHAP + segment) and share
guardrails via the single APPROVED_OFFERS list in llm_email_generator.py.
"""

import json

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from database import get_db
from db_models import Customer
from schemas import EmailResponse, CallScriptResponse, CustomerContext

from mock_shap_data import get_full_customer_context
from llm_email_generator import generate_retention_email
from call_script_generator import generate_call_script

router = APIRouter(prefix="/customers", tags=["generate"])


def _get_customer_or_404(customer_id: str, db: Session) -> Customer:
    customer = db.query(Customer).filter(Customer.customer_id == customer_id).first()
    if not customer:
        raise HTTPException(status_code=404, detail=f"Customer '{customer_id}' not found.")
    return customer



def _get_customer_features(customer: Customer) -> dict:
    if customer.features_json:
        return json.loads(customer.features_json)
    return {"customer_id": customer.customer_id}


@router.post("/{customer_id}/generate-email", response_model=EmailResponse)
def generate_email(customer_id: str, db: Session = Depends(get_db)):
    """
    Generates a personalised retention email via Groq LLM using real customer SHAP context.
    The LLM is constrained to only offer items from APPROVED_OFFERS.
    """
    customer = _get_customer_or_404(customer_id, db)
    features = _get_customer_features(customer)
    context = get_full_customer_context(
        customer_id,
        churn_probability=customer.churn_probability,
        risk_tier=customer.risk_tier,
        segment_name=customer.segment_name,
        customer_features=features,
    )
    context["customer_name"] = customer.name

    try:
        email = generate_retention_email(context)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=502, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail=f"Groq API connection error: {str(e)}"
        )

    return {
        "customer_id": customer_id,
        "context_used": context,
        "email": email,
    }


@router.post("/{customer_id}/generate-call-script", response_model=CallScriptResponse)
def generate_call_script_endpoint(customer_id: str, db: Session = Depends(get_db)):
    """
    Generates a spoken retention call script via Groq LLM using real customer SHAP context.
    """
    customer = _get_customer_or_404(customer_id, db)
    features = _get_customer_features(customer)
    context = get_full_customer_context(
        customer_id,
        churn_probability=customer.churn_probability,
        risk_tier=customer.risk_tier,
        segment_name=customer.segment_name,
        customer_features=features,
    )
    context["customer_name"] = customer.name

    try:
        script = generate_call_script(context)
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=502, detail=str(e))
    except Exception as e:
        raise HTTPException(
            status_code=502,
            detail=f"Groq API connection error: {str(e)}"
        )

    return {
        "customer_id": customer_id,
        "context_used": context,
        "call_script": script,
    }


@router.post("/executive-insight")
def generate_executive_insight_endpoint(body: dict):
    """
    Generates a live AI Executive Churn Assessment via Groq LLM using aggregated CRM database metrics.
    """
    import os
    from openai import OpenAI

    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise HTTPException(status_code=503, detail="GROQ_API_KEY environment variable not set.")

    model = os.environ.get("GROQ_MODEL", "groq/compound-mini")
    client = OpenAI(api_key=api_key, base_url="https://api.groq.com/openai/v1")

    total = body.get("total", 10000)
    high_pct = body.get("highPct", 0)
    high_count = body.get("highCount", 0)
    at_risk_rev = body.get("atRiskRevenue", "0")
    top_segment = body.get("topSegment", "High-Value Enterprise")

    prompt = f"""You are an AI retention analyst for a telecom company.
Based on our active CRM database metrics:
- Total Database Size: {total:,} accounts
- High Risk Churn Profile: {high_pct}% ({high_count:,} accounts)
- At-Risk Recurring Revenue: ${at_risk_rev}K/month
- Primary At-Risk Customer Segment: {top_segment}

Provide a concise, 2-sentence executive assessment highlighting the financial revenue at risk and recommending an immediate retention strategy. Return ONLY plain text."""

    try:
        response = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a concise executive telecom analyst."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=150,
        )
        insight_text = response.choices[0].message.content.strip()
        return {"insight": insight_text}
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Groq API connection error: {str(e)}")

