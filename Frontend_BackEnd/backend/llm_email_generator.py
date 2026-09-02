"""
llm_email_generator.py

Purpose
-------
Takes a customer's churn prediction + SHAP explanation + segment
(see mock_shap_data.py) and generates a personalized retention email
using an LLM served via Groq.

Why Groq:
- OpenAI-compatible API, so the `openai` Python client works directly
  just by pointing base_url at Groq — easy to swap providers later
  without rewriting this module.
- Very low inference latency, which matters for a dashboard that feels
  responsive rather than "wait 10 seconds for an email."

Design decisions worth defending to a mentor:
1. GUARDRAILS: the model is only allowed to choose from a fixed list of
   pre-approved retention offers (APPROVED_OFFERS below). It is
   explicitly instructed not to invent discounts, prices, or promises.
   This mirrors a real production concern — you never let an LLM freely
   promise things a business hasn't approved.
2. GROUNDING: the prompt injects the actual SHAP factors and segment,
   so the email references specific, real reasons for that customer's
   risk instead of generic "we miss you" copy.
3. STRUCTURED OUTPUT: the model is asked to return JSON (subject + body)
   so the backend/frontend can render it reliably instead of parsing
   free-form text.
"""

import os
import json
import re
from openai import OpenAI


# Fixed, business-approved retention offers. The LLM picks from this
# list based on context — it does not invent its own.
APPROVED_OFFERS = [
    "10% discount on monthly bill for 6 months",
    "Free Tech Support add-on for 3 months",
    "Free upgrade to Online Security bundle for 3 months",
    "Loyalty discount for switching to a 1-year contract",
    "One month of service free as a loyalty credit",
]

SYSTEM_PROMPT = """You are a customer retention email writer for Neural Nexus Telecom.

Rules you must follow strictly:
1. Only recommend offers from this approved list, exactly as written — never invent
   a discount, price, or promise that is not in this list:
   {offers}
2. Reference the customer's specific churn risk factors naturally in the email —
   do not write a generic "we miss you" message.
3. Keep the tone warm, respectful, and non-desperate. Do not sound like a spam email.
4. Keep the email under 150 words.
5. Return ONLY valid JSON in this exact shape, nothing else, no markdown fences:
   {{"subject": "...", "body": "..."}}
6. NEVER include bracketed placeholders like [Company], [Your Name], [Customer Name], [Representative], [Company Name]. Always write complete, polished text referencing "Neural Nexus Telecom" and "your dedicated retention representative".
"""

USER_PROMPT_TEMPLATE = """Customer context:
- Customer name: {customer_name}
- Churn probability: {churn_probability}
- Risk tier: {risk_tier}
- Customer segment: {segment_name} ({segment_description})
- Top reasons this customer may be at risk:
{factors}

Write a personalized retention email for this customer using the rules provided. Address the customer by name if greeting them. Do not use bracketed placeholders.
"""


def _build_user_prompt(context: dict) -> str:
    factors_lines = []
    for f in context["explanation"]["top_factors"]:
        direction = "increasing" if f["impact"] > 0 else "reducing"
        factors_lines.append(f"  - {f['business_meaning']} ({direction} risk)")

    return USER_PROMPT_TEMPLATE.format(
        customer_name=context.get("customer_name", "Valued Customer"),
        churn_probability=context["prediction"]["churn_probability"],
        risk_tier=context["prediction"]["risk_tier"],
        segment_name=context["segment"]["name"],
        segment_description=context["segment"]["description"],
        factors="\n".join(factors_lines),
    )


def clean_all_placeholders(text: str, name: str = "Valued Customer") -> str:
    if not text:
        return text
    first_name = name.split()[0] if name else "Valued Customer"
    full_name = name if name else "Valued Customer"

    text = re.sub(r'\[(?:Your |My |Our |The )?(?:Company|Telecom|Organization|Brand)(?: Name)?\]', 'Neural Nexus Telecom', text, flags=re.IGNORECASE)
    text = re.sub(r'\[Company\]', 'Neural Nexus Telecom', text, flags=re.IGNORECASE)
    text = re.sub(r'\[Company Name\]', 'Neural Nexus Telecom', text, flags=re.IGNORECASE)
    text = re.sub(r'\[(?:Your |My |Rep |Representative )?(?:Name|Sender|Agent|Title)\]', 'your dedicated retention representative', text, flags=re.IGNORECASE)
    text = re.sub(r'\[Customer\'s Name\]', full_name + "'s", text, flags=re.IGNORECASE)
    text = re.sub(r'\[Customer Name\]', full_name, text, flags=re.IGNORECASE)
    text = re.sub(r'\[Customer\]', full_name, text, flags=re.IGNORECASE)
    text = re.sub(r'\[Name\]', first_name, text, flags=re.IGNORECASE)

    def _catchall(match):
        inner = match.group(1).lower()
        if 'company' in inner: return 'Neural Nexus Telecom'
        if 'name' in inner or 'rep' in inner or 'agent' in inner: return 'your retention representative'
        if 'customer' in inner: return full_name
        return ''

    text = re.sub(r'\[([A-Za-z0-9\s/_\-\'\"]{2,40})\]', lambda m: _catchall(m), text)
    return text


def generate_retention_email(context: dict, model: str = None) -> dict:
    """
    context: output of get_full_customer_context() with real model predictions,
             SHAP explanations, and K-Means segment data.

    Returns: {"subject": str, "body": str}
    """
    if model is None:
        model = os.environ.get("GROQ_MODEL", "groq/compound-mini")
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY environment variable not set. "
            "Get a key from https://console.groq.com and set it before calling this function."
        )

    client = OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1",
    )

    system_prompt = SYSTEM_PROMPT.format(
        offers="\n".join(f"- {o}" for o in APPROVED_OFFERS)
    )
    user_prompt = _build_user_prompt(context)

    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.7,  # some warmth/variation, but not wildly creative
        max_tokens=300,
    )

    raw_output = response.choices[0].message.content.strip()

    # Basic guardrail: model was told to return only JSON. Strip accidental
    # markdown fences if the model adds them anyway (common LLM quirk).
    if raw_output.startswith("```"):
        raw_output = raw_output.strip("`")
        if raw_output.startswith("json"):
            raw_output = raw_output[4:].strip()

    try:
        email = json.loads(raw_output)
    except json.JSONDecodeError:
        raise ValueError(f"Model did not return valid JSON. Raw output:\n{raw_output}")

    if "subject" not in email or "body" not in email:
        raise ValueError(f"Model JSON missing required keys. Got: {email}")

    c_name = context.get("customer_name")
    email["subject"] = clean_all_placeholders(email["subject"], c_name)
    email["body"] = clean_all_placeholders(email["body"], c_name)

    return email

    return email


if __name__ == "__main__":
    # Demo: wire mock data straight into the email generator.
    from mock_shap_data import get_full_customer_context

    context = get_full_customer_context("CUST-1042")
    print("Customer context:")
    print(json.dumps(context, indent=2))

    print("\nGenerating email...")
    email = generate_retention_email(context)
    print(f"\nSubject: {email['subject']}\n\n{email['body']}")
