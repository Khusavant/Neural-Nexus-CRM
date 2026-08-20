"""
fastapi_app.py
---------------
Example of importing this module directly into FastAPI, per the project
requirement. Not wired into Frontend_BackEnd/ automatically (that folder
currently only has a README — no existing FastAPI app to attach to), but
this shows exactly how to do it once one exists: mount this router, or
copy the two route functions into the real app.

    GET  /explain/global?model=xgboost
    POST /explain/local   {"model": "xgboost", "customer_index": 17}

Run standalone for local testing:
    uvicorn fastapi_app:app --reload
"""

from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from analysis.global_explanation import get_global_feature_importance
from analysis.local_explanation import explain_prediction
from utils.exceptions import ShapLayerError

app = FastAPI(title="Churn Explainability API")


class LocalExplainRequest(BaseModel):
    model: str = "xgboost"
    customer_index: Optional[int] = None
    customer: Optional[dict] = None  # raw feature dict, alternative to customer_index


@app.get("/explain/global")
def explain_global(model: str = "xgboost", sample_size: Optional[int] = None):
    try:
        df = get_global_feature_importance(model, sample_size=sample_size)
    except ShapLayerError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return {"model": model, "global_feature_importance": df.to_dict(orient="records")}


@app.post("/explain/local")
def explain_local(req: LocalExplainRequest):
    try:
        if req.customer is not None:
            import pandas as pd
            customer_df = pd.DataFrame([req.customer])
            result = explain_prediction(req.model, customer=customer_df)
        elif req.customer_index is not None:
            result = explain_prediction(req.model, customer_index=req.customer_index)
        else:
            raise HTTPException(status_code=422, detail="Provide either customer_index or customer.")
    except ShapLayerError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return result
