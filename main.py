"""FraudShield AI v2 API. Phase 1 skeleton: canonical schema only; scoring arrives in Phase 3."""
import logging

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from config import settings
from schema import TransactionEvent

logging.basicConfig(level=settings.LOG_LEVEL, format="%(asctime)s %(name)s %(levelname)s %(message)s")
logger = logging.getLogger("fraudshield.api")

app = FastAPI(title="FraudShield AI", version="2.0.0")
app.add_middleware(CORSMiddleware, allow_origins=settings.CORS_ORIGINS, allow_methods=["*"], allow_headers=["*"])


@app.get("/health")
def health():
    return {"status": "ok", "scoring_engine": "not_built"}


@app.post("/api/v1/analyze")
def analyze(event: TransactionEvent):
    raise HTTPException(status_code=503, detail="scoring engine not available yet")


if __name__ == "__main__":
    uvicorn.run("main:app", host=settings.HOST, port=settings.PORT, reload=settings.DEBUG)
