from __future__ import annotations

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

app = FastAPI(title="Sink API")


class Record(BaseModel):
    source_id: int | None = None
    title: str
    status: str


class RecordsPayload(BaseModel):
    records: list[Record] = Field(default_factory=list)
    prompt: str | None = None


class RecordsResponse(BaseModel):
    count: int
    records: list[Record]


DATABASE: list[Record] = []


@app.get("/health")
def health() -> dict[str, str]:
    """Simple health endpoint for the sink service."""
    return {"status": "ok"}


@app.get("/records", response_model=RecordsResponse)
def list_records() -> RecordsResponse:
    """Return all stored records."""
    return RecordsResponse(count=len(DATABASE), records=DATABASE)


@app.post("/records", response_model=RecordsResponse, status_code=201)
def ingest_records(payload: RecordsPayload) -> RecordsResponse:
    """Store records sent by the orchestrator."""
    if not payload.records:
        raise HTTPException(status_code=400, detail="No records supplied")

    DATABASE.extend(payload.records)
    return RecordsResponse(count=len(payload.records), records=payload.records)
