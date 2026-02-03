from pydantic import BaseModel, Field
from datetime import datetime
from typing import Optional


# -------------------------
# Base Schema
# -------------------------
class QueryBase(BaseModel):
    question: str = Field(..., min_length=1)


# -------------------------
# Create (Client -> API)
# -------------------------
class QueryCreate(QueryBase):
    """
    Used when a user sends a question.
    user_id should come from authentication (JWT),
    not from the request body.
    """
    pass


# -------------------------
# Internal Create (Server Side)
# -------------------------
class QueryCreateInternal(QueryBase):
    """
    Optional but strongly recommended.

    Used inside the service layer when you already know:
    - user_id
    - answer
    - latency
    - cluster
    """
    user_id: int
    answer: str
    cluster: Optional[int] = None
    latency_ms: Optional[int] = Field(default=None, ge=0)


# -------------------------
# Update Schema
# -------------------------
class QueryUpdate(BaseModel):
    """
    Useful if you:
    1. Save the question immediately
    2. Update later after LLM response
    """
    answer: Optional[str] = None
    cluster: Optional[int] = None
    latency_ms: Optional[int] = Field(default=None, ge=0)


# -------------------------
# Read (DB -> Client)
# -------------------------
class QueryRead(QueryBase):
    id: int
    user_id: int
    answer: str
    cluster: Optional[int]
    latency_ms: Optional[int]
    created_at: datetime

    class Config:
        from_attributes = True


# -------------------------
# Lightweight History Schema
# -------------------------
class QueryHistory(BaseModel):
    """
    Ideal for:
    GET /queries/history
    (faster responses, smaller payload)
    """
    id: int
    question: str
    created_at: datetime

    class Config:
        from_attributes = True


# -------------------------
# Query Response (Recommended)
# -------------------------
class QueryResponse(BaseModel):
    """
    Return this from /query instead of the full DB row.
    Keeps the API clean and focused.
    """
    answer: str
    latency_ms: int
