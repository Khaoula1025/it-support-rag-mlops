from fastapi import APIRouter, Depends, Query as QueryParam, status, HTTPException
from sqlalchemy.orm import Session
from typing import List

from app.schemas.queries import QueryHistory, QueryRead
from app.models.query import Query
from app.models.user import User
from app.db.session import get_db
from app.api.deps import get_current_user

historyRouter = APIRouter()


@historyRouter.get("/history", response_model=List[QueryHistory], status_code=status.HTTP_200_OK)
async def get_query_history(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Retrieve user's query history (lightweight).
    
    Args:
        limit: Maximum number of results (1-100, default: 50)
        offset: Number of results to skip (default: 0)
        db: Database session
        current_user: Authenticated user
        
    Returns:
        List of query history entries
    """
    queries = db.query(Query).filter(
        Query.user_id == current_user.id
    ).order_by(
        Query.created_at.desc()
    ).all()
    
    return queries