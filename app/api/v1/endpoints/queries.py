from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session
from datetime import datetime

from app.schemas.queries import QueryCreate, QueryResponse
from app.models.query import Query
from app.models.user import User
from app.db.session import get_db
from app.api.deps import get_current_user
from ml.scripts.rag_engine import query as rag_query

queryRouter = APIRouter()


@queryRouter.post("/query", response_model=QueryResponse, status_code=status.HTTP_200_OK)
async def ask_question(
    query_data: QueryCreate,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    """
    Post a question to the RAG system and save it to history.
    
    Args:
        query_data: Question from the user
        db: Database session
        current_user: Authenticated user
        
    Returns:
        QueryResponse with answer and latency
    """
    # Measure latency
    start_time = datetime.now()
    
    # Get RAG response
    rag_response = rag_query(query_data.question)
    
    answer_text = rag_response["answer"]
    # Calculate latency in milliseconds
    latency_ms = int((datetime.now() - start_time).total_seconds() * 1000)
    
    # Save to database
    db_query = Query(
        user_id=current_user.id,
        question=query_data.question,
        answer=answer_text,
        latency_ms=latency_ms,
        cluster=None  # Set this if you have clustering logic
    )
    
    db.add(db_query)
    db.commit()
    db.refresh(db_query)
    
    return QueryResponse(
        answer=answer_text,
        latency_ms=latency_ms
    )