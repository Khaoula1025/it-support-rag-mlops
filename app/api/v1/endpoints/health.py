from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from sqlalchemy import text

from app.db.session import get_db

router = APIRouter(tags=["Health"])

@router.get("/health")
def health_check(db: Session = Depends(get_db)): 
    """
    Health check endpoint.
    Used by:
    - Load balancers
    - Docker / K8s
    - Monitoring tools
    """
    # Simple DB ping
    db.execute(text("SELECT 1"))

    return {
        "status": "ok",
        "database": "up"
    }
