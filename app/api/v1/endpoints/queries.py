#POST /query → poser une question au RAG
from fastapi import APIRouter, Depends, HTTPException, Response, status
from app.schemas.auth import UserCreate,UserLogin
from app.models.user import User
from app.db.session import get_db
from sqlalchemy.orm import Session
from app.api.deps import signJwt, get_current_user
from app.core.security import hash_password, verify_password
from sqlalchemy import or_

queryRouter = APIRouter()

@queryRouter.post("/query")
async def ask_question(question: str, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    """
    Endpoint pour poser une question au RAG
    
    Args:
        question: La question posée par l'utilisateur
        db: Session de la base de données
        current_user: L'utilisateur actuellement authentifié
    """
    if not current_user:
        raise HTTPException(status_code=401, detail="Unauthorized")

    
    # Pour l'instant, nous retournons une réponse factice
    response = f"Réponse factice pour la question: {question}"
    
    return {"question": question, "answer": response}