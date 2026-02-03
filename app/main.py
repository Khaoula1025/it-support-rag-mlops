from fastapi import FastAPI,APIRouter
from app.db.session import Base,engine
from app.api.v1.endpoints.auth import authRouter 

from app.models.query import Query
app=FastAPI(
    description="IT Support RAG Assistant API",
)
Base.metadata.create_all(bind=engine)
app.include_router(authRouter)


