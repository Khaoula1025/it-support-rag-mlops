from fastapi import FastAPI,APIRouter
from app.db.session import Base,engine
from app.api.v1.endpoints.auth import authRouter 

from app.models.query import Query
app=FastAPI(
    description="IT Support RAG Assistant API",
)
Base.metadata.create_all(bind=engine)

from contextlib import asynccontextmanager
from fastapi import FastAPI
from ml.scripts.rag_engine import initialize_rag   

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: runs before the application starts
    initialize_rag()
    yield
    # Shutdown: runs when the application is shutting down
    # Add any cleanup code here if needed

app = FastAPI(lifespan=lifespan)
app.include_router(authRouter)


