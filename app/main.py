from fastapi import FastAPI, APIRouter
from app.db.session import Base, engine
from app.api.v1.endpoints.auth import authRouter 
from app.api.v1.endpoints.queries import queryRouter
from app.api.v1.endpoints.history import historyRouter
from contextlib import asynccontextmanager
from ml.scripts.rag_engine import initialize_rag   
from app.models.query import Query

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: runs before the application starts
    Base.metadata.create_all(bind=engine)
    initialize_rag()
    yield
    # Shutdown: runs when the application is shutting down
    # Add any cleanup code here if needed

app = FastAPI(
    description="IT Support RAG Assistant API",
    lifespan=lifespan
)

app.include_router(authRouter)
app.include_router(queryRouter)
app.include_router(historyRouter)