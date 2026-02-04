import os
from typing import Dict, Any, Optional
from pathlib import Path
from dotenv import load_dotenv
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

# Load environment variables
load_dotenv()

# Import your existing functions
from src.embeddings.generator import create_embeddings
from src.vectorstore.chroma_db import load_vectorstore 
from src.vectorstore.retriever import create_retriever
from src.rag.chain import create_rag_chain, ask_question

# Global variables to store initialized components
_rag_chain_tuple = None
_is_initialized = False


def initialize_rag(
    vectordb_path: str = None,
    llm_provider: str = None,
    temperature: float = 0.3,
    retriever_k: int = 4,
    use_reranking: bool = True
):
    """
    Initialize the RAG system using your existing functions
    Call this once when your app starts
    
    Args:
        vectordb_path: Path to vectorstore (default: "./ml/vectordb")
        llm_provider: "gemini" or "huggingface" (default: "gemini")
        temperature: LLM temperature (default: 0.3)
        retriever_k: Number of documents to retrieve (default: 4)
        use_reranking: Enable document reranking (default: True)
    """
    global _rag_chain_tuple, _is_initialized
    
    # Get config from env or use defaults
    vectordb_path = vectordb_path or os.getenv("VECTORDB_PATH", "./ml/vectordb")
    llm_provider = llm_provider or os.getenv("LLM_PROVIDER", "gemini")
    
    # Validate API keys
    if llm_provider == "gemini" and not os.getenv("GOOGLE_API_KEY"):
        raise ValueError("GOOGLE_API_KEY not found in environment")
    if llm_provider == "huggingface" and not os.getenv("HUGGINGFACEHUB_API_TOKEN"):
        raise ValueError("HUGGINGFACEHUB_API_TOKEN not found in environment")
    
    # Check vectorstore exists
    if not Path(vectordb_path).exists():
        raise FileNotFoundError(f"Vectorstore not found at {vectordb_path}")
    
    # Use your existing functions to initialize components
    embedding_model = create_embeddings()
    vectorstore = load_vectorstore(embedding_model, vectordb_path)
    retriever = create_retriever(vectorstore, k=retriever_k)
    _rag_chain_tuple = create_rag_chain(
        retriever,
        llm_provider=llm_provider,
        temperature=temperature,
        use_reranking=use_reranking
    )
    
    _is_initialized = True


def query(
    question: str,
    include_sources: bool = True,
    max_sources: int = 4,
    verbose: bool = False
) -> Dict[str, Any]:
    """
    Query the RAG system
    
    Args:
        question: The question to ask
        include_sources: Include source documents in response
        max_sources: Maximum number of sources to return
        verbose: Enable verbose output
    
    Returns:
        {
            "answer": "The generated answer",
            "sources": [...],  # if include_sources=True
            "metadata": {...}
        }
    
    Example:
        response = query("How to troubleshoot network problems?")
        print(response["answer"])
    """
    if not _is_initialized:
        raise RuntimeError("RAG not initialized. Call initialize_rag() first.")
    
    import time
    start_time = time.time()
    
    # Use your existing ask_question function
    result = ask_question(_rag_chain_tuple, question, verbose=verbose)
    
    # Calculate response time
    response_time_ms = (time.time() - start_time) * 1000
    
    # Prepare response
    response = {
        "answer": result["result"],
        "metadata": {
            "response_time_ms": round(response_time_ms, 2),
            "num_sources": len(result.get("source_documents", []))
        }
    }
    
    # Add sources if requested
    if include_sources and result.get("source_documents"):
        response["sources"] = [
            {
                "page": doc.metadata.get('page', 'N/A'),
                "content_type": doc.metadata.get('content_type', 'general'),
                "content_preview": doc.page_content[:200] + ("..." if len(doc.page_content) > 200 else "")
            }
            for doc in result["source_documents"][:max_sources]
        ]
    
    return response


def ask(question: str) -> str:
    """
    Simple one-liner to get just the answer
    
    Example:
        answer = ask("How to troubleshoot network problems?")
        print(answer)
    """
    response = query(question, include_sources=False)
    return response["answer"]

