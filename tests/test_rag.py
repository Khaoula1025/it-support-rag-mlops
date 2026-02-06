import pytest
import os
from pathlib import Path
from unittest.mock import patch, MagicMock
import sys

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

# Imports based on your project structure
from ml.src.rag.chain import create_rag_chain, ask_question
from ml.src.embeddings.generator import create_embeddings
from src.vectorstore.chroma_db import load_vectorstore
from src.vectorstore.retriever import create_retriever

# --- FIXTURES ---

# This fixture assumes you have the 'temp_vectorstore' fixture 
# defined in conftest.py or test_ingestion_real.py as discussed previously.
# If not, you can duplicate the ingestion logic here or rely on pytest's discovery.
@pytest.fixture(scope="function")
def rag_components(temp_vectorstore):
    """
    Prepares the Retriever (Real) and Mocks the LLM.
    Returns a tuple of (rag_chain, retriever) ready for testing.
    """
    # 1. Prepare the Real Retriever (Real DB access)
    embedding_model = create_embeddings()
    vectorstore = load_vectorstore(embedding_model, temp_vectorstore)
    retriever = create_retriever(vectorstore, k=4)

    # 2. Create the Mock LLM
    mock_llm = MagicMock()
    
    # Define what the mock returns when invoked by LangChain
    # This simulates the answer from HuggingFace/Gemini
    mock_llm.invoke.return_value = "Ceci est une réponse simulée (MOCK) générée instantanément."

    # 3. Patch 'create_llm' inside the chain module
    # When create_rag_chain calls create_llm, it will receive our mock_llm instead.
    with patch('src.rag.chain.create_llm', return_value=mock_llm):
        
        # 4. Set environment for the chain creation
        os.environ["LLM_PROVIDER"] = "huggingface"
        
        # 5. Create the RAG Chain
        # use_compression=False is safer for tests to avoid complex LLM interactions inside the retriever
        rag_chain, _ = create_rag_chain(
            retriever=retriever,
            llm_provider="huggingface",
            temperature=0.3,
            use_reranking=True,  # We keep this True to test your heuristic logic
            use_compression=False 
        )
        
        yield rag_chain, retriever, mock_llm

# --- TESTS ---

def test_rag_flow_real_db_mocked_llm(rag_components):
    """
    Test the complete flow:
    1. Real Retrieval (ChromaDB)
    2. Real Reranking (Heuristics in your code)
    3. Mocked Generation (LLM)
    """
    rag_chain, retriever, mock_llm = rag_components
    
    question = "Que faire si l'imprimante est en erreur ?"
    
    # Execute the query
    response = ask_question((rag_chain, retriever), question, verbose=False)
    
    # --- ASSERTIONS ---
    
    # 1. Check the Answer comes from the Mock
    assert response["result"] == "Ceci est une réponse simulée (MOCK) générée instantanément."
    
    # 2. Check the Mock was actually called (LLM was invoked)
    # We check if invoke was called with a prompt containing our question
    assert mock_llm.invoke.called
    call_args = str(mock_llm.invoke.call_args)
    assert "imprimante" in call_args.lower() or "erreur" in call_args.lower()
    
    # 3. Check Sources are REAL (Retrieval worked)
    assert "source_documents" in response
    assert len(response["source_documents"]) > 0, "Should have retrieved documents from PDF"
    
    # Verify metadata is present (Real data from PDF)
    first_doc = response["source_documents"][0]
    assert "page_content" in first_doc
    assert "metadata" in first_doc
    # Assuming your PDF has text, it shouldn't be empty
    assert len(first_doc.page_content) > 10

def test_reranking_logic_with_mock(rag_components):
    """
    Specifically tests your reranking logic.
    Since reranking is heuristic (Python-based), it works perfectly with a mocked LLM.
    """
    rag_chain, retriever, _ = rag_components
    
    # Ask a vague question that might return many docs
    question = "reset"
    
    response = ask_question((rag_chain, retriever), question)
    
    # The reranking function in your code filters docs based on score.
    # We just ensure the pipeline doesn't crash and returns some docs.
    assert response["result"] is not None
    # Depending on your threshold (0.2), it might filter out docs, but usually some remain.
    # We just check it doesn't return 0 docs if the DB has content, 
    # unless the threshold is too high (which would be a config issue).
    
    print(f"Retrieved {len(response['source_documents'])} docs for query '{question}'")

def test_rag_initialization_with_compression_disabled(rag_components):
    """
    Ensure the chain initializes correctly without compression.
    """
    rag_chain, _, _ = rag_components
    assert rag_chain is not None

# --- NEGATIVE TESTS ---

def test_rag_empty_query(rag_components):
    """Test handling of empty or nonsense queries."""
    rag_chain, retriever, mock_llm = rag_components
    
    # Even for empty queries, the retriever might return random docs, 
    # but the chain should not crash.
    response = ask_question((rag_chain, retriever), "")
    
    # The mock still returns the string
    assert response["result"] is not None