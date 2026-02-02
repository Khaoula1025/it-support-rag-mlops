import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.data.pdf_loader import pdf_loader
from src.data.text_splitter import split_documents
from src.embeddings.generator import create_embeddings
from src.vectorstore.chroma_db import create_vectorstore, search_similar


def main(pdf_path: str, persist_dir: str = "./ml/vectordb"):
    """
    Pipeline complet : PDF → Embeddings → ChromaDB
    
    Args:
        pdf_path: Chemin vers le PDF
        persist_dir: Répertoire de persistance
    """
    print("GÉNÉRATION DES EMBEDDINGS")
    # charger le pdf 
    documents = pdf_loader(pdf_path)
    print(f"   - {len(documents)} pages chargées")
    
    # decouper documents
    chunks = split_documents(documents, chunk_size=500, chunk_overlap=50)
    print(f"   - {len(chunks)} chunks créés")
    
    # creation model embedding 
    embedding_model = create_embeddings()
    
    # creation de lam base vectorielle
    vectorstore = create_vectorstore(chunks, embedding_model, persist_dir)
    
    # Test de recherche
    test_query = "Comment réinitialiser un mot de passe ?"
    results = search_similar(vectorstore, test_query, k=2)
    
    print(f"\n   Question : '{test_query}'")
    for i, doc in enumerate(results, 1):
        print(f"\n   Résultat {i}:")
        print(f"   {doc.page_content[:150]}...")
    

