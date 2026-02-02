import os
from typing import List
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document


def create_vectorstore(documents: List[Document], embedding_model, persist_dir: str = "./ml/vectordb"):
    """
    Créer une base vectorielle ChromaDB
    
    Args:
        documents: Liste de documents à indexer
        embedding_model: Modèle d'embeddings
        persist_dir: Répertoire de persistance
    
    Returns:
        Vectorstore ChromaDB
    """
    os.makedirs(persist_dir, exist_ok=True)
    
    vectorstore = Chroma.from_documents(
        documents=documents,
        embedding=embedding_model,
        persist_directory=persist_dir,
        collection_name="it_support_docs"
    )
    
    print(f" {len(documents)} documents indexés dans ChromaDB")
    return vectorstore


def load_vectorstore(embedding_model, persist_dir: str = "./ml/vectordb"):
    """
    Charger une base vectorielle existante
    
    Args:
        embedding_model: Modèle d'embeddings (doit être le même que lors de la création)
        persist_dir: Répertoire de persistance
    
    Returns:
        Vectorstore ChromaDB
    """
    vectorstore = Chroma(
        persist_directory=persist_dir,
        embedding_function=embedding_model,
        collection_name="it_support_docs"
    )
    
    count = vectorstore._collection.count()
    print(f" Base chargée : {count} documents")
    return vectorstore


def search_similar(vectorstore, query: str, k: int = 4):
    """
    Rechercher des documents similaires
    
    Args:
        vectorstore: Base vectorielle
        query: Question à rechercher
        k: Nombre de résultats
    
    Returns:
        Liste de documents pertinents
    """
    return vectorstore.similarity_search(query, k=k)