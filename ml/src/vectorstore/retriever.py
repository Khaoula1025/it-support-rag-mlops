def create_retriever(vectorstore, k: int = 4, search_type: str = "similarity"):
    """
    Créer un retriever pour le RAG
    
    Args:
        vectorstore: Base vectorielle ChromaDB
        k: Nombre de documents à retourner
        search_type: Type de recherche ('similarity' ou 'mmr')
    
    Returns:
        Retriever configuré
    """
    return vectorstore.as_retriever(
        search_type=search_type,
        search_kwargs={"k": k}
    )