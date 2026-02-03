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
    # Dans votre code qui crée le retriever
    retriever = vectorstore.as_retriever(
        search_type="mmr",  # ⭐ CHANGEMENT CLÉ
        search_kwargs={
            "k": 6,           # Récupérer 6 documents (au lieu de 4)
            "fetch_k": 20,    # Candidats à évaluer
            "lambda_mult": 0.7  # Balance pertinence/diversité
        }
)
    return retriever