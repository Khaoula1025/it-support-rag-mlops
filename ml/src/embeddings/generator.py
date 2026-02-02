from langchain_huggingface import HuggingFaceEmbeddings  


def create_embeddings(model_name: str = "sentence-transformers/all-MiniLM-L6-v2", device: str = "cpu"):
    """
    Créer un modèle d'embeddings
    
    Args:
        model_name: Nom du modèle HuggingFace
        device: 'cpu' ou 'cuda'
    
    Returns:
        Modèle d'embeddings
    """
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={'device': device},
        encode_kwargs={'normalize_embeddings': True}
    )