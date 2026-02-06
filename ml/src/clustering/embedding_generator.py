from sentence_transformers import SentenceTransformer

def load_embedding_model(model_name="sentence-transformers/all-MiniLM-L6-v2"):
    """Charge le modèle d'embeddings"""
    return SentenceTransformer(model_name)

def generate_embeddings(questions, model):
    """Génère les embeddings pour une liste de questions"""
    return model.encode(questions)