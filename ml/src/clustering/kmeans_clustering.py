from sklearn.cluster import KMeans
import pickle

def train_kmeans(embeddings, n_clusters=5, random_state=42):
    """Entraîne un modèle KMeans"""
    model = KMeans(n_clusters=n_clusters, random_state=random_state)
    labels = model.fit_predict(embeddings)
    return model, labels

def save_kmeans_model(model, filepath):
    """Sauvegarde le modèle KMeans"""
    with open(filepath, 'wb') as f:
        pickle.dump(model, f)

def load_kmeans_model(filepath):
    """Charge un modèle KMeans sauvegardé"""
    with open(filepath, 'rb') as f:
        return pickle.load(f)

def predict_cluster(model, embeddings):
    """Prédit le cluster pour de nouveaux embeddings"""
    return model.predict(embeddings)