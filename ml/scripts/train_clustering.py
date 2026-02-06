import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

import pandas as pd
import psycopg2
from psycopg2.extras import execute_values
import mlflow
from datetime import datetime

from src.clustering.embedding_generator import load_embedding_model, generate_embeddings
from src.clustering.kmeans_clustering import train_kmeans, save_kmeans_model
from src.clustering.cluster_analyzer import (
    analyze_clusters, 
    print_cluster_analysis,
    get_cluster_distribution
)

# Configuration
DB_CONFIG = {
    'host': os.getenv('DB_HOST', 'localhost'),
    'port': os.getenv('DB_PORT', '5432'),
    'database': os.getenv('DB_NAME', 'it_support_db'),
    'user': os.getenv('DB_USER', 'postgres'),
    'password': os.getenv('DB_PASSWORD', 'password')
}

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MIN_QUESTIONS = 10
MODEL_SAVE_PATH = "../models/clustering/kmeans_model.pkl"

def extract_questions_from_db():
    """Extrait toutes les questions depuis PostgreSQL"""
    conn = psycopg2.connect(**DB_CONFIG)
    query = """
        SELECT id, question, created_at 
        FROM queries 
        WHERE question IS NOT NULL AND question != ''
        ORDER BY created_at DESC
    """
    df = pd.read_sql(query, conn)
    conn.close()
    print(f"✓ {len(df)} questions extraites de la base de données")
    return df

def update_cluster_labels(df):
    """Met à jour les labels de cluster dans la base de données"""
    conn = psycopg2.connect(**DB_CONFIG)
    cursor = conn.cursor()
    
    update_data = [(int(row['cluster']), row['id']) for _, row in df.iterrows()]
    
    execute_values(
        cursor,
        "UPDATE queries SET cluster = data.cluster FROM (VALUES %s) AS data(cluster, id) WHERE queries.id = data.id",
        update_data,
        template="(%s, %s)"
    )
    
    conn.commit()
    cursor.close()
    conn.close()
    print(f"✓ {len(df)} labels de cluster mis à jour dans la base de données")

def determine_optimal_clusters(n_questions):
    """Détermine le nombre optimal de clusters"""
    if n_questions < 20:
        return 3
    elif n_questions < 50:
        return 5
    elif n_questions < 100:
        return 7
    else:
        return min(10, n_questions // 10)

def main():
    print("\n" + "="*60)
    print("Clustering des questions utilisateurs")
    print("="*60 + "\n")
    
    # 1. Extraction
    df = extract_questions_from_db()
    
    if len(df) < MIN_QUESTIONS:
        print(f"❌ Pas assez de questions. Minimum requis: {MIN_QUESTIONS}, trouvées: {len(df)}")
        return
    
    # 2. Génération des embeddings
    print("\n📊 Génération des embeddings...")
    embedding_model = load_embedding_model(EMBEDDING_MODEL)
    embeddings = generate_embeddings(df['question'].tolist(), embedding_model)
    print(f"✓ Embeddings générés: shape {embeddings.shape}")
    
    # 3. Détermination du nombre de clusters
    n_clusters = determine_optimal_clusters(len(df))
    print(f"\n🎯 Nombre de clusters: {n_clusters}")
    
    # 4. Clustering
    print("\n🔄 Entraînement du modèle KMeans...")
    kmeans_model, labels = train_kmeans(embeddings, n_clusters=n_clusters)
    df['cluster'] = labels
    
    # 5. Sauvegarde du modèle
    os.makedirs(os.path.dirname(MODEL_SAVE_PATH), exist_ok=True)
    save_kmeans_model(kmeans_model, MODEL_SAVE_PATH)
    print(f"✓ Modèle sauvegardé: {MODEL_SAVE_PATH}")
    
    # 6. MLflow Tracking
    print("\n📝 Logging MLflow...")
    mlflow.set_experiment("question_clustering")
    
    with mlflow.start_run(run_name=f"kmeans_{datetime.now().strftime('%Y%m%d_%H%M%S')}"):
        # Paramètres
        mlflow.log_param("n_clusters", n_clusters)
        mlflow.log_param("n_questions", len(df))
        mlflow.log_param("model_type", "KMeans")
        mlflow.log_param("embedding_model", EMBEDDING_MODEL)
        
        # Métriques
        mlflow.log_metric("inertia", kmeans_model.inertia_)
        
        distribution = get_cluster_distribution(df)
        for cluster_id, count in distribution.items():
            mlflow.log_metric(f"cluster_{cluster_id}_size", count)
        
        # Modèle
        mlflow.sklearn.log_model(kmeans_model, "kmeans_model")
        
        print("✓ MLflow tracking complété")
    
    # 7. Mise à jour de la base de données
    print("\n💾 Mise à jour de la base de données...")
    update_cluster_labels(df)
    
    # 8. Analyse des résultats
    print("\n📈 Analyse des clusters:")
    print("-" * 60)
    results = analyze_clusters(df, n_top=3)
    print_cluster_analysis(results)
    
    print("\n📊 Distribution des clusters:")
    print(get_cluster_distribution(df))
    
    print("\n" + "="*60)
    print(f"✅ Clustering terminé avec succès!")
    print(f"   - {len(df)} questions traitées")
    print(f"   - {n_clusters} clusters créés")
    print(f"   - Modèle: {MODEL_SAVE_PATH}")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()