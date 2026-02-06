import pandas as pd
import numpy as np
from collections import Counter

def analyze_clusters(df, cluster_column='cluster', question_column='question', n_top=5):
    """Analyse et affiche les clusters"""
    results = {}
    
    for cluster_id in sorted(df[cluster_column].unique()):
        cluster_df = df[df[cluster_column] == cluster_id]
        results[cluster_id] = {
            'count': len(cluster_df),
            'top_questions': cluster_df[question_column].head(n_top).tolist()
        }
    
    return results

def print_cluster_analysis(results):
    """Affiche l'analyse des clusters de manière lisible"""
    for cluster_id, info in results.items():
        print(f"\n{'='*60}")
        print(f"Cluster {cluster_id} - {info['count']} questions")
        print(f"{'='*60}")
        for i, question in enumerate(info['top_questions'], 1):
            print(f"{i}. {question}")

def get_cluster_distribution(df, cluster_column='cluster'):
    """Retourne la distribution des questions par cluster"""
    return df[cluster_column].value_counts().sort_index()

def find_similar_questions(question, model, embedding_model, df, top_n=5):
    """Trouve les questions similaires basées sur la distance dans le même cluster"""
    from sklearn.metrics.pairwise import cosine_similarity
    
    # Générer embedding de la question
    query_embedding = embedding_model.encode([question])
    
    # Prédire le cluster
    cluster = model.predict(query_embedding)[0]
    
    # Filtrer les questions du même cluster
    cluster_df = df[df['cluster'] == cluster].copy()
    
    if len(cluster_df) == 0:
        return pd.DataFrame()
    
    # Calculer similarité
    cluster_embeddings = embedding_model.encode(cluster_df['question'].tolist())
    similarities = cosine_similarity(query_embedding, cluster_embeddings)[0]
    
    cluster_df['similarity'] = similarities
    return cluster_df.nlargest(top_n, 'similarity')[['question', 'similarity', 'cluster']]