import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.data.pdf_loader import pdf_loader
from src.data.text_splitter import split_documents
from src.embeddings.generator import create_embeddings
from src.vectorstore.chroma_db import create_vectorstore, search_similar


def main(
    pdf_path: str, 
    persist_dir: str = "./ml/vectordb",
    chunk_size: int = 1200,      # AUGMENTÉ (au lieu de 500)
    chunk_overlap: int = 300,    # AUGMENTÉ (au lieu de 50)
    test_queries: bool = True
):
    """
    Pipeline complet : PDF → Embeddings → ChromaDB
    
    AMÉLIORATIONS CLÉS:
    - Chunk size augmenté pour plus de contexte
    - Overlap augmenté pour meilleure continuité
    - Validation des chunks
    - Tests de qualité
    
    Args:
        pdf_path: Chemin vers le PDF
        persist_dir: Répertoire de persistance
        chunk_size: Taille des chunks (recommandé: 1000-1500)
        chunk_overlap: Overlap entre chunks (recommandé: 20-30% du chunk_size)
        test_queries: Effectuer des tests de recherche
    """
    print("\n" + "="*60)
    print("📚 GÉNÉRATION DES EMBEDDINGS - VERSION AMÉLIORÉE")
    print("="*60)
    
    # 1. Charger le PDF
    print("\n📂 Chargement du PDF...")
    documents = pdf_loader(pdf_path)
    print(f"   ✅ {len(documents)} pages chargées")
    
    # 2. Découper les documents
    print(f"\n✂️  Découpage en chunks (size={chunk_size}, overlap={chunk_overlap})...")
    chunks = split_documents(
        documents, 
        chunk_size=chunk_size, 
        chunk_overlap=chunk_overlap
    )
    print(f"   ✅ {len(chunks)} chunks créés")
    
    # 3. Analyser les chunks (optionnel, pour debugging)
    print("\n📊 Analyse des chunks...")
    from src.data.text_splitter import analyze_chunks
    stats = analyze_chunks(chunks)
    
    print(f"   - Taille moyenne: {stats['avg_chunk_size']:.0f} caractères")
    print(f"   - Avec étapes procédurales: {stats['with_steps']}")
    print(f"   - Avec code: {stats['with_code']}")
    print(f"   - Avec infos d'erreurs: {stats['with_errors']}")
    
    print(f"\n   Types de contenu:")
    for content_type, count in stats['content_types'].items():
        print(f"      - {content_type}: {count}")
    
    print(f"\n   Topics principaux:")
    top_topics = sorted(stats['topics'].items(), key=lambda x: x[1], reverse=True)[:5]
    for topic, count in top_topics:
        print(f"      - {topic}: {count}")
    
    # 4. Créer le modèle d'embeddings
    print("\n🧠 Création du modèle d'embeddings...")
    embedding_model = create_embeddings()
    print("   ✅ Modèle: sentence-transformers/all-MiniLM-L6-v2")
    
    # 5. Créer la base vectorielle
    print(f"\n💾 Création de la base vectorielle dans {persist_dir}...")
    vectorstore = create_vectorstore(chunks, embedding_model, persist_dir)
    print("   ✅ Base vectorielle créée et persistée")
    
    # 6. Tests de recherche
    if test_queries:
        print("\n" + "="*60)
        print("🧪 TESTS DE RECHERCHE")
        print("="*60)
        
        test_questions = [
            "How to troubleshoot network problems?",
            "What are the steps to reset a password?",
            "How to fix printer issues?",
            "What is the Event Viewer?",
            "How to provide remote support?"
        ]
        
        for question in test_questions:
            print(f"\n❓ Question: {question}")
            results = search_similar(vectorstore, question, k=3)
            
            if results:
                print(f"   📚 {len(results)} résultats trouvés:")
                for i, doc in enumerate(results, 1):
                    page = doc.metadata.get('page', 'N/A')
                    content_type = doc.metadata.get('content_type', 'N/A')
                    topic = doc.metadata.get('topic', 'N/A')
                    preview = doc.page_content[:120].replace('\n', ' ')
                    
                    print(f"\n   [{i}] Page {page} | Type: {content_type} | Topic: {topic}")
                    print(f"       {preview}...")
            else:
                print("   ⚠️  Aucun résultat trouvé")
    
    print("\n" + "="*60)
    print("✅ PIPELINE TERMINÉ AVEC SUCCÈS")
    print("="*60)
    print(f"\n📍 Base vectorielle sauvegardée dans: {persist_dir}")
    print(f"📊 Nombre total de chunks: {len(chunks)}")
    print(f"🎯 Configuration recommandée pour le RAG:")
    print(f"   - Retriever k: 6-8 documents")
    print(f"   - Search type: 'mmr' (Maximum Marginal Relevance)")
    print(f"   - Lambda mult: 0.7 (balance pertinence/diversité)")
    
    return vectorstore


def regenerate_embeddings_if_needed(
    pdf_path: str,
    persist_dir: str = "./ml/vectordb",
    force_regenerate: bool = False
):
    """
    Regénère les embeddings seulement si nécessaire
    
    Args:
        pdf_path: Chemin vers le PDF
        persist_dir: Répertoire de persistance
        force_regenerate: Forcer la regénération même si la DB existe
    """
    persist_path = Path(persist_dir)
    
    if persist_path.exists() and not force_regenerate:
        print(f"✅ Base vectorielle existe déjà dans {persist_dir}")
        print("   Utilisez force_regenerate=True pour régénérer")
        return
    
    if force_regenerate and persist_path.exists():
        print(f"🗑️  Suppression de l'ancienne base vectorielle...")
        import shutil
        shutil.rmtree(persist_path)
    
    main(pdf_path, persist_dir)


# ============================================================================
# POINT D'ENTRÉE
# ============================================================================

if __name__ == "__main__":
    # Configuration
    PDF_PATH = "./ml/data/raw/it-support.pdf"
    PERSIST_DIR = "./ml/vectordb"
    
    # PARAMÈTRES CRITIQUES - AJUSTEZ SELON VOS BESOINS
    CHUNK_SIZE = 1200      # Augmenté de 500 → 1200 pour plus de contexte
    CHUNK_OVERLAP = 300    # Augmenté de 50 → 300 pour meilleure continuité
    
    # Exécution
    main(
        pdf_path=PDF_PATH,
        persist_dir=PERSIST_DIR,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        test_queries=True
    )
    
    print("\n💡 PROCHAINES ÉTAPES:")
    print("   1. Testez le RAG avec: python ml/scripts/test_rag.py")
    print("   2. Ajustez chunk_size/overlap si besoin")
    print("   3. Activez le reranking dans la chaîne RAG")