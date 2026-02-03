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
    chunk_size: int = 1200,      
    chunk_overlap: int = 300,    
    test_queries: bool = True
):
    """
    Pipeline complet : PDF → Embeddings → ChromaDB
    Args:
        pdf_path: Chemin vers le PDF
        persist_dir: Répertoire de persistance
        chunk_size: Taille des chunks (recommandé: 1000-1500)
        chunk_overlap: Overlap entre chunks 
        test_queries: Effectuer des tests de recherche
    """
    
    print(" GÉNÉRATION DES EMBEDDINGS - VERSION AMÉLIORÉE")
    
    # Charger le PDF
    print("\n Chargement du PDF...")
    documents = pdf_loader(pdf_path)
    print(f"-{len(documents)} pages chargées")
    
    # Découper les documents
    print(f"\nDécoupage en chunks (size={chunk_size}, overlap={chunk_overlap})...")
    chunks = split_documents(
        documents, 
        chunk_size=chunk_size, 
        chunk_overlap=chunk_overlap
    )
    print(f"- {len(chunks)} chunks créés")
    
    # Analyser les chunks (optionnel, pour debugging)
    print("\n Analyse des chunks...")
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
    print("\n Création du modèle d'embeddings...")
    embedding_model = create_embeddings()
    print("- Modèle: sentence-transformers/all-MiniLM-L6-v2")
    
    # 5. Créer la base vectorielle
    print(f"\nCréation de la base vectorielle dans {persist_dir}...")
    vectorstore = create_vectorstore(chunks, embedding_model, persist_dir)
    print("-Base vectorielle créée et persistée")
    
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
            print(f"\n Question: {question}")
            results = search_similar(vectorstore, question, k=3)
            
            if results:
                print(f"- {len(results)} résultats trouvés:")
                for i, doc in enumerate(results, 1):
                    page = doc.metadata.get('page', 'N/A')
                    content_type = doc.metadata.get('content_type', 'N/A')
                    topic = doc.metadata.get('topic', 'N/A')
                    preview = doc.page_content[:120].replace('\n', ' ')
                    
                    print(f"\n   [{i}] Page {page} | Type: {content_type} | Topic: {topic}")
                    print(f"       {preview}...")
            else:
                print(" Aucun résultat trouvé")
    
    print("\nBase vectorielle sauvegardée")
    print(f" Nombre total de chunks: {len(chunks)}")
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
        print(f"Base vectorielle existe déjà dans {persist_dir}")
        return
    
    if force_regenerate and persist_path.exists():
        print(f"Suppression de l'ancienne base vectorielle...")
        import shutil
        shutil.rmtree(persist_path)
    
    main(pdf_path, persist_dir)


if __name__ == "__main__":
    # Configuration
    PDF_PATH = "./ml/data/raw/it-support.pdf"
    PERSIST_DIR = "./ml/vectordb"
    CHUNK_SIZE = 1200      
    CHUNK_OVERLAP = 300    
    
    # Exécution
    main(
        pdf_path=PDF_PATH,
        persist_dir=PERSIST_DIR,
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        test_queries=True
    )
