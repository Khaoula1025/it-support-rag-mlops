"""
Script de test pour le pipeline RAG complet
"""
import sys
import os
from pathlib import Path
import time
from dotenv import load_dotenv 

load_dotenv()

sys.path.append(str(Path(__file__).parent.parent))

from src.embeddings.generator import create_embeddings
from src.vectorstore.chroma_db import load_vectorstore
from src.vectorstore.retriever import create_retriever
from src.rag.chain import create_rag_chain, ask_question


def test_rag_pipeline(persist_dir: str = "./ml/vectordb", llm_provider: str = "gemini"):
    """
    Tester le pipeline RAG complet
    """
    
    print("="*60)
    print("🤖 TEST DU PIPELINE RAG")
    print("="*60)
    
    # 1. Charger la base vectorielle
    print("\n📂 Chargement de la base vectorielle...")
    embedding_model = create_embeddings()
    vectorstore = load_vectorstore(embedding_model, persist_dir)
    
    # 2. Créer le retriever
    print("\n🎯 Création du retriever...")
    retriever = create_retriever(vectorstore, k=4)
    
    # 3. Créer la chaîne RAG
    print(f"\n🔗 Création de la chaîne RAG avec {llm_provider}...")
    rag_chain_tuple = create_rag_chain(retriever, llm_provider=llm_provider, temperature=0.3)
    
    # 4. Questions de test IT
    test_questions = [
        "Comment réinitialiser un mot de passe utilisateur ?",
        "Quelles sont les étapes pour résoudre un problème réseau ?",
        "Comment installer un nouveau logiciel ?",
        "Que faire en cas de problème d'imprimante ?",
        "Quelle est la capitale de la France ?"  # Question hors contexte
    ]
    
    print("\n" + "="*60)
    print("📝 TEST DES QUESTIONS")
    print("="*60)
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n{'='*60}")
        print(f"Question {i}: {question}")
        print("="*60)
        
        try:
            # Mesurer le temps de réponse
            start_time = time.time()
            response = ask_question(rag_chain_tuple, question)
            latency = (time.time() - start_time) * 1000  # en ms
            
            # Afficher la réponse
            print(f"\n💬 Réponse:")
            print(response['result'])
            
            # Afficher les sources
            print(f"\n📚 Sources utilisées ({len(response['source_documents'])} documents):")
            for j, doc in enumerate(response['source_documents'], 1):
                print(f"\n   [{j}] Page {doc.metadata.get('page', 'N/A')}:")
                print(f"       {doc.page_content[:150]}...")
            
            # Afficher la latence
            print(f"\n⏱️  Latence: {latency:.2f} ms")
            
        except Exception as e:
            print(f"\n❌ Erreur pour cette question : {e}")
            continue
    
    print("\n" + "="*60)
    print("✅ TESTS TERMINÉS")
    print("="*60)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--persist-dir", default="./ml/vectordb", help="Répertoire ChromaDB")
    parser.add_argument("--llm", default="gemini", choices=["gemini", "huggingface"], help="Provider LLM")
    
    args = parser.parse_args()
    
    # Vérifier les variables d'environnement
    if args.llm == "gemini" and not os.getenv("GOOGLE_API_KEY"):
        print("❌ GOOGLE_API_KEY non définie")
        print("PowerShell: $env:GOOGLE_API_KEY='votre_clé'")
        sys.exit(1)
    
    if args.llm == "huggingface" and not os.getenv("HUGGINGFACEHUB_API_TOKEN"):
        print("❌ HUGGINGFACEHUB_API_TOKEN non définie")
        print("PowerShell: $env:HUGGINGFACEHUB_API_TOKEN='votre_token'")
        sys.exit(1)
    
    try:
        test_rag_pipeline(args.persist_dir, args.llm)
    except Exception as e:
        print(f"\n❌ ERREUR : {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)