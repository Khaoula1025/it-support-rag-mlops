import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from src.data.pdf_loader import pdf_loader
from src.data.text_splitter import split_documents
from src.embeddings.generator import create_embeddings
from src.vectorstore.chroma_db import create_vectorstore, load_vectorstore, search_similar
from src.vectorstore.retriever import create_retriever


def test_full_pipeline(pdf_path: str):
    """
    Tester le pipeline complet
    """
    
    print("="*60)
    print("🧪 TEST DU PIPELINE COMPLET")
    print("="*60)
    
    # 1. Charger le PDF
    print("\n📄 Test 1 : Chargement du PDF")
    documents = pdf_loader(pdf_path)
    assert len(documents) > 0, "❌ Aucun document chargé"
    print(f"   ✅ {len(documents)} pages chargées")
    print(f"   Premier document : {documents[0].page_content[:100]}...")
    
    # 2. Découper en chunks
    print("\n✂️ Test 2 : Découpage en chunks")
    chunks = split_documents(documents, chunk_size=500, chunk_overlap=50)
    assert len(chunks) > 0, "❌ Aucun chunk créé"
    print(f"   ✅ {len(chunks)} chunks créés")
    print(f"   Premier chunk : {chunks[0].page_content[:100]}...")
    print(f"   Métadonnées : {chunks[0].metadata}")
    
    # 3. Créer le modèle d'embeddings
    print("\n🧠 Test 3 : Modèle d'embeddings")
    embedding_model = create_embeddings()
    test_embedding = embedding_model.embed_query("test")
    print(f"   ✅ Modèle chargé")
    print(f"   Dimension des embeddings : {len(test_embedding)}")
    
    # 4. Créer la base vectorielle
    print("\n💾 Test 4 : Création de ChromaDB")
    vectorstore = create_vectorstore(chunks, embedding_model, persist_dir="./ml/vectordb_test")
    print(f"   ✅ Base créée")
    
    # 5. Test de recherche simple
    print("\n🔍 Test 5 : Recherche de similarité")
    queries = [
        "Comment réinitialiser un mot de passe ?",
        "Problème de connexion réseau",
        "Installation de logiciel"
    ]
    
    for query in queries:
        print(f"\n   Question : '{query}'")
        results = search_similar(vectorstore, query, k=2)
        print(f"   Résultats trouvés : {len(results)}")
        
        for i, doc in enumerate(results, 1):
            print(f"\n      [{i}] {doc.page_content[:120]}...")
            print(f"          Page : {doc.metadata.get('page', 'N/A')}")
    
    # 6. Test du retriever
    print("\n🎯 Test 6 : Création du retriever")
    retriever = create_retriever(vectorstore, k=3)
    retrieved_docs = retriever.invoke("mot de passe oublié")
    assert len(retrieved_docs) > 0, "❌ Retriever ne retourne aucun document"
    print(f"   ✅ Retriever créé et testé")
    print(f"   Documents récupérés : {len(retrieved_docs)}")
    
    # 7. Test de chargement de la base existante
    print("\n📂 Test 7 : Rechargement de la base")
    vectorstore_loaded = load_vectorstore(embedding_model, persist_dir="./ml/vectordb_test")
    results_loaded = search_similar(vectorstore_loaded, "test", k=1)
    assert len(results_loaded) > 0, "❌ Impossible de charger la base"
    print(f"   ✅ Base rechargée avec succès")
    
    print("\n" + "="*60)
    print("✅ TOUS LES TESTS PASSÉS")
    print("="*60)
    
    return True


print("\n🚀 DÉMARRAGE DES TESTS DU PIPELINE COMPLET\n ")
test_full_pipeline(pdf_path="./ml/data/raw/it-support.pdf")    
print("\n🚀 TESTS TERMINÉS\n ")