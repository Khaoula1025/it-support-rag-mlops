from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser

# CORRECTION: Importations depuis langchain.retrievers.contextual_compression
try:
    from langchain.retrievers.contextual_compression import ContextualCompressionRetriever
    from langchain.retrievers.document_compressors import LLMChainExtractor
except ImportError:
    # Fallback pour anciennes versions
    try:
        from langchain_community.retrievers import ContextualCompressionRetriever
        from langchain_community.retrievers.document_compressors import LLMChainExtractor
    except ImportError:
        # Si toujours pas disponible, désactiver la compression
        ContextualCompressionRetriever = None
        LLMChainExtractor = None
        print(" Compression contextuelle non disponible - installée langchain-community si nécessaire")

from typing import List
from langchain_core.documents import Document

from .llm_config import create_llm


def format_docs(docs):
    """
    Formatter les documents récupérés avec numérotation et métadonnées
    """
    if not docs:
        return "Aucun contexte pertinent trouvé."
    
    formatted_parts = []
    for i, doc in enumerate(docs, 1):
        page = doc.metadata.get('page', 'N/A')
        content_type = doc.metadata.get('content_type', 'general')
        
        formatted_parts.append(
            f"[SOURCE {i} - Page {page} - Type: {content_type}]\n{doc.page_content}"
        )
    
    return "\n\n---\n\n".join(formatted_parts)


def rerank_documents(docs: List[Document], question: str, llm) -> List[Document]:
    """
    Rerank les documents par pertinence en utilisant le LLM
    
    Cette fonction améliore considérablement la qualité des résultats
    en filtrant les documents non pertinents
    """
    if not docs:
        return docs
    
    # Scorer tous les documents
    scored_docs = []
    
    for doc in docs:
        # Créer un score basé sur des heuristiques améliorées
        score = calculate_relevance_score(doc, question)
        scored_docs.append((score, doc))
    
    # Trier par score décroissant
    scored_docs.sort(key=lambda x: x[0], reverse=True)
    
    # Garder seulement les documents avec un score > seuil
    threshold = 0.2  # ← MODIFIÉ: Abaissé de 0.3 à 0.2
    filtered_docs = [doc for score, doc in scored_docs if score > threshold]
    
    # Fallback si aucun document ne passe le seuil
    if not filtered_docs and scored_docs:
        print(f"   ⚠️ Fallback: aucun document > {threshold}, retour des 2 meilleurs")
        filtered_docs = [doc for score, doc in scored_docs[:2]]
        # Afficher les scores pour debug
        for score, doc in scored_docs[:2]:
            page = doc.metadata.get('page', 'N/A')
            print(f"      Score: {score:.3f} - Page {page}")
    
    print(f"Reranking: {len(filtered_docs)}/{len(docs)} documents retenus")
    
    return filtered_docs[:4]  # Top 4 documents


def calculate_relevance_score(doc: Document, question: str) -> float:
    """
    Calcule un score de pertinence basé sur des heuristiques améliorées
    """
    score = 0.0
    doc_lower = doc.page_content.lower()
    question_lower = question.lower()
    
    # Stop words communs (à filtrer pour améliorer la pertinence)
    stop_words = {
        'what', 'is', 'the', 'how', 'to', 'a', 'an', 'for', 'used', 'are', 
        'and', 'or', 'but', 'in', 'on', 'at', 'with', 'from', 'by', 'about',
        'can', 'do', 'does', 'will', 'should', 'would', 'could', 'of', 'as',
        'be', 'been', 'being', 'have', 'has', 'had', 'this', 'that', 'these',
        'those', 'i', 'you', 'we', 'they', 'it', 'he', 'she'
    }
    
    # 1. Correspondance de mots-clés (TF-IDF like) - AMÉLIORÉ
    question_words = set(question_lower.split()) - stop_words
    doc_words = set(doc_lower.split())
    common_words = question_words.intersection(doc_words)
    
    if question_words:
        keyword_score = len(common_words) / len(question_words)
        score += keyword_score * 0.6  # ← AUGMENTÉ de 0.4 à 0.6
    
    # 2. Bonus pour bigrams (phrases de 2 mots) - NOUVEAU
    question_tokens = question_lower.split()
    for i in range(len(question_tokens) - 1):
        word1, word2 = question_tokens[i], question_tokens[i+1]
        # Ignorer les bigrams contenant des stop words
        if word1 not in stop_words and word2 not in stop_words:
            bigram = f"{word1} {word2}"
            if bigram in doc_lower:
                score += 0.15  # Bonus significatif pour phrase exacte
    
    # 3. Bonus pour le type de contenu approprié
    content_type = doc.metadata.get('content_type', 'general')
    if 'how' in question_lower or 'comment' in question_lower:
        if content_type in ['procedure', 'installation', 'troubleshooting']:
            score += 0.2
    
    if 'error' in question_lower or 'erreur' in question_lower:
        if content_type == 'error_handling' or doc.metadata.get('has_error_info'):
            score += 0.2
    
    # 4. Bonus si le document contient des étapes (pour les questions "how-to")
    if doc.metadata.get('has_steps', False) and ('how' in question_lower or 'comment' in question_lower):
        score += 0.15
    
    # 5. Pénalité pour les documents trop courts - MODIFIÉ
    if len(doc.page_content) < 150:  # ← Seuil abaissé de 200 à 150
        score *= 0.8  # ← Pénalité réduite de 0.7 à 0.8
    
    return min(score, 1.0)  # Cap à 1.0


def create_enhanced_retriever(base_retriever: BaseRetriever, llm=None):
    """
    Crée un retriever amélioré avec compression contextuelle (optionnel)
    
    Args:
        base_retriever: Retriever de base (ChromaDB)
        llm: LLM pour la compression (optionnel)
    
    Returns:
        Enhanced retriever
    """
    # Vérifier si les modules de compression sont disponibles
    if ContextualCompressionRetriever is None or LLMChainExtractor is None:
        print("Compression non disponible - utilisation du retriever de base")
        return base_retriever
    
    # Si LLM fourni, utiliser la compression contextuelle
    if llm:
        try:
            compressor = LLMChainExtractor.from_llm(llm)
            return ContextualCompressionRetriever(
                base_compressor=compressor,
                base_retriever=base_retriever
            )
        except Exception as e:
            print(f"Erreur lors de la création du compressor: {e}")
            return base_retriever
    
    return base_retriever


def create_rag_chain(
    retriever: BaseRetriever, 
    llm_provider: str = "gemini", 
    temperature: float = 0.3,
    use_reranking: bool = True,
    use_compression: bool = False
):
    """
    Créer la chaîne RAG avec LCEL (LangChain Expression Language)
    Args:
        retriever: Retriever ChromaDB
        llm_provider: "gemini" ou "huggingface"
        temperature: Température du LLM
        use_reranking: Activer le reranking des documents
        use_compression: Activer la compression contextuelle
    
    Returns:
        Tuple (rag_chain, retriever)
    """
    
    print("\n Construction de la chaîne RAG améliorée...")
    
    # 1. Créer le LLM
    llm = create_llm(provider=llm_provider, temperature=temperature)
    
    # 2. Améliorer le retriever si demandé
    if use_compression:
        print("  Compression contextuelle activée")
        retriever = create_enhanced_retriever(retriever, llm)
    
    # 3. Créer le prompt amélioré 
    system_prompt = """Tu es un assistant IT support expert basé sur "The IT Support Handbook" de Mike Halsey.

**RÈGLES CRITIQUES:**

1. Réponds en utilisant les informations des sources ci-dessous
2. Si l'information est PARTIELLE dans les sources, fournis ce qui est disponible ET mentionne ce qui manque
3. Si AUCUNE information pertinente n'est trouvée: "Cette information spécifique n'est pas disponible dans la documentation consultée."
4. JAMAIS inventer ou supposer des informations non présentes dans les sources

**GESTION DES INFORMATIONS PARTIELLES:**
- Si les sources mentionnent le sujet sans détails complets: explique ce qui est mentionné
- Si les sources donnent des indices ou contexte: utilise-les pour une réponse partielle
- Indique clairement quand l'information est incomplète
- Exemple: "Le document mentionne [concept] dans le contexte de [usage], mais ne fournit pas de détails sur [aspect manquant]."

**FORMAT DE RÉPONSE:**
- Commence directement par la réponse (sans "Selon le contexte..." ou "D'après les sources...")
- Pour les procédures: utilise des listes numérotées claires
- Pour les points clés: utilise des puces
- Sois concis mais complet
- Cite le numéro de page quand pertinent (ex: "Page 49")

**CAS PARTICULIERS:**
- Question complètement hors IT support: "Cette question sort du cadre du support IT"
- Information partielle disponible: fournis-la ET mentionne ce qui manque
- Plusieurs solutions possibles: présente-les clairement avec leurs contextes

**SOURCES DISPONIBLES:**
{context}"""
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{question}")
    ])
    
    # 4. Créer la fonction de retrieval avec reranking amélioré
    def retrieve_and_rerank(question: str):
        """Récupère et rerank les documents avec fallback"""
        docs = retriever.invoke(question)
        
        if use_reranking and docs:
            docs = rerank_documents(docs, question, llm)
        
        return docs
    
    # 5. Créer la chaîne avec LCEL
    rag_chain = (
        {
            "context": RunnableLambda(retrieve_and_rerank) | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    
    print(" Chaîne RAG améliorée créée avec succès (LCEL v2.0)")
    if use_reranking:
        print(" Reranking activé avec fallback automatique")
    
    return rag_chain, retriever


def ask_question(rag_chain_tuple, question: str, verbose: bool = False):
    """
    Poser une question au RAG avec affichage détaillé optionnel
    
    Args:
        rag_chain_tuple: Tuple (rag_chain, retriever)
        question: Question à poser
        verbose: Afficher les détails du retrieval
    
    Returns:
        Dict avec 'result' et 'source_documents'
    """
    rag_chain, retriever = rag_chain_tuple
    
    # Obtenir les documents sources AVANT la génération
    if verbose:
        print(f"\n🔍 Recherche pour: '{question}'")
    
    source_docs = retriever.invoke(question)
    
    if verbose and source_docs:
        print(f"   📚 {len(source_docs)} documents récupérés")
        for i, doc in enumerate(source_docs[:3], 1):  # Montrer top 3
            page = doc.metadata.get('page', 'N/A')
            content_type = doc.metadata.get('content_type', 'N/A')
            preview = doc.page_content[:100].replace('\n', ' ')
            print(f"   [{i}] Page {page} ({content_type}): {preview}...")
    
    # Obtenir la réponse
    answer = rag_chain.invoke(question)
    
    return {
        "result": answer,
        "source_documents": source_docs
    }


# ============================================================================
# FONCTIONS UTILITAIRES
# ============================================================================

def analyze_retrieval_quality(question: str, retrieved_docs: List[Document]) -> dict:
    """
    Analyse la qualité du retrieval pour debugging
        """
    if not retrieved_docs:
        return {"quality": "poor", "reason": "no_documents"}
    
    # Calculer les scores de pertinence avec la fonction améliorée
    scores = [calculate_relevance_score(doc, question) for doc in retrieved_docs]
    avg_score = sum(scores) / len(scores) if scores else 0
    
    # Analyser la diversité des types de contenu
    content_types = [doc.metadata.get('content_type', 'unknown') for doc in retrieved_docs]
    unique_types = len(set(content_types))
    
    analysis = {
        "num_docs": len(retrieved_docs),
        "avg_relevance_score": round(avg_score, 3),
        "max_score": round(max(scores), 3) if scores else 0,
        "min_score": round(min(scores), 3) if scores else 0,
        "content_diversity": unique_types,
        "content_types": dict((t, content_types.count(t)) for t in set(content_types)),
        "scores_distribution": {
            "excellent (>0.7)": sum(1 for s in scores if s > 0.7),
            "good (0.5-0.7)": sum(1 for s in scores if 0.5 <= s <= 0.7),
            "fair (0.3-0.5)": sum(1 for s in scores if 0.3 <= s < 0.5),
            "poor (<0.3)": sum(1 for s in scores if s < 0.3)
        }
    }
    
    # Évaluation qualitative
    if avg_score > 0.6:
        analysis["quality"] = "good"
    elif avg_score > 0.3:
        analysis["quality"] = "fair"
    else:
        analysis["quality"] = "poor"
    
    return analysis


def debug_reranking(question: str, docs: List[Document], top_n: int = 5):
    """
    NOUVELLE FONCTION: Debug détaillé du processus de reranking
    
    Affiche les scores de tous les documents pour comprendre
    pourquoi certains sont filtrés
    
    Args:
        question: Question posée
        docs: Documents récupérés
        top_n: Nombre de documents à afficher
    """
    print(f"\n🔍 DEBUG RERANKING pour: '{question}'")
    print("=" * 80)
    
    scored_docs = []
    for doc in docs:
        score = calculate_relevance_score(doc, question)
        scored_docs.append((score, doc))
    
    scored_docs.sort(key=lambda x: x[0], reverse=True)
    
    print(f"Total documents: {len(docs)}")
    print(f"\nTop {top_n} documents par score:\n")
    
    for i, (score, doc) in enumerate(scored_docs[:top_n], 1):
        page = doc.metadata.get('page', 'N/A')
        content_type = doc.metadata.get('content_type', 'general')
        preview = doc.page_content[:150].replace('\n', ' ')
        
        # Indicateur de passage du seuil
        threshold_indicator = "✅" if score > 0.2 else "❌"
        
        print(f"{threshold_indicator} [{i}] Score: {score:.3f}")
        print(f"    Page: {page} | Type: {content_type}")
        print(f"    Extrait: {preview}...")
        print()
    
    # Statistiques
    above_threshold = sum(1 for s, _ in scored_docs if s > 0.2)
    print(f"📊 Statistiques:")
    print(f"   Documents > 0.2 (seuil): {above_threshold}/{len(docs)}")
    print(f"   Score moyen: {sum(s for s, _ in scored_docs) / len(scored_docs):.3f}")
    print(f"   Score max: {scored_docs[0][0]:.3f}")
    print(f"   Score min: {scored_docs[-1][0]:.3f}")
    print("=" * 80)