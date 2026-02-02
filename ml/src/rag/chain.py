from langchain_core.prompts import ChatPromptTemplate
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

from .llm_config import create_llm


def format_docs(docs):
    """Formatter les documents récupérés"""
    return "\n\n".join(doc.page_content for doc in docs)


def create_rag_chain(retriever: BaseRetriever, llm_provider: str = "gemini", temperature: float = 0.3):
    """
    Créer la chaîne RAG avec LCEL (LangChain Expression Language)
    
    Args:
        retriever: Retriever ChromaDB
        llm_provider: "gemini" ou "huggingface"
        temperature: Température du LLM
    
    Returns:
        Tuple (rag_chain, retriever)
    """
    
    print("\n🔗 Construction de la chaîne RAG...")
    
    # 1. Créer le LLM
    llm = create_llm(provider=llm_provider, temperature=temperature)
    
    # 2. Créer le prompt
    system_prompt = (
        "Tu es un assistant IT support. Réponds aux questions en te basant UNIQUEMENT sur le contexte fourni.\n\n"
        "Si la réponse n'est pas dans le contexte, dis simplement 'Je n'ai pas trouvé cette information dans la documentation.'\n\n"
        "N'invente jamais d'informations. Sois précis et concis.\n\n"
        "Contexte:\n{context}"
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{question}")
    ])
    
    # 3. Créer la chaîne avec LCEL
    rag_chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )
    
    print("✅ Chaîne RAG créée avec succès (LCEL)")
    
    return rag_chain, retriever


def ask_question(rag_chain_tuple, question: str):
    """
    Poser une question au RAG
    
    Args:
        rag_chain_tuple: Tuple (rag_chain, retriever)
        question: Question à poser
    
    Returns:
        Dict avec 'result' et 'source_documents'
    """
    rag_chain, retriever = rag_chain_tuple
    
    # Obtenir la réponse
    answer = rag_chain.invoke(question)
    
    # Obtenir les documents sources
    source_docs = retriever.invoke(question)
    
    return {
        "result": answer,
        "source_documents": source_docs
    }