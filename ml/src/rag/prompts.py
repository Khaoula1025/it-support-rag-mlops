from langchain_core.prompts import PromptTemplate


def get_rag_prompt():
    """
    Prompt contrôlé pour répondre uniquement à partir du contexte
    """
    template = """Tu es un assistant IT support. Réponds aux questions en te basant UNIQUEMENT sur le contexte fourni.

Si la réponse n'est pas dans le contexte, dis simplement "Je n'ai pas trouvé cette information dans la documentation."

N'invente jamais d'informations. Sois précis et concis.

Contexte:
{context}

Question: {question}

Réponse:"""
    
    return PromptTemplate(
        template=template,
        input_variables=["context", "question"]
    )