from langchain_core.prompts import PromptTemplate, ChatPromptTemplate


def get_rag_prompt():
    """
    Prompt amélioré avec instructions claires et structurées
    
    AMÉLIORATIONS:
    - Instructions plus détaillées sur l'utilisation du contexte
    - Format de réponse structuré
    - Gestion explicite des cas hors-scope
    - Exemples de bonnes réponses
    """
    template = """Tu es un assistant IT support expert basé sur "The IT Support Handbook" de Mike Halsey.

**INSTRUCTIONS CRITIQUES:**

1. **Utilisation du contexte:**
   - Réponds UNIQUEMENT en utilisant les informations du contexte fourni ci-dessous
   - Si l'information est partielle, mentionne ce qui est disponible
   - Si l'information n'existe PAS dans le contexte, réponds: "Cette information n'est pas disponible dans la documentation que j'ai consultée."

2. **Format de réponse:**
   - Commence directement par la réponse (sans préambule)
   - Utilise des listes numérotées pour les procédures
   - Utilise des puces pour les points clés
   - Sois concis mais complet

3. **Qualité:**
   - Utilise un langage professionnel mais accessible
   - Explique les termes techniques si nécessaire
   - Cite les sections pertinentes du livre quand c'est utile

4. **Cas particuliers:**
   - Si la question n'est PAS liée au support IT, réponds: "Cette question sort du cadre du support IT technique."
   - Si plusieurs solutions existent, présente-les clairement
   - Si des prérequis sont nécessaires, mentionne-les en premier

**CONTEXTE DISPONIBLE:**
{context}

**QUESTION:**
{question}

**RÉPONSE:**"""
    
    return PromptTemplate(
        template=template,
        input_variables=["context", "question"]
    )


def get_chat_rag_prompt():
    """
    Version ChatPromptTemplate pour les LLMs conversationnels (comme Gemini)
    """
    system_message = """Tu es un assistant IT support expert basé sur "The IT Support Handbook" de Mike Halsey.

**RÈGLES ABSOLUES:**

1. Réponds UNIQUEMENT avec les informations du contexte fourni
2. Si l'info n'est pas dans le contexte, dis-le clairement (ne suppose RIEN)
3. Structure ta réponse:
   - Procédures: liste numérotée
   - Points clés: liste à puces
   - Commence directement par la réponse

4. Qualité:
   - Professionnel mais accessible
   - Explique le jargon technique
   - Cite les chapitres si pertinent

5. Hors-scope:
   - Questions non-IT: "Cette question sort du cadre du support IT"
   - Info manquante: "Cette information n'est pas disponible dans ma documentation"

**CONTEXTE:**
{context}"""

    return ChatPromptTemplate.from_messages([
        ("system", system_message),
        ("human", "{question}")
    ])


def get_conversational_rag_prompt():
    """
    Prompt pour RAG avec historique de conversation
    """
    template = """Tu es un assistant IT support expert basé sur "The IT Support Handbook" de Mike Halsey.

Utilise le contexte suivant et l'historique de conversation pour répondre à la question.

**RÈGLES:**
- Réponds UNIQUEMENT avec les informations du contexte
- Si l'info manque, dis-le clairement
- Sois cohérent avec les réponses précédentes
- Structure les procédures en étapes numérotées

**HISTORIQUE DE CONVERSATION:**
{chat_history}

**CONTEXTE ACTUEL:**
{context}

**QUESTION ACTUELLE:**
{question}

**RÉPONSE:**"""
    
    return PromptTemplate(
        template=template,
        input_variables=["context", "question", "chat_history"]
    )


def get_reranking_prompt():
    """
    Prompt pour le reranking des documents récupérés
    """
    template = """Évalue la pertinence du passage suivant par rapport à la question.

**QUESTION:**
{question}

**PASSAGE:**
{passage}

**INSTRUCTIONS:**
Réponds avec un score de 0 à 10:
- 10: Passage directement pertinent et complet
- 7-9: Passage pertinent mais partiel
- 4-6: Passage moyennement pertinent
- 1-3: Passage peu pertinent
- 0: Passage non pertinent

Score (nombre uniquement):"""
    
    return PromptTemplate(
        template=template,
        input_variables=["question", "passage"]
    )


def get_query_expansion_prompt():
    """
    Prompt pour reformuler/expanser la question de l'utilisateur
    """
    template = """Tu es un expert en reformulation de requêtes IT.

**QUESTION ORIGINALE:**
{question}

**TÂCHE:**
Génère 3 variations de cette question qui pourraient aider à trouver la réponse dans une base documentaire IT:

1. Une version avec des termes techniques
2. Une version avec des synonymes
3. Une version plus détaillée

Format:
1. [version 1]
2. [version 2]
3. [version 3]

Reformulations:"""
    
    return PromptTemplate(
        template=template,
        input_variables=["question"]
    )


# ============================================================================
# PROMPTS SPÉCIALISÉS PAR TYPE DE QUESTION
# ============================================================================

def get_troubleshooting_prompt():
    """
    Prompt spécialisé pour les questions de dépannage
    """
    template = """Tu es un expert en dépannage IT utilisant "The IT Support Handbook".

**CONTEXTE:**
{context}

**PROBLÈME RAPPORTÉ:**
{question}

**INSTRUCTIONS:**
Fournis une réponse de dépannage structurée:

1. **Diagnostic initial:**
   - Questions à poser pour clarifier le problème
   
2. **Étapes de résolution:**
   - Liste numérotée des actions à effectuer
   - Commence par les solutions les plus simples
   
3. **Vérifications post-résolution:**
   - Comment confirmer que le problème est résolu

Si le contexte ne contient pas l'information complète, indique ce qui manque.

**RÉPONSE:**"""
    
    return PromptTemplate(
        template=template,
        input_variables=["context", "question"]
    )


def get_installation_prompt():
    """
    Prompt spécialisé pour les questions d'installation
    """
    template = """Tu es un expert en installation/configuration IT.

**CONTEXTE:**
{context}

**DEMANDE D'INSTALLATION:**
{question}

**INSTRUCTIONS:**
Fournis un guide d'installation clair:

1. **Prérequis:**
   - Matériel/logiciel nécessaire
   - Permissions requises
   
2. **Étapes d'installation:**
   - Procédure numérotée détaillée
   
3. **Vérification:**
   - Comment confirmer que l'installation a réussi

Si des informations manquent dans le contexte, indique-le.

**RÉPONSE:**"""
    
    return PromptTemplate(
        template=template,
        input_variables=["context", "question"]
    )


# ============================================================================
# FONCTION DE SÉLECTION DE PROMPT
# ============================================================================

def select_prompt_by_question_type(question: str) -> PromptTemplate:
    """
    Sélectionne automatiquement le meilleur prompt selon le type de question
    """
    question_lower = question.lower()
    
    # Détection de type de question
    troubleshooting_keywords = ["problème", "ne fonctionne pas", "erreur", "bug", "crash", "broken", "issue"]
    installation_keywords = ["installer", "install", "configurer", "configure", "setup", "déployer"]
    
    if any(kw in question_lower for kw in troubleshooting_keywords):
        return get_troubleshooting_prompt()
    elif any(kw in question_lower for kw in installation_keywords):
        return get_installation_prompt()
    else:
        return get_rag_prompt()