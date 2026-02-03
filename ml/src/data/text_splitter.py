from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from typing import List

def split_documents(documents, chunk_size=1200, chunk_overlap=300):
    """
    Split documents into smaller chunks while keeping metadata.
    
    AMÉLIORATIONS:
    - Chunk size augmenté à 1200 (au lieu de 500) pour plus de contexte
    - Overlap augmenté à 300 (au lieu de 50) pour meilleure continuité
    - Séparateurs personnalisés pour respecter la structure du document

    Args:
        documents (List[Document]): Input documents (page-level)
        chunk_size (int): Max characters per chunk (recommandé: 1000-1500)
        chunk_overlap (int): Overlap between chunks (recommandé: 20-30% du chunk_size)

    Returns:
        List[Document]: Chunked documents with preserved metadata
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        # Séparateurs personnalisés pour IT documentation
        separators=[
            "\n\n\n",      # Sections principales
            "\n\n",        # Paragraphes  
            "\n",          # Lignes
            ". ",          # Phrases
            ", ",          # Virgules
            " ",           # Mots
            ""
        ],
        length_function=len,
        is_separator_regex=False
    )

    chunked_docs = text_splitter.split_documents(documents)
    
    # Enrichir les métadonnées
    enriched_chunks = enrich_chunk_metadata(chunked_docs)
    
    return enriched_chunks


def enrich_chunk_metadata(chunks: List[Document]) -> List[Document]:
    """
    Enrichit les chunks avec des métadonnées contextuelles
    pour améliorer la recherche
    """
    enriched = []
    
    for i, chunk in enumerate(chunks):
        text = chunk.page_content.lower()
        
        # Détection automatique du type de contenu
        content_type = detect_content_type(text)
        
        # Enrichir les métadonnées existantes
        chunk.metadata.update({
            "chunk_id": i,
            "content_type": content_type,
            "char_count": len(chunk.page_content),
            "has_steps": is_procedural(text),
            "has_code": has_code_snippet(text),
            "has_error_info": has_error_keywords(text),
            "topic": extract_topic(text)
        })
        
        enriched.append(chunk)
    
    return enriched


def detect_content_type(text: str) -> str:
    """Détecte le type de contenu du chunk"""
    text_lower = text.lower()
    
    if any(word in text_lower for word in ["step", "étape", "first", "then", "next", "finally"]):
        return "procedure"
    elif any(word in text_lower for word in ["troubleshoot", "dépannage", "problem", "issue", "fix"]):
        return "troubleshooting"
    elif any(word in text_lower for word in ["error", "warning", "critical", "failure"]):
        return "error_handling"
    elif any(word in text_lower for word in ["install", "configure", "setup", "deployment"]):
        return "installation"
    elif any(word in text_lower for word in ["chapter", "introduction", "overview"]):
        return "conceptual"
    else:
        return "general"


def is_procedural(text: str) -> bool:
    """Vérifie si le texte contient des étapes procédurales"""
    procedural_markers = [
        "step", "étape", "1.", "2.", "first", "then", "next", 
        "finally", "follow", "procedure", "procédure"
    ]
    return any(marker in text for marker in procedural_markers)


def has_code_snippet(text: str) -> bool:
    """Vérifie la présence de code ou commandes"""
    code_markers = ["```", "command", "cmd", "powershell", "bash", "script", "execute"]
    return any(marker in text for marker in code_markers)


def has_error_keywords(text: str) -> bool:
    """Vérifie la présence d'informations sur les erreurs"""
    error_keywords = [
        "error", "erreur", "warning", "avertissement", "critical", 
        "critique", "failure", "échec", "0x", "exception"
    ]
    return any(keyword in text for keyword in error_keywords)


def extract_topic(text: str) -> str:
    """Extrait le topic principal du chunk"""
    topics = {
        "network": ["network", "réseau", "wifi", "ethernet", "connection", "ip address"],
        "printer": ["printer", "imprimante", "print", "impression"],
        "password": ["password", "mot de passe", "credential", "authentication"],
        "software": ["software", "logiciel", "application", "install", "update"],
        "hardware": ["hardware", "matériel", "device", "périphérique", "driver"],
        "email": ["email", "outlook", "mail", "message"],
        "security": ["security", "sécurité", "firewall", "antivirus", "malware"],
        "storage": ["storage", "disk", "disque", "backup", "sauvegarde"],
        "performance": ["performance", "slow", "lent", "crash", "freeze"]
    }
    
    text_lower = text.lower()
    for topic, keywords in topics.items():
        if any(keyword in text_lower for keyword in keywords):
            return topic
    
    return "general"


# ============================================================================
# FONCTIONS DE VALIDATION
# ============================================================================

def validate_chunks(chunks: List[Document], min_size: int = 100) -> List[Document]:
    """
    Valide et filtre les chunks trop petits ou vides
    """
    valid_chunks = []
    
    for chunk in chunks:
        # Ignorer les chunks trop petits
        if len(chunk.page_content.strip()) < min_size:
            continue
            
        # Ignorer les chunks qui sont juste des numéros de page ou headers
        if chunk.page_content.strip().isdigit():
            continue
            
        valid_chunks.append(chunk)
    
    print(f"   ✅ Chunks validés: {len(valid_chunks)}/{len(chunks)}")
    return valid_chunks


# ============================================================================
# FONCTION UTILITAIRE POUR DEBUGGING
# ============================================================================

def analyze_chunks(chunks: List[Document]) -> dict:
    """
    Analyse les statistiques des chunks pour debugging
    """
    stats = {
        "total_chunks": len(chunks),
        "avg_chunk_size": sum(len(c.page_content) for c in chunks) / len(chunks) if chunks else 0,
        "content_types": {},
        "topics": {},
        "with_steps": sum(1 for c in chunks if c.metadata.get("has_steps", False)),
        "with_code": sum(1 for c in chunks if c.metadata.get("has_code", False)),
        "with_errors": sum(1 for c in chunks if c.metadata.get("has_error_info", False))
    }
    
    for chunk in chunks:
        content_type = chunk.metadata.get("content_type", "unknown")
        topic = chunk.metadata.get("topic", "unknown")
        
        stats["content_types"][content_type] = stats["content_types"].get(content_type, 0) + 1
        stats["topics"][topic] = stats["topics"].get(topic, 0) + 1
    
    return stats