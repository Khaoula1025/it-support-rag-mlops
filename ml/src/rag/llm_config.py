import os
from typing import Literal


def create_llm(provider: Literal["gemini", "huggingface"] = "gemini", temperature: float = 0.3):
    """
    Créer un LLM (Gemini ou HuggingFace)
    
    Args:
        provider: "gemini" ou "huggingface"
        temperature: Contrôle la créativité (0 = déterministe, 1 = créatif)
    
    Returns:
        Instance du LLM
    """
    
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError("GOOGLE_API_KEY non trouvée dans les variables d'environnement")
        
        llm = ChatGoogleGenerativeAI(
        model="models/gemini-2.5-flash",
        google_api_key=api_key,
        temperature=temperature
     )


        print(f"✅ LLM Gemini chargé (temperature={temperature})")
        
    elif provider == "huggingface":
        from langchain_huggingface import HuggingFaceEndpoint
        
        api_key = os.getenv("HUGGINGFACEHUB_API_TOKEN")
        if not api_key:
            raise ValueError("HUGGINGFACEHUB_API_TOKEN non trouvée dans les variables d'environnement")
        
        llm = HuggingFaceEndpoint(
            repo_id="mistralai/Mistral-7B-Instruct-v0.2",
            huggingfacehub_api_token=api_key,
            temperature=temperature,
            max_new_tokens=512
        )
        print(f"✅ LLM HuggingFace chargé (temperature={temperature})")
    
    else:
        raise ValueError(f"Provider '{provider}' non supporté. Choisissez 'gemini' ou 'huggingface'")
    
    return llm

# import os
# from google import genai
# from dotenv import load_dotenv 

# load_dotenv()
# client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))

# models = client.models.list()

# for model in models:
#     print("=" * 60)
#     print("Name:", model.name)
#     print("Supported methods:", model.supported_generation_methods)
