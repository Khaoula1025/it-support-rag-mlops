from langchain_community.document_loaders import PyPDFLoader
from pathlib import Path


file_path = "ml/data/raw/it-support.pdf"

def pdf_loader(pdf_path):
    
    pdf_file = Path(pdf_path)
    if not pdf_file.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")
    
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    docs[0]
    return docs 

# documents = pdf_loader(file_path)   
# print(len(documents))
