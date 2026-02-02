from langchain_text_splitters import RecursiveCharacterTextSplitter

def split_documents(documents, chunk_size=1000, chunk_overlap=200):
    """
    Split documents into smaller chunks while keeping metadata.

    Args:
        documents (List[Document]): Input documents (page-level)
        chunk_size (int): Max characters per chunk
        chunk_overlap (int): Overlap between chunks

    Returns:
        List[Document]: Chunked documents with preserved metadata
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )

    chunked_docs = text_splitter.split_documents(documents)
    return chunked_docs

