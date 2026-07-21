import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import config

def load_documents(pdf_paths=None):
    """
    Load PDF documents from the specified paths.
    """
    if pdf_paths is None:
        pdf_paths = config.PDF_FILES

    docs = []
    for path in pdf_paths:
        if os.path.exists(path):
            print(f"Loading: {path}")
            loader = PyPDFLoader(path)
            loaded_pages = loader.load()
            document_name = os.path.basename(path)
            for page_number, doc in enumerate(loaded_pages, start=1):
                doc.metadata["document"] = document_name
                doc.metadata["page_number"] = page_number
            docs.extend(loaded_pages)
        else:
            print(f"File not found: {path} - Skipping")
    
    print(f"Loaded {len(docs)} pages total.")
    return docs

def split_documents(docs):
    """
    Split documents into smaller chunks for proper processing.
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", " ", ""]
    )
    chunks = text_splitter.split_documents(docs)
    print(f"Created {len(chunks)} chunks.")
    return chunks
