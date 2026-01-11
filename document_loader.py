import os
from typing import List
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import PDF_PATHS, CHUNK_SIZE, CHUNK_OVERLAP


class DocumentLoader:
    """
    Handles loading and splitting PDF documents for the legal RAG system.
    """
    
    def __init__(self, pdf_paths: List[str] = None):
        """
        Initialize the DocumentLoader with PDF paths.
        
        Args:
            pdf_paths: List of paths to PDF files to load. If None, uses default paths from config.
        """
        self.pdf_paths = pdf_paths or PDF_PATHS
    
    def load_documents(self) -> List:
        """
        Load all PDF documents specified in the paths.
        
        Returns:
            List of loaded documents
        """
        docs = []
        
        for path in self.pdf_paths:
            if os.path.exists(path):
                print(f"Loading: {path}")
                loader = PyPDFLoader(path)
                docs.extend(loader.load())
            else:
                print(f"File not found: {path}")
        
        print(f"Loaded {len(docs)} pages total.")
        return docs
    
    def split_documents(self, docs: List) -> List:
        """
        Split loaded documents into chunks.
        
        Args:
            docs: List of documents to split
            
        Returns:
            List of document chunks
        """
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=CHUNK_SIZE, 
            chunk_overlap=CHUNK_OVERLAP
        )
        chunks = text_splitter.split_documents(docs)
        
        print(f"Created {len(chunks)} chunks.")
        return chunks
    
    def load_and_split(self) -> List:
        """
        Load and split documents in one operation.
        
        Returns:
            List of document chunks
        """
        docs = self.load_documents()
        chunks = self.split_documents(docs)
        return chunks


# Example usage
if __name__ == "__main__":
    loader = DocumentLoader()
    chunks = loader.load_and_split()
    print(f"Total chunks created: {len(chunks)}")