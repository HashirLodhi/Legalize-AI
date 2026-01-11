import os
from langchain_community.vectorstores import Chroma
from config import VECTORSTORE_PERSIST_DIR, RETRIEVER_K


class VectorStoreManager:
    """
    Manages the Chroma vector store for the legal RAG system.
    Handles creation, loading, and retrieval from the vector store.
    """
    
    def __init__(self, persist_dir: str = None, retriever_k: int = None):
        """
        Initialize the vector store manager.
        
        Args:
            persist_dir: Directory to persist the vector store. If None, uses default from config.
            retriever_k: Number of documents to retrieve. If None, uses default from config.
        """
        self.persist_dir = persist_dir or VECTORSTORE_PERSIST_DIR
        self.retriever_k = retriever_k or RETRIEVER_K
        self.vectorstore = None
        self.retriever = None
    
    def create_vectorstore(self, documents, embedding_model):
        """
        Create a vector store from documents using the provided embedding model.
        
        Args:
            documents: List of document chunks to store
            embedding_model: The embedding model to use for vectorization
        """
        print("Creating vector store...")
        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=embedding_model,
            persist_directory=self.persist_dir
        )
        print(f"Vector store created and persisted to {self.persist_dir}")
        
        # Create retriever
        self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": self.retriever_k})
        print(f"Retriever created with k={self.retriever_k}")
    
    def load_vectorstore(self, embedding_model):
        """
        Load an existing vector store from disk.
        
        Args:
            embedding_model: The embedding model to use for the loaded vector store
        """
        if os.path.exists(self.persist_dir):
            print(f"Loading vector store from {self.persist_dir}...")
            self.vectorstore = Chroma(
                persist_directory=self.persist_dir,
                embedding_function=embedding_model
            )
            self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": self.retriever_k})
            print("Vector store loaded successfully.")
        else:
            print(f"No existing vector store found at {self.persist_dir}")
            return False
        return True
    
    def get_retriever(self):
        """
        Get the retriever for the vector store.
        
        Returns:
            The retriever instance
        """
        if self.retriever is None:
            raise ValueError("Vector store not initialized. Call create_vectorstore or load_vectorstore first.")
        return self.retriever
    
    def similarity_search(self, query: str, k: int = None):
        """
        Perform similarity search in the vector store.
        
        Args:
            query: Query string to search for
            k: Number of results to return (optional, defaults to retriever_k)
            
        Returns:
            List of similar documents
        """
        if self.vectorstore is None:
            raise ValueError("Vector store not initialized. Call create_vectorstore or load_vectorstore first.")
        
        k = k or self.retriever_k
        return self.vectorstore.similarity_search(query, k=k)


# Example usage
if __name__ == "__main__":
    # This would require documents and an embedding model to run
    print("VectorStoreManager ready for use with documents and embedding model.")