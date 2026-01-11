from langchain_community.embeddings import HuggingFaceEmbeddings
from config import EMBEDDING_MODEL_NAME


class EmbeddingModel:
    """
    Handles the setup and management of the embedding model for the legal RAG system.
    """
    
    def __init__(self, model_name: str = None):
        """
        Initialize the embedding model.
        
        Args:
            model_name: Name of the HuggingFace embedding model to use. If None, uses default from config.
        """
        self.model_name = model_name or EMBEDDING_MODEL_NAME
        self.model = self._initialize_model()
    
    def _initialize_model(self):
        """
        Initialize the HuggingFace embedding model.
        
        Returns:
            Initialized embedding model
        """
        print(f"Initializing embedding model: {self.model_name}")
        model = HuggingFaceEmbeddings(model_name=self.model_name)
        print("Embedding model initialized successfully.")
        return model
    
    def get_model(self):
        """
        Get the initialized embedding model.
        
        Returns:
            The embedding model instance
        """
        return self.model


# Example usage
if __name__ == "__main__":
    embedding_model = EmbeddingModel()
    model = embedding_model.get_model()
    print(f"Embedding model ready: {type(model).__name__}")