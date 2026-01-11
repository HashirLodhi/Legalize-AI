import os
from langchain_community.embeddings import FastEmbedEmbeddings


class EmbeddingModel:
    """
    Class to manage embedding models.
    Switched to FastEmbed for Vercel compatibility (lightweight).
    """
    
    def __init__(self, model_name="BAAI/bge-small-en-v1.5"):
        self.model_name = model_name
        self.model = FastEmbedEmbeddings(model_name=self.model_name)
    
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