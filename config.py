import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Configuration constants
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
if not GROQ_API_KEY:
    raise ValueError("Please set GROQ_API_KEY environment variable")

# File paths for legal documents
PDF_PATHS = [
    "Constitution.pdf",           # Constitution document
    "Pakistan Penal Code.pdf"     # Pakistan Penal Code document
]

# Text splitting parameters
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# Embedding model configuration
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Vector store configuration
VECTORSTORE_PERSIST_DIR = "./chroma_db"
RETRIEVER_K = 6

# LLM configuration
LLM_MODEL = "llama-3.3-70b-versatile"
LLM_TEMPERATURE = 1.0
LLM_MAX_TOKENS = 1500

# RAG system save directory
RAG_DIR = "./LegalizeAI"