from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
import os
import sys

# Add the project root to sys.path to import existing modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import GROQ_API_KEY
from document_loader import DocumentLoader
from embeddings import EmbeddingModel
from vector_store import VectorStoreManager
from rag_chain import RAGChain
from legal_assistant import LegalAssistant

app = FastAPI(title="Legalize AI API")

# Global variables for components
legal_assistant = None
# initialized = False # No longer needed with the new initialization logic

class ChatRequest(BaseModel):
    message: str
    history: list = []

def initialize_system():
    """
    Initialize all components of the RAG system.
    On Vercel, we rely on the pre-built chroma_db folder.
    """
    global legal_assistant # Declare global to modify the module-level variable
    
    # if initialized: # No longer needed
    #     return
        
    print("🚀 Initializing Web RAG System...")
    
    # 1. Setup embeddings (FastEmbed is lightweight for Vercel)
    embedding_model = EmbeddingModel()
    model = embedding_model.get_model()
    
    # 2. Load vector store (MUST be pre-built in the repo)
    vector_store_manager = VectorStoreManager()
    if not vector_store_manager.load_vectorstore(model):
        # If DB doesn't exist locally, we create it once
        print("💾 DB not found. Loading documents and creating vector store...")
        document_loader = DocumentLoader()
        chunks = document_loader.load_and_split()
        vector_store_manager.create_vectorstore(chunks, model)
    
    retriever = vector_store_manager.get_retriever()
    
    # 3. Build RAG chain
    rag_chain_processor = RAGChain()
    rag_chain_processor.build_chain(retriever)
    rag_chain = rag_chain_processor.get_chain()
    
    # 4. Initialize legal assistant
    legal_assistant = LegalAssistant(rag_chain) # Assign to the global variable
    # initialized = True # No longer needed
    print("✅ Web System Ready!")

@app.on_event("startup")
async def startup_event():
    initialize_system()

@app.post("/api/chat")
async def chat(request: ChatRequest):
    if not legal_assistant:
        raise HTTPException(status_code=503, detail="System not initialized")
        
    try:
        # Format chat history
        history_str = ""
        if request.history:
            history_turns = []
            for turn in request.history[-5:]: # Last 5 turns
                role = turn.get("role", "User")
                content = turn.get("content", "")
                history_turns.append(f"{role}: {content}")
            history_str = "\n".join(history_turns)
            
        response = legal_assistant.ask_question(request.message, history_str)
        
        if isinstance(response, dict):
            answer = response.get('answer', 'No answer provided.')
            sources = response.get('sources', [])
            return {"answer": answer, "sources": sources}
        else:
            return {"answer": str(response), "sources": []}
            
    except Exception as e:
        print(f"Error in chat endpoint: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))

# Serve static files
# Note: Vercel will handle the frontend via the public directory, 
# but this allows local testing of the full app.
@app.get("/")
async def read_index():
    return FileResponse('public/index.html')

# Mount the rest of the public directory
if os.path.exists("public"):
    app.mount("/", StaticFiles(directory="public", html=True), name="public")
