#!/usr/bin/env python3
"""
Main entry point for the LegalizeAI RAG system with console interface.
This script orchestrates all components to create a complete legal question-answering system.
"""

import os
from config import GROQ_API_KEY
from document_loader import DocumentLoader
from embeddings import EmbeddingModel
from vector_store import VectorStoreManager
from rag_chain import RAGChain
from legal_assistant import LegalAssistant


class LegalizeAIConsoleApp:
    """
    Console interface for the LegalizeAI RAG system.
    """
    
    def __init__(self):
        self.legal_assistant = None
        self.chat_history = []
        self.initialize_system()
    
    def initialize_system(self):
        """
        Initialize all components of the RAG system.
        """
        print("🚀 Starting LegalizeAI RAG System...")
        
        # 1. Load and split documents
        print("📄 Loading documents...")
        document_loader = DocumentLoader()
        chunks = document_loader.load_and_split()
        
        # 2. Initialize embedding model
        print("🔍 Setting up embeddings...")
        embedding_model = EmbeddingModel()
        model = embedding_model.get_model()
        
        # 3. Create or load vector store
        print("💾 Creating vector store...")
        vector_store_manager = VectorStoreManager()
        
        if not vector_store_manager.load_vectorstore(model):
            vector_store_manager.create_vectorstore(chunks, model)
        
        retriever = vector_store_manager.get_retriever()
        
        # 4. Initialize RAG chain
        print("⚙️ Building RAG chain...")
        rag_chain_processor = RAGChain()
        rag_chain_processor.build_chain(retriever)
        rag_chain = rag_chain_processor.get_chain()
        
        # 5. Initialize legal assistant
        print("🤖 Initializing legal assistant...")
        self.legal_assistant = LegalAssistant(rag_chain)
        
        print("✅ System ready!\n")
    
    def process_query(self, message):
        """
        Process a legal query and return the response.
        """
        if not message.strip():
            return "Please enter a valid question."
        
        try:
            # Format chat history as a string
            history_str = "\n".join([f"User: {q}\nAssistant: {a}" for q, a in self.chat_history[-5:]]) # Keep last 5 turns
            
            # Get response from the legal assistant
            response = self.legal_assistant.ask_question(message, history_str)
            
            # Format the response
            if isinstance(response, dict):
                answer = response.get('answer', 'No answer provided.')
                sources = response.get('sources', [])
                
                # Update chat history
                self.chat_history.append((message, answer))
                
                formatted_response = f"{answer}"
                
                # Add source information based on the type of source
                if sources:
                    if any('Legal' in source for source in sources):
                        formatted_response += "\n\nBased on legal documents."
                    elif 'System' in sources:
                        pass # No extra footer for system/greeting responses
                    else:
                        formatted_response += "\n\nSee sources above."
                
                return formatted_response
            else:
                return str(response)
        
        except Exception as e:
            return f"⚠️ An error occurred while processing your question. Please try again."
    
    def display_welcome(self):
        """Display the welcome screen and instructions."""
        print("""
╔════════════════════════════════════════════════════════════════════════════════════════╗
║                                    ⚖️  LegalizeAI                                     ║
║                           Professional Legal Question-Answering System                  ║
║                                 Powered by RAG Technology & AI                          ║
║                                                                                        ║
║                    Ask questions about Pakistan's Constitution, Penal Code,              ║
║                                and legal matters.                                       ║
║                                                                                        ║
║                                   💡 Example Questions:                                ║
║                     • What are the fundamental rights in Pakistan?                     ║
║                     • What is the punishment for theft in Pakistan?                    ║
║                     • Explain the procedure for divorce in Pakistan.                   ║
║                     • What are the powers of the President?                            ║
║                                                                                        ║
║                                   📝 Commands:                                         ║
║                            • Type 'help' to see this screen again                      ║
║                            • Type 'new' to start a new conversation                    ║
║                            • Type 'exit', 'quit', or 'q' to quit                       ║
║                                                                                        ║
║                              Developed By Muhammad Hashir Lodhi                        ║
║                             https://github.com/HashirLodhi                            ║
╚════════════════════════════════════════════════════════════════════════════════════════╝
        """)
    
    def run_console(self):
        """Run the console interface."""
        self.display_welcome()
        
        while True:
            try:
                question = input("\n📝 You: ").strip()
                
                if question.lower() in ['exit', 'quit', 'q']:
                    print("\n👋 Thank you for using LegalizeAI. Goodbye!")
                    break
                elif question.lower() == 'help':
                    self.display_welcome()
                    continue
                elif question.lower() == 'new':
                    self.chat_history = []
                    print("\n🔄 New conversation started.")
                    continue
                
                response = self.process_query(question)
                print(f"\n🤖 LegalizeAI: {response}")
            
            except KeyboardInterrupt:
                print("\n\n👋 Thank you for using LegalizeAI. Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ An error occurred: {str(e)}")
                print("Please try again or type 'help' for instructions.")

def main():
    """
    Main function to run the LegalizeAI system with console interface.
    """
    try:
        print("\n" + "="*80)
        print("⚖️  LegalizeAI - Professional Legal Assistant")
        print("="*80 + "\n")
        
        # Create and run the console app
        app = LegalizeAIConsoleApp()
        app.run_console()
        
    except Exception as e:
        print(f"❌ Error starting LegalizeAI: {str(e)}")
        raise


if __name__ == "__main__":
    main()