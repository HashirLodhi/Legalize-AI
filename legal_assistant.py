#!/usr/bin/env python3
"""
Legal Assistant class for the LegalizeAI RAG system.
This class handles legal question answering using the RAG chain.
"""

import os
from typing import Dict, List, Any
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class LegalAssistant:
    """
    Legal assistant that processes questions using the RAG chain.
    """
    
    def __init__(self, rag_chain):
        """
        Initialize the legal assistant with a RAG chain.
        
        Args:
            rag_chain: The RAG chain to use for question answering
        """
        self.rag_chain = rag_chain
    
    def ask_question(self, question: str, chat_history: str = "") -> Dict[str, Any]:
        """
        Ask a legal question and get a response from the RAG system.
        
        Args:
            question: The legal question to answer
            chat_history: String representation of previous conversation turns
            
        Returns:
            Dictionary containing the answer and sources
        """
        try:
            # Handle greetings
            greetings = ["hi", "hello", "hey", "greetings", "howdy", "salam", "assalam", "yo"]
            
            if any(greet in question.lower() for greet in greetings) and len(question.split()) < 5:
                return {
                    "answer": "Hello! I am LegalizeAI, your professional legal assistant specialized in the Constitution of Pakistan and the Pakistan Penal Code. How can I assist you today?",
                    "sources": ["System"]
                }

            # Get response from RAG chain - now passing as a dict for multiple inputs
            response = self.rag_chain.invoke({"question": question, "chat_history": chat_history})
            
            # Check if the response indicates the answer wasn't found in the context
            if "I could not find this information in the provided documents" in response:
                # If question is not in documents, respond appropriately
                return {
                    "answer": f"{response}",
                    "sources": ["Legal Documents"]
                }
            else:
                # RAG provided a valid answer
                return {
                    "answer": response,
                    "sources": ["Legal Documents"]  # In a real implementation, extract actual sources
                }
        
        except Exception as e:
            return {
                "answer": f"Error processing question: {str(e)}",
                "sources": []
            }
