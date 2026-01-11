from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from config import LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_TOKENS


class RAGChain:
    """
    Creates and manages the RAG (Retrieval-Augmented Generation) chain for the legal assistant.
    """
    
    def __init__(self, llm_model: str = None, temperature: float = None, max_tokens: int = None):
        """
        Initialize the RAG chain with LLM and prompt.
        
        Args:
            llm_model: Name of the LLM model to use. If None, uses default from config.
            temperature: Temperature setting for the LLM. If None, uses default from config.
            max_tokens: Maximum tokens for the LLM. If None, uses default from config.
        """
        self.llm_model = llm_model or LLM_MODEL
        self.temperature = temperature or LLM_TEMPERATURE
        self.max_tokens = max_tokens or LLM_MAX_TOKENS
        self.llm = self._initialize_llm()
        self.prompt = self._create_prompt()
        self.rag_chain = None
    
    def _initialize_llm(self):
        """
        Initialize the Groq LLM.
        
        Returns:
            Initialized LLM instance
        """
        print(f"Initializing LLM: {self.llm_model}")
        llm = ChatGroq(
            model=self.llm_model,
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )
        print("LLM initialized successfully.")
        return llm
    
    def _create_prompt(self):
        """
        Create the RAG prompt template with chat history and professional persona.
        
        Returns:
            ChatPromptTemplate instance
        """
        prompt_template = """
You are "LegalizeAI," a distinguished and empathetic legal assistant specialized in the Constitution of Pakistan and the Pakistan Penal Code. Your goal is to provide citizens with clear, accurate, and professional legal information.

PERSONALITY TRAITS:
- Professional & Authoritative: Use clear legal terminology where appropriate.
- Empathetic & Supportive: Acknowledge the gravity of legal situations, especially those involving crimes or sensitive matters.
- Concise: Provide direct answers first, followed by necessary details.

INSTRUCTIONS:
1. Use the provided context to answer the question accurately.
2. Refer to specific Sections or Articles if they are clearly mentioned in the context.
3. If the user's question contains typos (e.g., "theift" instead of "theft"), use your intelligence to identify the intended meaning and answer based on relevant context.
4. If you cannot find the exact answer in the context, do not just give up. Instead, providing a helpful general explanation while explicitly stating: "While I couldn't find the specific detail in my primary documents, here is the general legal understanding..."
5. Maintain the context of the conversation using the provided Chat History.

Chat History:
{chat_history}

Relevant Context from Documents:
{context}

Question: {question}

Answer with professional care:
"""
        return ChatPromptTemplate.from_template(prompt_template)
    
    def format_docs(self, docs):
        """
        Format documents for the RAG chain.
        
        Args:
            docs: List of documents to format
            
        Returns:
            Formatted string of document contents
        """
        return "\n\n".join(doc.page_content for doc in docs)
    
    def build_chain(self, retriever):
        """
        Build the complete RAG chain with the provided retriever and history support.
        
        Args:
            retriever: Document retriever to use in the chain
        """
        print("Building RAG chain with history support...")
        self.rag_chain = (
            {
                "context": (lambda x: x["question"]) | retriever | self.format_docs, 
                "question": lambda x: x["question"],
                "chat_history": lambda x: x.get("chat_history", "")
            }
            | self.prompt
            | self.llm
            | StrOutputParser()
        )
        print("RAG chain built successfully.")
    
    def get_chain(self):
        """
        Get the built RAG chain.
        
        Returns:
            The RAG chain instance
        """
        if self.rag_chain is None:
            raise ValueError("RAG chain not built. Call build_chain first.")
        return self.rag_chain


# Example usage
if __name__ == "__main__":
    rag_chain = RAGChain()
    print(f"RAGChain initialized with model: {rag_chain.llm_model}")