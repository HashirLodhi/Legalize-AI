# ⚖️ Legalize AI

Professional Legal Question-Answering System specialized in Pakistan's legal framework. Powered by RAG (Retrieval-Augmented Generation) technology, this assistant provides accurate information from the **Constitution of Pakistan** and the **Pakistan Penal Code**.

---

## 🚀 Key Features

- **Expert Legal Knowledge**: Specialized in Pakistani legal documents.
- **RAG Architecture**: Uses Retrieval-Augmented Generation for fact-based answers.
- **Persistent Chat History**: Maintains context for follow-up questions.
- **Professional Persona**: Empathetic and precise responses.
- **Clean Console Interface**: Easy-to-use terminal-based interaction.

## 🛠️ Tech Stack

- **LLM**: Groq (Llama 3.3 70B Versatile)
- **Framework**: LangChain
- **Vector Database**: ChromaDB
- **Embeddings**: Sentence-Transformers (`all-MiniLM-L6-v2`)
- **Language**: Python 3.x

## 📁 Project Structure

```text
├── app.py                # Main entry point (Console Interface)
├── config.py             # Configuration and environment variables
├── document_loader.py    # PDF loading and text splitting logic
├── embeddings.py         # Embedding model initialization
├── legal_assistant.py    # Response logic and greeting handler
├── rag_chain.py          # LangChain RAG pipeline construction
├── vector_store.py       # ChromaDB management
├── requirements.txt      # Project dependencies
└── .env                  # API keys (not included in repo)
```

## ⚙️ Installation & Setup

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/HashirLodhi/Legalize-AI.git
   cd "Legalize AI"
   ```

2. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

3. **Configure Environment Variables**:
   Create a `.env` file in the root directory and add your Groq API key:
   ```env
   GROQ_API_KEY=your_groq_api_key_here
   ```

4. **Add Legal Documents**:
   Ensure `Constitution.pdf` and `Pakistan Penal Code.pdf` are in the root directory.

## 🏃 Usage

Run the application using Python:

```bash
python app.py
```

### 📝 Commands
- `help`: Show the welcome screen and instructions.
- `new`: Clear chat history and start a new conversation.
- `exit` / `quit` / `q`: Close the application.

## 💡 Example Questions

- *"What are the fundamental rights in Pakistan?"*
- *"What is the punishment for theft in Pakistan?"*
- *"Explain the powers of the President of Pakistan."*
- *"What is the procedure for filing an appeal in a criminal case?"*

---

## 👤 Developer

**Muhammad Hashir Lodhi**
- GitHub: [@HashirLodhi](https://github.com/HashirLodhi)
- Project: Legalize AI

---
> [!NOTE]
> This tool is for informational purposes only and does not constitute professional legal advice. Always consult with a qualified legal professional for legal matters.
