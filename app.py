import os
import sys
import importlib.util
import inspect
import types

# Windows can cache Hugging Face models without symlink support; suppress the
# repeated advisory because the fallback cache is valid for this application.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

# Gradio 4.x imports HfFolder, which was removed by huggingface_hub 1.x.
# Supplying the legacy token helper keeps this app compatible without
# downgrading the user's shared Python environment.
import huggingface_hub

if not hasattr(huggingface_hub, "HfFolder"):
    class HfFolder:
        @staticmethod
        def get_token():
            return huggingface_hub.get_token()

        @staticmethod
        def save_token(token):
            return huggingface_hub.login(token=token, add_to_git_credential=False)

        @staticmethod
        def delete_token():
            return huggingface_hub.logout()

    huggingface_hub.HfFolder = HfFolder

# The assistant is text-only. Some shared Python environments contain a
# torchaudio build that does not match PyTorch; Transformers then imports the
# broken optional backend while loading sentence-transformers. Hide only that
# optional package from this process.
_original_find_spec = importlib.util.find_spec


def _text_only_find_spec(name, *args, **kwargs):
    if name in {"torchaudio", "torchcodec"} or name.startswith(("torchaudio.", "torchcodec.")):
        return None
    return _original_find_spec(name, *args, **kwargs)


importlib.util.find_spec = _text_only_find_spec

# sentence-transformers 5.x imports TorchCodec modality types eagerly. Provide
# inert placeholders because LegalizeAI embeds text only and never decodes
# audio or video.
_torchcodec = types.ModuleType("torchcodec")
_torchcodec_decoders = types.ModuleType("torchcodec.decoders")


class _UnsupportedMediaDecoder:
    def __init__(self, *args, **kwargs):
        raise RuntimeError("Media decoding is disabled in this text-only application.")


_torchcodec_decoders.AudioDecoder = _UnsupportedMediaDecoder
_torchcodec_decoders.VideoDecoder = _UnsupportedMediaDecoder
_torchcodec.decoders = _torchcodec_decoders
sys.modules.setdefault("torchcodec", _torchcodec)
sys.modules.setdefault("torchcodec.decoders", _torchcodec_decoders)

# Gradio 4.24 uses Starlette's former TemplateResponse(name, context) calling
# convention. Starlette 1.x changed it to TemplateResponse(request, name,
# context). Adapt only legacy calls so the installed packages can coexist.
from starlette.templating import Jinja2Templates

_template_response_parameters = tuple(inspect.signature(Jinja2Templates.TemplateResponse).parameters)
if _template_response_parameters[1:3] == ("request", "name"):
    _starlette_template_response = Jinja2Templates.TemplateResponse

    def _compatible_template_response(self, *args, **kwargs):
        if args and isinstance(args[0], str):
            name = args[0]
            context = args[1] if len(args) > 1 else kwargs.pop("context", {})
            request = context.get("request")
            return _starlette_template_response(
                self, request, name, context, *args[2:], **kwargs
            )
        return _starlette_template_response(self, *args, **kwargs)

    Jinja2Templates.TemplateResponse = _compatible_template_response

# Pydantic emits boolean JSON Schemas for unrestricted/forbidden additional
# properties. Older gradio-client releases assume every schema node is a dict.
from gradio_client import utils as gradio_client_utils

_gradio_schema_to_type = gradio_client_utils._json_schema_to_python_type


def _compatible_schema_to_type(schema, defs):
    if schema is True:
        return "Any"
    if schema is False:
        return "Never"
    return _gradio_schema_to_type(schema, defs)


gradio_client_utils._json_schema_to_python_type = _compatible_schema_to_type

import gradio as gr
import config
import ingestion
import vector_store
import rag_engine
import logic

# Global variable to store the chain
rag_chain = None

def initialize_system_once():
    """
    Initialize the complete system only once.
    """
    global rag_chain
    if rag_chain is not None:
        return rag_chain

    print("Initializing LegalizeAI System...")
    
    # Initialize Embedding Model
    print("Loading embedding model...")
    embedding_model = vector_store.get_embedding_model()
    
    # Check if Vector Store exists
    if os.path.exists(config.CHROMA_DB_DIR) and os.listdir(config.CHROMA_DB_DIR):
        print(f"Loading existing vector store from {config.CHROMA_DB_DIR}...")
        v_store = vector_store.get_vector_store(embedding_model)
    else:
        print("No existing vector store found. Starting ingestion process...")
        docs = ingestion.load_documents()
        if not docs:
            # Create empty placeholder if no docs found to prevent crash, 
            # but warn hard.
            print("CRITICAL WARNING: No documents loaded. App will run but local search will fail.")
            # In a real app we might want to fail, but for UI it's better to stay up
            return None
            
        chunks = ingestion.split_documents(docs)
        print("Creating vector store...")
        v_store = vector_store.create_vector_store(chunks, embedding_model)
        
    # Setup Retriever
    retriever = vector_store.get_retriever(v_store)
    
    # Setup RAG Chain
    print("Initializing RAG chain...")
    rag_chain = rag_engine.create_rag_chain(retriever)
    
    print("System initialization complete!")
    return rag_chain

def chat_response(message, history):
    """
    Gradio chat function.
    """
    try:
        chain = initialize_system_once()
        if not chain:
            return "System Error: Failed to initialize AI chain. Please check server logs."
            
        response = logic.generate_hybrid_response(message, chain)
        return response
    except Exception as e:
        return f"An error occurred: {str(e)}"

# Custom CSS for a professional look
custom_css = """
body { background-color: #f0f2f5; }
footer { visibility: hidden !important; }

/* Custom Developer Footer */
.dev-footer {
    text-align: center;
    padding: 20px;
    margin-top: 30px;
    border-top: 1px solid #e5e7eb;
    color: #4b5563;
    background-color: transparent !important;
}

.dev-footer a {
    display: inline-flex;
    align-items: center;
    justify-content: center;
    margin: 0 10px;
    color: #4b5563;
    text-decoration: none;
    transition: color 0.2s;
}

.dev-footer a:hover {
    color: #1f2937;
}

.dev-footer svg {
    margin-right: 5px;
    width: 20px;
    height: 20px;
    fill: currentColor;
}
"""

# HTML for the footer
footer_html = """
<div class="dev-footer">
    <p>Developed by <strong>Muhammad Hashir Lodhi</strong></p>
    <div>
        <a href="https://github.com/HashirLodhi" target="_blank">
            <svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg"><path d="M12 0C5.37 0 0 5.37 0 12c0 5.31 3.435 9.795 8.205 11.385.6.105.825-.255.825-.57 0-.285-.015-1.05-.015-2.055-3.33.72-4.035-1.605-4.035-1.605-.54-1.38-1.32-1.74-1.32-1.74-1.095-.75.09-.735.09-.735 1.2.09 1.845 1.245 1.845 1.245 1.065 1.83 2.805 1.305 3.495.99.105-.78.42-1.305.765-1.605-2.67-.3-5.46-1.335-5.46-5.925 0-1.305.465-2.385 1.23-3.225-.12-.3-.54-1.53.12-3.18 0 0 1.005-.315 3.3 1.23.96-.27 1.98-.405 3-.405 1.02 0 2.04.135 3 .405 2.28-1.545 3.285-1.23 3.285-1.23.66 1.65.24 2.88.12 3.18.765.84 1.23 1.905 1.23 3.225 0 4.605-2.805 5.625-5.475 5.925.435.375.81 1.095.81 2.22 0 1.605-.015 2.895-.015 3.285 0 .315.225.69.825.57A12.02 12.02 0 0024 12c0-6.63-5.37-12-12-12z"/></svg>
            GitHub
        </a>
        <a href="https://medium.com/@hashirlodhi145" target="_blank">
            <svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg"><path d="M13.54 12a6.8 6.8 0 01-6.77 6.82A6.8 6.8 0 010 12a6.8 6.8 0 016.77-6.82A6.8 6.8 0 0113.54 12zM20.96 12c0 3.54-1.51 6.42-3.38 6.42-1.87 0-3.39-2.88-3.39-6.42s1.52-6.42 3.39-6.42 3.38 2.88 3.38 6.42M24 12c0 3.17-.53 5.75-1.19 5.75-.66 0-1.19-2.58-1.19-5.75s.53-5.75 1.19-5.75C23.47 6.25 24 8.83 24 12z"/></svg>
            Medium
        </a>
        <a href="https://www.linkedin.com/in/hashir-lodhi/" target="_blank">
            <svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg"><path d="M20.447 20.452h-3.554v-5.569c0-1.328-.027-3.037-1.852-3.037-1.853 0-2.136 1.445-2.136 2.939v5.667H9.351V9h3.414v1.561h.046c.477-.9 1.637-1.85 3.37-1.85 3.601 0 4.267 2.37 4.267 5.455v6.286zM5.337 7.433c-1.144 0-2.063-.926-2.063-2.065 0-1.138.92-2.063 2.063-2.063 1.14 0 2.064.925 2.064 2.063 0 1.139-.925 2.065-2.064 2.065zm1.782 13.019H3.555V9h3.564v11.452zM22.225 0H1.771C.792 0 0 .774 0 1.729v20.542C0 23.227.792 24 1.771 24h20.451C23.2 24 24 23.227 24 22.271V1.729C24 .774 23.2 0 22.222 0h.003z"/></svg>
            LinkedIn
        </a>
    </div>
</div>
"""

# Create the Gradio Interface
def create_ui(theme=None):
    initialize_system_once()

    # Define interaction functions
    def interact(message, history):
        if not message:
            return "", history
        
        # Initialize history if strictly None (though usually empty list)
        if history is None: 
            history = []

        # Get response
        try:
            response = chat_response(message, history)
        except Exception as e:
            response = f"Error: {str(e)}"

        # Gradio 4.x uses (user, assistant) chat pairs.
        history.append((message, response))
        return "", history

    def retry_last(history):
        if not history:
            return history, ""
        
        last_user, _ = history.pop()
        return history, last_user

    # Create the Gradio Blocks
    with gr.Blocks(title="LegalizeAI", theme=theme, css=custom_css) as demo:
        gr.Markdown(
            """
            # ⚖️ LegalizeAI
            **Professional Assistant for Pakistani Law**
            
            Consulting the Constitution of Pakistan, Pakistan Penal Code, and Exa web sources.

            > **Disclaimer:** LegalizeAI provides general legal information, not legal advice. For advice about your circumstances, consult a qualified lawyer in Pakistan.
            """
        )
        
        chatbot = gr.Chatbot(
            height=500,
            elem_id="chatbot"
        )
        
        with gr.Row():
            txt = gr.Textbox(
                scale=4,
                show_label=False,
                placeholder="Ask a legal question...",
                container=False,
                autofocus=True
            )
            submit_btn = gr.Button("Send 🚀", scale=1, variant="primary")
        
        with gr.Row():
            retry_btn = gr.Button("Retry 🔄", size="sm")
            clear_btn = gr.Button("Clear 🗑️", size="sm")

        # Example buttons logic
        examples = [
            "What is the punishment for theft in Pakistan?",
            "Explain Article 62 of the Constitution.",
            "What is the procedure after an arrest in Pakistan?",
            "What are my fundamental rights?",
            "Write me a chocolate cake recipe."
        ]
        
        gr.Examples(
            examples=examples,
            inputs=txt
        )

        # Footer
        gr.HTML(footer_html)

        # Event Wiring
        submit_btn.click(interact, [txt, chatbot], [txt, chatbot])
        txt.submit(interact, [txt, chatbot], [txt, chatbot])
        
        retry_btn.click(retry_last, [chatbot], [chatbot, txt]) # Pop last and put in text
        clear_btn.click(lambda: [], None, chatbot, queue=False)

    return demo

def main():
    try:
        # Initialize system once before UI creation if needed, or let UI do it
        initialize_system_once()
        
        # Using a professional theme
        theme = gr.themes.Soft(
            primary_hue="slate",
            secondary_hue="stone",
            neutral_hue="zinc",
            font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"]
        )
        
        # Create UI
        demo = create_ui(theme=theme)
        
        demo.launch(
            server_name="127.0.0.1"
        ) 
    except Exception as e:
        print(f"Fatal Error: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
