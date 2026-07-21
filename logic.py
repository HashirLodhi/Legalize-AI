import random

import search_engine
from query_classifier import classify_query


DISCLAIMER = "**Disclaimer:** LegalizeAI provides general legal information, not legal advice. For advice about your circumstances, consult a qualified lawyer in Pakistan."


def generate_hybrid_response(question, rag_chain):
    """Generate a categorized, grounded response using local RAG and search."""
    category = classify_query(question)
    print(f"\nAnalyzing ({category}): {question}...")

    if category == "out-of-scope":
        return f"{DISCLAIMER}\n\n**Category:** Out of scope\n\nI specialize only in Pakistani law. I cannot assist with this query."

    try:
        rag_response = rag_chain.invoke(question)
    except Exception as exc:
        print(f"RAG Error: {exc}")
        rag_response = "The local legal documents could not be retrieved."

    print("Fetching information from Gemini (Context + Web)...")
    final_answer = search_engine.search_and_synthesize(question, rag_response)
    heading = f"{DISCLAIMER}\n\n**Category:** {category.title()}\n\n"

    if final_answer == "SERVER_BUSY":
        return heading + "**Service unavailable:** The AI server is currently busy. Please try again shortly."
    if "I specialize only in Pakistani Law" in final_answer:
        return heading + final_answer

    closings = [
        "Need clarification on any point?",
        "Would you like to explore related case law?",
        "Would you like information about the relevant court procedure?",
        "Ask me if you need further detail on this topic.",
    ]
    return f"{heading}{final_answer}\n\n_{random.choice(closings)}_"
