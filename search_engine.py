"""Exa-backed web retrieval and Groq synthesis for Pakistani legal queries."""

import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from langchain_groq import ChatGroq

import config

EXA_SEARCH_URL = "https://api.exa.ai/search"


def search_exa(query: str, num_results: int = 5) -> list[dict]:
    """Return Exa search results containing short page highlights."""
    if not config.EXA_API_KEY:
        raise RuntimeError("EXA_API is not configured")
    payload = {
        "query": f"{query} Pakistan law Pakistani legal system",
        "type": "auto",
        "numResults": num_results,
        "moderation": True,
        "contents": {"highlights": True},
    }
    request = Request(
        EXA_SEARCH_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "x-api-key": config.EXA_API_KEY,
            "Content-Type": "application/json",
            "User-Agent": "LegalizeAI/1.0",
        },
        method="POST",
    )
    with urlopen(request, timeout=30) as response:
        data = json.loads(response.read().decode("utf-8"))
    return data.get("results", [])


def format_exa_results(results: list[dict]) -> str:
    if not results:
        return "No web results were returned by Exa."
    formatted = []
    for index, result in enumerate(results, start=1):
        title = result.get("title") or "Untitled source"
        url = result.get("url") or ""
        published = result.get("publishedDate") or "date unavailable"
        evidence = " ".join(result.get("highlights") or [])[:2500]
        formatted.append(
            f"[Web source {index}]\nTitle: {title}\nURL: {url}\nPublished: {published}\nEvidence: {evidence}"
        )
    return "\n\n".join(formatted)


def synthesize_with_groq(query: str, rag_context: str, web_context: str) -> str:
    llm = ChatGroq(
        model=config.LLM_MODEL_NAME,
        temperature=0.1,
        max_tokens=2000,
        api_key=config.GROQ_API_KEY,
    )
    prompt = f"""You are a legal information assistant limited to Pakistani law.

Rules:
- Provide legal information, not legal advice.
- Use only the supplied local and web evidence. Never guess.
- Preserve local PDF citations exactly, e.g. [Constitution.pdf, p. 12].
- Cite web claims using Markdown links with the supplied title and URL.
- Prefer primary Pakistani government and statutory sources over commentary.
- If the evidence is insufficient, clearly say so.
- Do not claim that a web result supports something absent from its evidence.

USER QUERY:
{query}

LOCAL LEGAL CONTEXT:
{rag_context}

EXA WEB EVIDENCE:
{web_context}

ANSWER:
"""
    response = llm.invoke(prompt)
    return response.content if response and response.content else "I do not have enough supported information to answer."


def search_and_synthesize(query: str, rag_context: str) -> str:
    """Retrieve with Exa, then synthesize local and web evidence with Groq."""
    try:
        results = search_exa(query)
        return synthesize_with_groq(query, rag_context, format_exa_results(results))
    except HTTPError as exc:
        print(f"Exa HTTP error: {exc.code}")
        return "SERVER_BUSY" if exc.code in {429, 500, 502, 503, 504} else "I do not have enough supported information to answer."
    except (URLError, TimeoutError) as exc:
        print(f"Exa connection error: {exc}")
        return "SERVER_BUSY"
    except Exception as exc:
        print(f"Exa/Groq error: {type(exc).__name__}: {exc}")
        return "SERVER_BUSY"
