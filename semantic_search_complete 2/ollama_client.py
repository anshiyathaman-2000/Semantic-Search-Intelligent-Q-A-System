from __future__ import annotations

import json
from typing import Generator, List, Optional

import requests

from config import CONFIG
from vector_store import SearchResult


SYSTEM_PROMPT = """You are a helpful and accurate assistant.
Answer ONLY based on the provided context passages.
If context is insufficient, say so clearly.
Be concise.
"""


def _build_context(results: List[SearchResult]) -> str:
    return "\n\n".join(
        f"[{i}] (Source: {r.title})\n{r.text}"
        for i, r in enumerate(results, 1)
    )


def generate_answer(
    query: str,
    results: List[SearchResult],
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    stream: bool = False,
) -> str | Generator[str, None, None]:

    cfg = CONFIG.ollama
    model = model or cfg.model
    base_url = base_url or cfg.base_url

    # ✅ Build context properly
    context_text = _build_context(results)

    # ✅ Proper RAG prompt
    messages = [
        {
            "role": "system",
            "content": SYSTEM_PROMPT
        },
        {
            "role": "user",
            "content": f"""
Context:
{context_text}

Question:
{query}

Answer using only the context above.
"""
        }
    ]

    payload = {
        "model": model,
        "messages": messages,
        "stream": stream
    }

    try:
        response = requests.post(
            f"{base_url}/api/chat",
            json=payload,
            timeout=350,
            stream=stream,
        )
        response.raise_for_status()

    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            f"Cannot reach Ollama at {base_url}. "
            "Run `ollama serve` and pull a model like `ollama pull llama3`."
        )

    # ✅ Non-stream mode
    if not stream:
        return response.json()["message"]["content"]

    # ✅ Stream mode
    def _stream() -> Generator[str, None, None]:
        for line in response.iter_lines():
            if line:
                chunk = json.loads(line)
                token = chunk.get("message", {}).get("content", "")
                if token:
                    yield token
                if chunk.get("done"):
                    break

    return _stream()


def is_ollama_running(base_url: str | None = None) -> bool:
    try:
        r = requests.get(f"{base_url or CONFIG.ollama.base_url}/api/tags", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def list_models(base_url: str | None = None) -> List[str]:
    try:
        r = requests.get(f"{base_url or CONFIG.ollama.base_url}/api/tags", timeout=5)
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]
    except Exception:
        return []