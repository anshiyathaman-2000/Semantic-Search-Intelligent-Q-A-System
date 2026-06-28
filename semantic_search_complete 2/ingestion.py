"""
ingestion.py — Document ingestion & preprocessing pipeline

Supports:
  - Plain text  (.txt)
  - Markdown    (.md)
  - JSON arrays  [{"title":…, "content":…}]
  - Raw strings passed programmatically
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional
from pypdf import PdfReader

import nltk
from tqdm import tqdm


SUPPORTED_EXTENSIONS = {".txt", ".md", ".markdown", ".json", ".pdf"}

# Download required NLTK data once
for pkg in ["punkt", "punkt_tab", "stopwords"]:
    try:
        nltk.data.find(f"tokenizers/{pkg}" if "punkt" in pkg else f"corpora/{pkg}")
    except LookupError:
        nltk.download(pkg, quiet=True)


# ─── Data structures ──────────────────────────────────────────────────────────

@dataclass
class RawDocument:
    """A whole document before chunking."""
    doc_id:   str
    title:    str
    content:  str
    source:   str = ""
    metadata: dict = field(default_factory=dict)


@dataclass
class Chunk:
    """A single text chunk ready for embedding."""
    chunk_id:  str
    doc_id:    str
    title:     str
    text:      str
    source:    str = ""
    chunk_idx: int = 0
    metadata:  dict = field(default_factory=dict)


# ─── Text cleaning ────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    text = re.sub(r"[\r\n]+", "\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[^\x09\x0A\x20-\x7E\u00A0-\uFFFF]", "", text)
    return text.strip()


# ─── Sentence-aware chunker ───────────────────────────────────────────────────

def chunk_text(
    text: str,
    chunk_size: int    = 300,
    chunk_overlap: int = 50,
    min_chunk_len: int = 30,
) -> List[str]:
    """Sliding-window chunker that respects sentence boundaries."""
    sentences = nltk.sent_tokenize(text)
    chunks: List[str] = []
    current_words: List[str] = []

    for sentence in sentences:
        words = sentence.split()
        current_words.extend(words)

        if len(current_words) >= chunk_size:
            chunk_str = " ".join(current_words)
            if len(chunk_str) >= min_chunk_len:
                chunks.append(chunk_str)
            current_words = current_words[-chunk_overlap:] if chunk_overlap else []

    if current_words:
        chunk_str = " ".join(current_words)
        if len(chunk_str) >= min_chunk_len:
            chunks.append(chunk_str)

    return chunks


# ─── File loaders ─────────────────────────────────────────────────────────────

def load_txt(path: Path) -> RawDocument:
    content = path.read_text(encoding="utf-8", errors="ignore")
    return RawDocument(
        doc_id=str(uuid.uuid4()),
        title=path.stem.replace("_", " ").title(),
        content=content,
        source=str(path),
    )


def load_markdown(path: Path) -> RawDocument:
    content = path.read_text(encoding="utf-8", errors="ignore")
    content = re.sub(r"```.*?```", "", content, flags=re.DOTALL)
    content = re.sub(r"`[^`]+`", "", content)
    content = re.sub(r"#+\s*", "", content)
    content = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", content)
    content = re.sub(r"[*_~]{1,3}([^*_~]+)[*_~]{1,3}", r"\1", content)
    return RawDocument(
        doc_id=str(uuid.uuid4()),
        title=path.stem.replace("-", " ").replace("_", " ").title(),
        content=content,
        source=str(path),
    )


def load_json(path: Path) -> List[RawDocument]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict):
        raw = [raw]
    return [
        RawDocument(
            doc_id=item.get("id", str(uuid.uuid4())),
            title=item.get("title", "Untitled"),
            content=item.get("content", item.get("text", "")),
            source=str(path),
            metadata={k: v for k, v in item.items()
                      if k not in ("id", "title", "content", "text")},
        )
        for item in raw
    ]


def load_pdf(path: Path) -> RawDocument:
    reader = PdfReader(str(path))
    content = ""

    for page in reader.pages:
        text = page.extract_text()
        if text:
            content += text + "\n"

    return RawDocument(
        doc_id=str(uuid.uuid4()),
        title=path.stem.replace("_", " ").title(),
        content=content,
        source=str(path),
    )

# ─── Pipeline ─────────────────────────────────────────────────────────────────

class IngestionPipeline:
    """Load → Clean → Chunk → List[Chunk]"""

    def __init__(
        self,
        chunk_size:    int = 300,
        chunk_overlap: int = 50,
        min_chunk_len: int = 30,
    ):
        self.chunk_size    = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_len = min_chunk_len

    def load_file(self, path: Path) -> List[RawDocument]:
     suffix = path.suffix.lower()

     if suffix not in SUPPORTED_EXTENSIONS:
        print(f"[Ingestion] Skipping unsupported: {path}")
        return []

     if suffix == ".txt":
        return [load_txt(path)]

     elif suffix in (".md", ".markdown"):
        return [load_markdown(path)]

     elif suffix == ".json":
        return load_json(path)

     elif suffix == ".pdf":
        return [load_pdf(path)]   # make sure load_pdf function exists

    def load_directory(self, directory: Path) -> List[RawDocument]:
        docs, patterns = [], ["*.txt", "*.md", "*.markdown", "*.json", "*.pdf"]
        files = [f for p in patterns for f in sorted(directory.glob(p))]
        print(f"[Ingestion] Found {len(files)} file(s) in {directory}")
        for f in files:
            docs.extend(self.load_file(f))
        return docs

    def load_raw_texts(
        self, texts: List[str], titles: Optional[List[str]] = None
    ) -> List[RawDocument]:
        titles = titles or [f"Document {i+1}" for i in range(len(texts))]
        return [
            RawDocument(doc_id=str(uuid.uuid4()), title=t, content=c, source="inline")
            for t, c in zip(titles, texts)
        ]

    def process(self, docs: List[RawDocument]) -> List[Chunk]:
        all_chunks: List[Chunk] = []
        for doc in tqdm(docs, desc="Chunking"):
            cleaned = clean_text(doc.content)
            if not cleaned:
                continue
            text_chunks = chunk_text(
                cleaned, self.chunk_size, self.chunk_overlap, self.min_chunk_len
            )
            for idx, ct in enumerate(text_chunks):
                all_chunks.append(Chunk(
                    chunk_id=str(uuid.uuid4()),
                    doc_id=doc.doc_id,
                    title=doc.title,
                    text=ct,
                    source=doc.source,
                    chunk_idx=idx,
                    metadata={**doc.metadata, "total_chunks": len(text_chunks)},
                ))
        print(f"[Ingestion] {len(all_chunks)} chunks from {len(docs)} docs.")
        return all_chunks

    def run(self, source) -> List[Chunk]:
        if isinstance(source, Path):
            docs = self.load_directory(source) if source.is_dir() else self.load_file(source)
        elif isinstance(source, list) and source and isinstance(source[0], str):
            docs = self.load_raw_texts(source)
        else:
            docs = source
        return self.process(docs)