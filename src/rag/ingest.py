"""Load the knowledge base documents and build the vector store.

Usage (Ollama must be running): ``python -m src.rag.ingest``
"""

from __future__ import annotations

import re
import unicodedata
import urllib.request
from pathlib import Path
from typing import Any

import yaml
from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from src.config import PROJECT_ROOT, load_config, resolve_path

COLLECTION = "knowledge_base"
UNFINISHED_MARK = "À rédiger"


def load_documents(raw_dir: Path) -> list[Document]:
    """Load the documents of ``knowledge_base/raw/`` (each one listed in ``sources.md``).

    Each file starts with a small YAML header (title, url, license, classes).

    Args:
        raw_dir: Directory containing the raw documents.

    Returns:
        Loaded documents with their source in the metadata.
    """
    documents = []
    for path in sorted(raw_dir.glob("*.md")):
        content = path.read_text(encoding="utf-8")
        if UNFINISHED_MARK in content:
            print(f"Ignoré (encore « {UNFINISHED_MARK} ») : {path.name}")
            continue
        _, header, text = content.split("---", 2)
        info = yaml.safe_load(header)
        metadata = {
            "source": path.stem,
            "title": info["title"],
            "url": info["url"],
            "classes": ", ".join(info["classes"]),
        }
        text = text.strip().split("\n", 1)[1]  # the first line repeats the title
        documents.append(Document(page_content=text.strip(), metadata=metadata))
    return documents


def load_paper(config: dict[str, Any]) -> list[Document]:
    """Load the EuroSAT paper, downloading it from arXiv the first time.

    Its licence does not let us redistribute it, so it stays in a folder ignored by Git. The
    ingestion must work without it: any failure gives an empty list.

    Args:
        config: Project configuration.

    Returns:
        The paper as a single document, or an empty list if it is not available.
    """
    path = resolve_path(config, "knowledge_base") / "local" / "eurosat_paper.pdf"
    try:
        if not path.exists():
            with urllib.request.urlopen(config["rag"]["paper_url"], timeout=30) as response:
                content = response.read()
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(content)
        text = "\n".join(page.extract_text() for page in PdfReader(path).pages)
    except Exception as error:  # no network, broken file...: the paper is optional
        print(f"Article EuroSAT absent, ingestion sans lui ({error})")
        return []
    text = unicodedata.normalize("NFKC", text)  # the PDF uses ligatures: "ﬁ" -> "fi"
    text = re.sub(r"-\n(?=[a-z])", "", text)  # words cut at the end of a line
    text = text[: text.upper().rfind("REFERENCES")]  # the bibliography only adds noise
    metadata = {
        "source": "eurosat_paper",
        "title": "EuroSAT paper (Helber et al., 2019)",
        "url": config["rag"]["paper_url"],
        "classes": "",
    }
    return [Document(page_content=" ".join(text.split()), metadata=metadata)]


def split_documents(documents: list[Document], config: dict[str, Any]) -> list[Document]:
    """Split documents into chunks that can be understood on their own.

    Short sections are grouped until ``chunk_size`` is reached. Each chunk starts with the title
    of its document, and with the title of its section when a long section had to be cut.

    Args:
        documents: Output of :func:`load_documents`.
        config: ``rag`` section of the config (chunking parameters).

    Returns:
        Chunks, keeping the source metadata.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config["chunk_size"],
        chunk_overlap=config["chunk_overlap"],
        separators=["\n## ", "\n\n", "\n", ". ", " "],  # cut between sections first
    )
    chunks = []
    for document in documents:
        section = ""
        for i, text in enumerate(splitter.split_text(document.page_content)):
            if section and not text.startswith("## "):
                # Without its title, a list of what a class does NOT include reads as the opposite.
                text = f"{section}\n{text}"
            titles = re.findall(r"^## .*", text, flags=re.MULTILINE)
            section = titles[-1] if titles else section
            if all(line.startswith("## ") or not line.strip() for line in text.splitlines()):
                continue  # a title alone answers nothing, and the next chunk repeats it
            metadata = {**document.metadata, "chunk_id": f"{document.metadata['source']}#{i}"}
            content = f"{document.metadata['title']}\n{text}"
            chunks.append(Document(page_content=content, metadata=metadata))
    return chunks


def open_vector_store(config: dict[str, Any], check_model: bool = False) -> Chroma:
    """Open the Chroma collection stored on disk (created empty if it does not exist).

    Args:
        config: Project configuration.
        check_model: Fail immediately if Ollama is stopped or the model is not installed.

    Returns:
        The vector store, used by both the ingestion and the retriever.
    """
    embeddings = OllamaEmbeddings(
        model=config["rag"]["embedding_model"],
        keep_alive=config["rag"]["keep_alive"],
        validate_model_on_init=check_model,
    )
    return Chroma(
        collection_name=COLLECTION,
        embedding_function=embeddings,
        persist_directory=str(PROJECT_ROOT / config["rag"]["chroma_dir"]),
        collection_configuration={"hnsw": {"space": "cosine"}},
        client_settings=Settings(anonymized_telemetry=False),  # everything stays local
    )


def build_vector_store(chunks: list[Document], config: dict[str, Any]) -> Path:
    """Embed the chunks with Ollama and persist the vector store.

    Args:
        chunks: Output of :func:`split_documents`.
        config: Project configuration.

    Returns:
        Path to the persisted vector store.
    """
    store = open_vector_store(config, check_model=True)  # before deleting the previous store
    store.reset_collection()  # start from scratch: no duplicates, no deleted document left
    store.add_documents(chunks, ids=[chunk.metadata["chunk_id"] for chunk in chunks])
    return PROJECT_ROOT / config["rag"]["chroma_dir"]


def main() -> None:
    """Command-line entry point: ``python -m src.rag.ingest``."""
    config = load_config()
    documents = load_documents(resolve_path(config, "knowledge_base") / "raw") + load_paper(config)
    chunks = split_documents(documents, config["rag"])
    print(f"{len(documents)} documents, {len(chunks)} chunks. Calcul des embeddings...")
    path = build_vector_store(chunks, config)
    print(f"Base enregistrée dans {path}")


if __name__ == "__main__":
    main()
