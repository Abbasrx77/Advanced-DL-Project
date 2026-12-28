"""Compare chunk sizes for the RAG and write ``reports/metrics/rag_chunking.json``.

For each question, we look for the rank of the first chunk that contains the answer itself, not
only of the first chunk coming from the right document.

Usage (Ollama must be running): ``python -m scripts.compare_rag_chunking``
"""

from __future__ import annotations

import json
import re

import numpy as np
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from scripts.compare_rag_models import QUESTIONS, embed
from src.config import load_config, resolve_path
from src.rag.ingest import load_documents, load_paper, split_documents

# Text (regular expression) that the right passage must contain, in the order of QUESTIONS.
EVIDENCE = [
    "minimum tree height",
    "75 %",
    "apples, pears",
    "planted with vines",
    "such as cereals|normally under a crop rotation",
    "form of hay|mechanical harvesting",
    "under no or moderate human influence",
    "above the timberline",
    "inimum width",
    "Includes canals|artificial canals",
    "large shopping centres",
    "houses with gardens|with private gardens",
    "fish ponds, water surfaces",
    "owest tide limit",
    r"Band 8 \(NIR\)",
    "completed in 5 days",
    "23 June 2015",
    "27,000|27 000",
    r"NDVI = \(NIR",
    "Clouds: Deep",
]
CASES = [(q[0], q[2], evidence) for q, evidence in zip(QUESTIONS, EVIDENCE, strict=True)]
CASES[17] = (CASES[17][0], ["eurosat", "project_dataset"], CASES[17][2])
CASES += [
    ("Quelles sont les dix classes d'EuroSAT ?", ["project_dataset"], "Les 10 classes sont"),
    ("Combien d'images de pâturage contient le projet ?", ["project_dataset"], "Pasture : 2 000"),
]


def split_simple(documents: list[Document], rag: dict) -> list[Document]:
    """Usual splitting, without adding any title to the chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=rag["chunk_size"], chunk_overlap=rag["chunk_overlap"]
    )
    return splitter.split_documents(documents)


def lost_exclusions(documents: list[Document], chunks: list[Document]) -> int:
    """Count excluded items found in a chunk that does not say they are excluded."""
    count = 0
    for document in documents:
        for section in re.split(r"\n(?=## )", document.page_content):
            if not re.match("## This class (is not|excludes)", section):
                continue
            for item in re.findall(r"^- .+", section, flags=re.MULTILINE):
                count += any(
                    item in c.page_content
                    and not re.search("not applicable|excludes", c.page_content)
                    for c in chunks
                    if c.metadata["source"] == document.metadata["source"]
                )
    return count


def main() -> None:
    """Evaluate each configuration and write the report."""
    config = load_config()
    model = config["rag"]["embedding_model"]
    documents = load_documents(resolve_path(config, "knowledge_base") / "raw") + load_paper(config)
    questions = embed(model, [question for question, _, _ in CASES])

    results = []
    for strategy, size in [("simple", 1000), *(("titres", s) for s in (500, 800, 1000, 1500))]:
        rag = {"chunk_size": size, "chunk_overlap": int(0.15 * size)}
        chunks = (split_simple if strategy == "simple" else split_documents)(documents, rag)
        vectors = embed(model, [c.page_content for c in chunks])
        ranks = []
        for (_, sources, evidence), question in zip(CASES, questions, strict=True):
            order = np.argsort(-(vectors @ question))
            good = [
                chunks[i].metadata["source"].startswith(tuple(sources))
                and re.search(evidence, chunks[i].page_content) is not None
                for i in order
            ]
            ranks.append(good.index(True) + 1)
        results.append(
            {
                "strategy": strategy,
                **rag,
                "chunks": len(chunks),
                "mean_length": round(np.mean([len(c.page_content) for c in chunks])),
                **{f"passage_hit@{k}": sum(r <= k for r in ranks) for k in (1, 3, 5)},
                "questions": len(CASES),
                "exclusions_without_title": lost_exclusions(documents, chunks),
                "ranks": ranks,
            }
        )
        print(results[-1], flush=True)
    path = resolve_path(config, "reports") / "metrics" / "rag_chunking.json"
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
