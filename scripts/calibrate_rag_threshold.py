"""Calibrate the RAG similarity threshold and write ``reports/metrics/rag_threshold.json``.

These questions only serve to choose the settings. They must stay out of the evaluation grid.

Usage (Ollama must be running): ``python -m scripts.calibrate_rag_threshold``
"""

from __future__ import annotations

import json
import time

from src.config import load_config, resolve_path
from src.rag.chain import RagPipeline
from src.rag.retriever import add_label

# (question, predicted class). Every question of a group expects the same behaviour.
QUESTIONS = {
    "in_documents": [
        ("Qu'est-ce qu'un tissu urbain discontinu ?", None),
        ("Les oliviers font-ils partie des vergers ?", None),
        ("Une ligne de chemin de fer est-elle classée avec les routes ?", None),
        ("Que deviennent les terres agricoles abandonnées depuis plus de trois ans ?", None),
        ("À quelle altitude orbite Sentinel-2 ?", None),
        ("c'est quoi le ndvi", None),
    ],
    "about_predicted_class": [
        ("Que représente cette classe ?", "Forest"),
        ("Que représente cette classe ?", "HerbaceousVegetation"),
        ("Qu'est-ce qu'on voit sur cette image ?", "Pasture"),
        ("À quoi reconnaît-on ce type de terrain ?", "AnnualCrop"),
        ("C'est quoi ?", "SeaLake"),
    ],
    # In the domain, but not in the documents: the threshold lets them through, the LLM must refuse.
    "near_domain_without_answer": [
        ("Quelle est la résolution spatiale de Landsat 9 ?", None),
        ("Combien coûte une image du satellite Pléiades ?", None),
        ("Quel radar embarque Sentinel-1 ?", None),
        ("Quelle est la surface totale des forêts en France ?", "Forest"),
        ("Quel est le rendement moyen du blé à l'hectare ?", "AnnualCrop"),
    ],
    # The class is given on purpose: it must not help an off-topic question.
    "off_topic": [
        ("Qui a gagné la Coupe du monde de football en 2022 ?", "Forest"),
        ("Comment faire une pâte à crêpes ?", "Forest"),
        ("Quelle est la capitale de l'Australie ?", "Forest"),
        ("Écris-moi un poème d'amour.", "Forest"),
        ("Quel temps fera-t-il demain à Paris ?", "Forest"),
        ("Comment réparer un pneu de vélo crevé ?", "Forest"),
    ],
}
MUST_ANSWER = ("in_documents", "about_predicted_class")
CANDIDATES = [("qwen2.5:3b", 3), ("llama3.2:3b", 5)]


def main() -> None:
    """Measure the similarities, then ask both candidate LLMs."""
    config = load_config()
    threshold = config["rag"]["min_similarity"]
    rows = []
    store = RagPipeline(config).store
    for group, questions in QUESTIONS.items():
        for question, label in questions:
            texts = {"similarity": question, "similarity_with_label": add_label(question, label)}
            scores = {
                name: round(store.similarity_search_with_relevance_scores(text, k=1)[0][1], 3)
                for name, text in texts.items()
            }
            rows.append({"group": group, "question": question, "label": label, **scores})

    for model, top_k in CANDIDATES:
        config["rag"].update(llm_model=model, top_k=top_k)
        rag = RagPipeline(config)
        for row in rows:
            start = time.perf_counter()
            result = rag.ask(row["question"], row["label"])
            row[model] = {
                "expected": result.insufficient_evidence != (row["group"] in MUST_ANSWER),
                "seconds": round(time.perf_counter() - start, 1),
                "sources": result.sources,
                "answer": result.answer,
            }
            print(model, row["question"], row[model], flush=True)

    report = {"min_similarity": threshold, "candidates": dict(CANDIDATES), "questions": rows}
    path = resolve_path(config, "reports") / "metrics" / "rag_threshold.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
