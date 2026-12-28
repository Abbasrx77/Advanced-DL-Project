"""Evaluate the RAG system on the question grid.

Two steps, because the correctness of the answers is graded by hand:

1. ``python -m src.rag.evaluate`` asks every question to each candidate configuration and writes
   ``reports/metrics/rag.json`` and the table to grade, ``reports/metrics/rag_grading.csv``.
2. ``python -m src.rag.evaluate --score`` reads the grades and adds the scores to ``rag.json``.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import statistics
import time
from pathlib import Path
from typing import Any

import ollama

from src.config import load_config, resolve_path
from src.rag.chain import RagPipeline
from src.rag.retriever import retrieve

GRADE = "juste / partiel / faux"
UNSUPPORTED = "affirmation non étayée (oui / non)"
DEFINITIONS = {
    "affirmation non étayée": "affirmation absente des passages reçus par le LLM, ou présente "
    "dans ces passages mais pour une autre classe",
    "erreur de recherche": "réponse fausse, et le bon passage n'a pas été entièrement retrouvé",
    "erreur du LLM": "réponse fausse alors que le bon passage a été retrouvé, ou réponse donnée "
    "à une question sans réponse dans les documents",
}
WARM_UP = "Quelles sont les limites du NDVI ?"  # not in the grid, only loads the models


def find_passages(passages: list[str], expected: list[list[str]]) -> str:
    """Tell whether the retrieved passages contain what is needed to answer.

    Args:
        passages: Texts given to the LLM.
        expected: Extracts needed for the answer. Each one is a list of accepted alternatives.

    Returns:
        ``"oui"``, ``"partiel"`` (some extracts are missing), ``"non"``, or ``"sans objet"`` when
        the documents do not contain the answer.
    """
    if not expected:
        return "sans objet"
    found = sum(any(text in p for p in passages for text in options) for options in expected)
    return "oui" if found == len(expected) else "partiel" if found else "non"


def evaluate_rag(rag: RagPipeline, questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Ask every question of the grid.

    Args:
        rag: RAG system to evaluate.
        questions: Content of the question grid.

    Returns:
        One row per question: answer, sources, retrieved passages and latency.
    """
    rag.ask(WARM_UP)  # otherwise the first question would also pay for loading the models
    rows = []
    for item in questions:
        question, label = item["question"], item["predicted_label"]
        start = time.perf_counter()
        result = rag.ask(question, label)
        seconds = time.perf_counter() - start
        passages = retrieve(rag.store, question, label, rag.config)
        rows.append(
            {
                "id": item["id"],
                "answer": result.answer,
                "sources": result.sources,
                "refused": result.insufficient_evidence,
                "refusal_expected": not item["expected_passages"],
                "retrieved": [p.metadata["chunk_id"] for p in passages],
                "passage_found": find_passages(
                    [p.page_content for p in passages], item["expected_passages"]
                ),
                "seconds": round(seconds, 1),
            }
        )
        print(rag.config["llm_model"], rows[-1], flush=True)
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Metrics that need no human grading."""
    answerable = [r for r in rows if not r["refusal_expected"]]
    unanswerable = [r for r in rows if r["refusal_expected"]]
    return {
        "questions": len(rows),
        "passage_found": {
            value: sum(r["passage_found"] == value for r in answerable)
            for value in ("oui", "partiel", "non")
        },
        "correct_refusals": f"{sum(r['refused'] for r in unanswerable)}/{len(unanswerable)}",
        "wrong_refusals": f"{sum(r['refused'] for r in answerable)}/{len(answerable)}",
        "median_seconds": statistics.median(r["seconds"] for r in rows),
        "max_seconds": max(r["seconds"] for r in rows),
    }


def write_grading_table(path: Path, questions: list[dict], results: dict[str, Any]) -> None:
    """Write the table to grade by hand. The two last columns are left empty."""
    with path.open("w", encoding="utf-8-sig", newline="") as file:  # utf-8-sig: opens in Excel
        writer = csv.writer(file)
        writer.writerow(
            ["configuration", "id", "classe prédite", "question", "réponse attendue", "critère"]
            + ["réponse obtenue", "sources citées", "bon passage retrouvé", "latence (s)"]
            + [GRADE, UNSUPPORTED]
        )
        for item in questions:  # both answers to a question are side by side
            for name, result in results.items():
                row = next(r for r in result["rows"] if r["id"] == item["id"])
                writer.writerow(
                    [name, item["id"], item["predicted_label"] or "", item["question"]]
                    + [item["expected_answer"], item["grading_rule"] or ""]
                    + [row["answer"], ", ".join(row["sources"])]
                    + [row["passage_found"], row["seconds"], "", ""]
                )


def score(path: Path, results: dict[str, Any]) -> None:
    """Add the hand-made grades to the results, and explain where wrong answers come from."""
    with path.open(encoding="utf-8-sig", newline="") as file:
        table = list(csv.DictReader(file))
    for line in table:
        if line[GRADE] not in ("juste", "partiel", "faux") or line[UNSUPPORTED] not in (
            "oui",
            "non",
        ):
            raise SystemExit(f"Note manquante ou invalide : {line['configuration']} n°{line['id']}")
    for name, result in results.items():
        lines = [line for line in table if line["configuration"] == name]
        wrong = [line for line in lines if line[GRADE] == "faux"]
        # The passage was not (fully) retrieved: the LLM had no chance to answer well.
        search = [w["id"] for w in wrong if w["bon passage retrouvé"] in ("non", "partiel")]
        result["graded"] = {
            **{g: sum(line[GRADE] == g for line in lines) for g in ("juste", "partiel", "faux")},
            "unsupported_claims": sum(line[UNSUPPORTED] == "oui" for line in lines),
            "wrong_because_of_search": search,
            "wrong_because_of_llm": [w["id"] for w in wrong if w["id"] not in search],
        }
        print(name, result["graded"])


def main() -> None:
    """Command-line entry point: ``python -m src.rag.evaluate [--score]``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--score", action="store_true", help="compute the scores after grading")
    args = parser.parse_args()

    config = load_config()
    metrics_dir = resolve_path(config, "reports") / "metrics"
    report_path, table_path = metrics_dir / "rag.json", metrics_dir / "rag_grading.csv"
    if args.score:
        report = json.loads(report_path.read_text(encoding="utf-8"))
        score(table_path, report["results"])
    else:
        if table_path.exists():  # it may already contain grades
            raise SystemExit(f"{table_path} existe déjà : déplacez-le avant de relancer.")
        grid = resolve_path(config, "knowledge_base") / "rag_questions.json"
        questions = json.loads(grid.read_text(encoding="utf-8"))
        results = {}
        for candidate in config["rag"]["candidates"]:
            candidate_config = copy.deepcopy(config)
            candidate_config["rag"].update(candidate)
            rows = evaluate_rag(RagPipeline(candidate_config), questions)
            name = f"{candidate['llm_model']}, {candidate['top_k']} passages"
            results[name] = {"summary": summarize(rows), "rows": rows}
            ollama.generate(model=candidate["llm_model"], keep_alive=0)  # frees the memory
        write_grading_table(table_path, questions, results)
        # The limits are written by hand after the analysis; --score keeps them.
        report = {"definitions": DEFINITIONS, "limits": [], "results": results}
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
