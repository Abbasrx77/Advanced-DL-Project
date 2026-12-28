"""Tests of the RAG evaluation (no Ollama needed)."""

from __future__ import annotations

import csv
import json

import pytest

from src.config import load_config, resolve_path
from src.rag import evaluate, ingest


@pytest.mark.parametrize(
    ("expected", "result"),
    [
        ([["cereals"], ["vines", "vignes"]], "oui"),
        ([["cereals"], ["olive"]], "partiel"),
        ([["olive"]], "non"),
        ([], "sans objet"),
    ],
)
def test_find_passages(expected, result):
    assert evaluate.find_passages(["such as cereals", "les vignes"], expected) == result


def make_results(tmp_path, grades):
    """Write a graded table with one line per (passage_found, grade)."""
    questions, rows = [], []
    for i, (found, _) in enumerate(grades, start=1):
        questions.append(
            {
                "id": i,
                "predicted_label": None,
                "question": "Q ?",
                "expected_answer": "A",
                "grading_rule": None,
            }
        )
        rows.append(
            {"id": i, "answer": "R", "sources": ["s"], "passage_found": found, "seconds": 1.0}
        )
    path, results = tmp_path / "grading.csv", {"modele": {"rows": rows}}
    evaluate.write_grading_table(path, questions, results)
    with path.open(encoding="utf-8-sig", newline="") as file:
        table = list(csv.DictReader(file))
    assert all(line[evaluate.GRADE] == "" and line[evaluate.UNSUPPORTED] == "" for line in table)
    for line, (_, grade) in zip(table, grades, strict=True):
        line[evaluate.GRADE], line[evaluate.UNSUPPORTED] = grade, "non"
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    return path, results


def test_wrong_answers_are_split_between_search_and_llm(tmp_path):
    grades = [("oui", "juste"), ("oui", "faux"), ("non", "faux"), ("sans objet", "faux")]
    path, results = make_results(tmp_path, grades)
    evaluate.score(path, results)
    graded = results["modele"]["graded"]
    assert (graded["juste"], graded["faux"]) == (1, 3)
    assert graded["wrong_because_of_search"] == ["3"]
    assert graded["wrong_because_of_llm"] == ["2", "4"]


def test_score_refuses_a_missing_grade(tmp_path):
    path, results = make_results(tmp_path, [("oui", "")])
    with pytest.raises(SystemExit, match="Note manquante"):
        evaluate.score(path, results)


def test_expected_passages_of_the_grid_exist():
    config = load_config()
    base = resolve_path(config, "knowledge_base")
    chunks = ingest.split_documents(ingest.load_documents(base / "raw"), config["rag"])
    texts = [c.page_content for c in chunks]
    for item in json.loads((base / "rag_questions.json").read_text(encoding="utf-8")):
        for options in item["expected_passages"]:
            assert any(o in text for o in options for text in texts), (item["id"], options)
