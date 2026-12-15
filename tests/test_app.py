"""Tests for orchestrator and tools (stub mode)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from PIL import Image

os.environ["EUROSAT_USE_STUBS"] = "1"

from src.app.orchestrator import Orchestrator
from src.data.classes import CLASSES
from src.tools._loaders import all_loaded_statuses
from src.tools.classify_tools import classify_baseline, classify_dl, format_predictions_comparison
from src.tools.generate_tool import generate_images
from src.tools.intent_router import resolve_intent_heuristic
from src.tools.langchain_chains import Scenario
from src.tools.langchain_tools import (
    build_langchain_tools,
    invoke_tool,
    tool_catalog,
    tools_by_name,
)
from src.tools.rag_tool import ask_knowledge_base


@pytest.fixture
def rgb_image() -> Image.Image:
    return Image.new("RGB", (64, 64), color=(40, 120, 200))


def test_classify_stubs(rgb_image: Image.Image) -> None:
    b = classify_baseline(rgb_image)
    d = classify_dl(rgb_image)
    assert b.model == "baseline"
    assert d.model == "dl"
    assert b.label in CLASSES
    assert abs(sum(b.probs.values()) - 1.0) < 1e-5


def test_generate_stub() -> None:
    result = generate_images("River", n=2, seed=7)
    assert result.label == "River"
    assert len(result.images) == 2
    assert result.images[0].size == (64, 64)


def test_rag_stub_empty_question() -> None:
    ans = ask_knowledge_base("")
    assert ans.insufficient_evidence


def test_status_forced_stubs() -> None:
    statuses = all_loaded_statuses()
    assert all(st.is_stub for st in statuses.values())


def test_langchain_invoke_classifiers(rgb_image: Image.Image) -> None:
    tools = tools_by_name(build_langchain_tools(image=rgb_image))
    out = invoke_tool(tools, "classify_baseline")
    assert out["backend"] == "stub"
    assert out["model"] == "baseline"


def test_orchestrator_scenario_a(rgb_image: Image.Image) -> None:
    orch = Orchestrator()
    resp = orch.run_classification(rgb_image)
    assert "classify_baseline" in resp.tools_used
    assert len(resp.predictions) == 2
    assert "stub" in resp.text


def test_orchestrator_scenario_b() -> None:
    orch = Orchestrator()
    resp = orch.run_generation_pipeline("Forest", n=2, seed=1)
    assert resp.generation is not None
    assert len(resp.generation.images) == 2
    assert "stub" in resp.text


def test_orchestrator_scenario_c(rgb_image: Image.Image) -> None:
    orch = Orchestrator()
    resp = orch.run_image_question("Qu'est-ce qu'une forêt ?", rgb_image)
    assert resp.rag_answer is not None
    assert "ask_knowledge_base" in resp.tools_used


def test_handle_routes_scenarios(rgb_image: Image.Image) -> None:
    orch = Orchestrator()
    a = orch.handle(Scenario.CLASSIFICATION, image=rgb_image)
    b = orch.handle(Scenario.GENERATION, label="Forest", n=1, seed=1)
    c = orch.handle(Scenario.QUESTION, question="test", image=rgb_image)
    assert a.predictions and b.generation and c.rag_answer


def test_free_text_routes_generation() -> None:
    scenario, extra = resolve_intent_heuristic("Génère 3 images de forêt", has_image=False)
    assert scenario == "generation"
    assert extra["label"] == "Forest"
    assert extra["n"] == 3
    orch = Orchestrator()
    resp = orch.run_free_text("Génère 3 images de forêt")
    assert resp.routed_scenario == "generation"
    assert resp.generation is not None


def test_weight_fingerprint_detects_new_file(tmp_path: Path) -> None:
    from src.tools._loaders import _fingerprint

    joblib = tmp_path / "baseline.joblib"
    assert _fingerprint(joblib, False) == ("missing",)
    joblib.write_bytes(b"fake")
    fp = _fingerprint(joblib, False)
    assert fp[0] == "file"
    joblib.write_bytes(b"updated")
    assert _fingerprint(joblib, False) != fp


def test_langchain_tool_catalog() -> None:
    names = set(tool_catalog())
    assert "classify_baseline" in names
    assert "generate_images" in names


def test_comparison_skips_divergence_with_stub() -> None:
    b = classify_baseline(Image.new("RGB", (64, 64), (0, 0, 0)))
    d = classify_dl(Image.new("RGB", (64, 64), (255, 255, 255)))
    text = format_predictions_comparison([(b, True), (d, True)])
    assert "Divergence" not in text
    assert "stub" in text
