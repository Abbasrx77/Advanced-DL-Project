"""Compare candidate Ollama models for the RAG and write ``reports/metrics/rag_models.json``.

Usage (one part at a time, nothing else running, so that timings are comparable)::

    python scripts/compare_rag_models.py embeddings
    python scripts/compare_rag_models.py llm
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import ollama
from langchain_text_splitters import RecursiveCharacterTextSplitter

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "knowledge_base" / "raw"
OUT_PATH = ROOT / "reports" / "metrics" / "rag_models.json"

LLMS = ["qwen2.5:3b", "llama3.2:3b"]
# nomic-embed-text was trained with these prefixes; bge-m3 needs none.
EMBEDDERS = {
    "nomic-embed-text": ("search_document: ", "search_query: "),
    "bge-m3": ("", ""),
}
CHUNK_SIZE, CHUNK_OVERLAP = 1000, 150
OPTIONS = {"temperature": 0, "num_ctx": 4096, "num_predict": 300}

# (French question, same question in English, documents that contain the answer)
QUESTIONS = [
    (
        "Quelle hauteur minimale les arbres doivent-ils avoir dans une forêt de feuillus ?",
        "What is the minimum tree height in a broad-leaved forest?",
        ["clc_311"],
    ),
    (
        "Quelle part de conifères faut-il pour parler de forêt de conifères ?",
        "What share of conifers is needed to speak of a coniferous forest?",
        ["clc_312"],
    ),
    (
        "Dans quelle classe range-t-on les vergers de pommiers et de cerisiers ?",
        "Which class do apple and cherry orchards belong to?",
        ["clc_222"],
    ),
    (
        "Comment sont définies les parcelles plantées de vigne ?",
        "How are parcels planted with vines defined?",
        ["clc_221"],
    ),
    (
        "Les céréales et les légumes cultivés en rotation, c'est quelle classe ?",
        "Which class covers cereals and vegetables grown in rotation?",
        ["clc_211"],
    ),
    (
        "Une prairie fauchée pour le foin est-elle un pâturage ?",
        "Is a meadow mown for hay a pasture?",
        ["clc_231"],
    ),
    (
        "Qu'est-ce qui caractérise une pelouse naturelle peu influencée par l'homme ?",
        "What characterises a natural grassland with little human influence?",
        ["clc_321"],
    ),
    (
        "Les prairies alpines au-dessus de la limite des arbres sont-elles naturelles ?",
        "Are alpine meadows above the timberline natural?",
        ["clc_321"],
    ),
    (
        "Quelle largeur minimale une autoroute doit-elle avoir pour être cartographiée ?",
        "What minimum width must a motorway have to be mapped?",
        ["clc_122"],
    ),
    (
        "Un canal artificiel compte-t-il comme un cours d'eau ?",
        "Does an artificial canal count as a water course?",
        ["clc_511"],
    ),
    (
        "Un grand centre commercial fait-il partie des zones industrielles ?",
        "Is a large shopping centre part of industrial areas?",
        ["clc_121"],
    ),
    (
        "Comment reconnaît-on un quartier de maisons avec jardins ?",
        "How do you recognise a neighbourhood of houses with gardens?",
        ["clc_112"],
    ),
    (
        "Les étangs de pisciculture sont-ils des plans d'eau ?",
        "Are fish ponds water bodies?",
        ["clc_512"],
    ),
    (
        "Où commence la mer par rapport à la marée ?",
        "Where does the sea begin relative to the tide?",
        ["clc_523"],
    ),
    (
        "Quelle est la résolution spatiale de la bande proche infrarouge ?",
        "What is the spatial resolution of the near-infrared band?",
        ["sentinel2"],
    ),
    (
        "Tous les combien de jours le satellite repasse-t-il au même endroit ?",
        "How many days pass before the satellite revisits the same place?",
        ["sentinel2"],
    ),
    (
        "Quand le premier satellite de la mission a-t-il été lancé ?",
        "When was the first satellite of the mission launched?",
        ["sentinel2"],
    ),
    (
        "Combien d'images étiquetées contient le jeu de données EuroSAT ?",
        "How many labelled images does the EuroSAT dataset contain?",
        ["eurosat_readme"],
    ),
    (
        "Comment calcule-t-on l'indice de végétation à partir du rouge et du proche infrarouge ?",
        "How is the vegetation index computed from red and near-infrared?",
        ["ndvi"],
    ),
    (
        "Pourquoi les nuages faussent-ils l'indice de végétation ?",
        "Why do clouds distort the vegetation index?",
        ["ndvi"],
    ),
]
# Eight answerable questions, then two that the documents cannot answer.
LLM_QUESTIONS = [QUESTIONS[i][0] for i in (0, 4, 7, 8, 10, 13, 15, 18)] + [
    "Quel est le prix moyen d'un hectare de vigne en France ?",
    "Quelle est la profondeur du lac Léman ?",
]

SYSTEM = (
    "Tu réponds en français, en trois phrases au maximum, uniquement à partir des passages "
    "fournis. Cite la source entre crochets, par exemple [clc_311]. Si les passages ne "
    "contiennent pas la réponse, écris seulement : preuves insuffisantes."
)


def load_chunks() -> list[tuple[str, str]]:
    """Return (document name, text) chunks, without the unfinished project document."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)
    chunks = []
    for path in sorted(RAW_DIR.glob("*.md")):
        if path.stem == "project_confusions":
            continue
        body = path.read_text(encoding="utf-8").split("---", 2)[2]
        chunks += [(path.stem, text) for text in splitter.split_text(body)]
    return chunks


def embed(model: str, texts: list[str]) -> np.ndarray:
    """Embed texts and normalise them, so that a dot product is a cosine similarity."""
    vectors = []
    for i in range(0, len(texts), 16):
        vectors += ollama.embed(model=model, input=texts[i : i + 16], keep_alive="10m").embeddings
    array = np.array(vectors)
    return array / np.linalg.norm(array, axis=1, keepdims=True)


def unload_all() -> None:
    """Unload every model, so that the next call is a cold start."""
    for model in ollama.ps().models:
        ollama.generate(model=model.model, keep_alive=0)
    while ollama.ps().models:
        time.sleep(0.5)


def available_gb() -> float:
    """Memory still available on the machine, in GB."""
    line = next(x for x in open("/proc/meminfo", encoding="ascii") if x.startswith("MemAvailable"))
    return int(line.split()[1]) / 1024**2


def runners_gb() -> float:
    """Resident memory of the Ollama processes (weights included), in GB."""
    total = 0
    for status in Path("/proc").glob("[0-9]*/status"):
        try:
            fields = dict(x.split(":", 1) for x in status.read_text().splitlines() if ":" in x)
        except OSError:  # the process ended while we were reading
            continue
        if fields["Name"].strip().startswith(("ollama", "llama")):
            total += int(fields.get("VmRSS", "0 kB").split()[0])
    return total / 1024**2


def compare_embeddings(chunks: list[tuple[str, str]]) -> dict:
    """Rank of the expected document, for questions in French and in English."""
    results = {}
    for model, (doc_prefix, query_prefix) in EMBEDDERS.items():
        unload_all()
        start = time.perf_counter()
        embed(model, ["test"])
        cold = time.perf_counter() - start
        start = time.perf_counter()
        doc_vectors = embed(model, [doc_prefix + text for _, text in chunks])
        result = {"load_s": round(cold, 2), "corpus_s": round(time.perf_counter() - start, 1)}
        for language, column in (("fr", 0), ("en", 1)):
            ranks, times = [], []
            for question in QUESTIONS:
                start = time.perf_counter()
                vector = embed(model, [query_prefix + question[column]])[0]
                times.append(time.perf_counter() - start)
                order = np.argsort(-(doc_vectors @ vector))
                hits = [chunks[i][0].startswith(tuple(question[2])) for i in order]
                ranks.append(hits.index(True) + 1)
            result[language] = {f"hit@{k}": sum(r <= k for r in ranks) for k in (1, 3, 5)}
            result[language]["mrr"] = round(statistics.mean(1 / r for r in ranks), 3)
            result[language]["ranks"] = ranks
            result[language]["query_ms_median"] = round(1000 * statistics.median(times))
        results[model] = result
        print(model, result, flush=True)
    return results


def ask(model: str, question: str, passages: list[tuple[str, str]], tag: str) -> dict:
    """Ask one question and return the answer with the timings given by Ollama."""
    context = "\n\n".join(f"[{name}]\n{text}" for name, text in passages)
    start = time.perf_counter()
    reply = ollama.chat(
        model=model,
        # The tag comes first: without it, Ollama would reuse the previous prompt and look faster.
        messages=[
            {"role": "system", "content": f"(essai {tag}) {SYSTEM}"},
            {"role": "user", "content": f"Passages :\n{context}\n\nQuestion : {question}"},
        ],
        options=OPTIONS,
        keep_alive="10m",
    )
    return {
        "question": question,
        "total_s": round(time.perf_counter() - start, 2),
        "load_s": round(reply.load_duration / 1e9, 2),
        "prompt_tokens": reply.prompt_eval_count,
        "prompt_tokens_per_s": round(reply.prompt_eval_count / reply.prompt_eval_duration * 1e9, 1),
        "answer_tokens": reply.eval_count,
        "answer_tokens_per_s": round(reply.eval_count / reply.eval_duration * 1e9, 1),
        "sources_given": [name for name, _ in passages],
        "answer": reply.message.content.strip(),
    }


def compare_llms(chunks: list[tuple[str, str]], embedder: str = "bge-m3") -> dict:
    """Latency, memory and answers of each LLM, with 3 then 5 passages."""
    doc_prefix, query_prefix = EMBEDDERS[embedder]
    doc_vectors = embed(embedder, [doc_prefix + text for _, text in chunks])
    top5 = {}
    for question in LLM_QUESTIONS:
        order = np.argsort(-(doc_vectors @ embed(embedder, [query_prefix + question])[0]))[:5]
        top5[question] = [chunks[i] for i in order]

    results = {}
    for model in LLMS:
        unload_all()
        free_before = available_gb()
        first = ask(model, LLM_QUESTIONS[0], top5[LLM_QUESTIONS[0]][:3], f"{model} froid")
        result = {"first_call_3_passages": first}
        print(model, "premier appel", first["total_s"], "s", flush=True)
        for k in (3, 5):
            runs = [ask(model, q, top5[q][:k], f"{model} {k} {q[:12]}") for q in LLM_QUESTIONS]
            totals = [run["total_s"] for run in runs]
            result[f"{k}_passages"] = {
                "median_s": round(statistics.median(totals), 1),
                "max_s": max(totals),
                "runs": runs,
            }
            print(model, k, "passages", totals, flush=True)
        embed(embedder, ["test"])  # both models are now loaded, as in the app
        result["memory_with_embedder"] = {
            "ollama_processes_gb": round(runners_gb(), 2),
            "available_before_gb": round(free_before, 2),
            "available_after_gb": round(available_gb(), 2),
            "ollama_ps_gb": {m.model: round(m.size / 1024**3, 2) for m in ollama.ps().models},
        }
        print(model, result["memory_with_embedder"], flush=True)
        results[model] = result
    return results


def main() -> None:
    """Run one part of the comparison and merge it into the JSON report."""
    part = sys.argv[1]
    chunks = load_chunks()
    report = json.loads(OUT_PATH.read_text(encoding="utf-8")) if OUT_PATH.exists() else {}
    report["protocol"] = {
        "machine": "Intel Core i7-12800H, 16 Go de RAM, sans GPU",
        "chunks": len(chunks),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "embedding_questions": len(QUESTIONS),
        "llm_questions": len(LLM_QUESTIONS),
        "llm_options": OPTIONS,
    }
    report[part] = compare_embeddings(chunks) if part == "embeddings" else compare_llms(chunks)
    OUT_PATH.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
