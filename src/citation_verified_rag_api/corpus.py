"""Small sample corpus shipped for demos and evaluation.

This is SAMPLE DATA written for this project: short, factual documents about
Pakistan's water system and about evaluating AI agents / RAG systems. It is
deliberately small so the evaluation set can label gold documents by hand.
Replace it with your own corpus via ``POST /documents`` or
``RagPipeline.ingest`` — nothing in the pipeline depends on this content.
"""

from __future__ import annotations

import json
from pathlib import Path

from .types import Document

SAMPLE_DOCUMENTS: tuple[Document, ...] = (
    Document(
        id="indus-river",
        title="The Indus River system",
        text=(
            "The Indus River originates on the Tibetan Plateau and flows through "
            "northern Pakistan before reaching the Arabian Sea near Karachi. "
            "The river is about 3,180 kilometres long, making it one of the "
            "longest rivers in Asia. Its main eastern tributaries are the "
            "Jhelum, Chenab, Ravi, Beas and Sutlej rivers. Seasonal monsoon "
            "rainfall and melting Himalayan glaciers feed the river, so its "
            "flow is much higher in summer than in winter. The Indus basin "
            "supports most of Pakistan's agriculture and a large share of its "
            "population."
        ),
    ),
    Document(
        id="tarbela-dam",
        title="Tarbela Dam",
        text=(
            "Tarbela Dam is built on the Indus River in Khyber Pakhtunkhwa "
            "province. Construction of the dam was completed in 1976. The "
            "reservoir stores Indus floodwater during the summer monsoon and "
            "releases it for irrigation during the dry winter season. Tarbela "
            "is also one of Pakistan's largest sources of hydroelectric power. "
            "Sedimentation has gradually reduced the storage capacity of the "
            "reservoir since it was built."
        ),
    ),
    Document(
        id="mangla-dam",
        title="Mangla Dam",
        text=(
            "Mangla Dam is built on the Jhelum River in Azad Kashmir. The dam "
            "was completed in 1967 as part of the Indus Basin Project. Its "
            "reservoir supplies irrigation water to the Punjab plains through "
            "a network of canals. Mangla also generates hydroelectric power "
            "for the national grid. A later raising project increased the "
            "height of the dam to expand its storage capacity."
        ),
    ),
    Document(
        id="irrigation-pakistan",
        title="Irrigation in Pakistan",
        text=(
            "Pakistan operates one of the largest contiguous irrigation "
            "systems in the world. Barrages on the Indus and its tributaries "
            "divert river water into canals that carry it to farms across "
            "Punjab and Sindh. Wheat, cotton, rice and sugarcane are major "
            "irrigated crops. Waterlogging and soil salinity are persistent "
            "problems where drainage is poor. Groundwater pumping from tube "
            "wells supplements canal water, especially where canal supplies "
            "are unreliable."
        ),
    ),
    Document(
        id="floods-pakistan",
        title="Flooding in Pakistan",
        text=(
            "Monsoon flooding is a recurring hazard in Pakistan, particularly "
            "along the Indus River and its tributaries. The 2010 floods "
            "affected millions of people and damaged crops, homes and "
            "infrastructure across several provinces. Embankments and levees "
            "protect some settlements, but they can fail when river flows "
            "exceed design limits. Early warning systems and floodplain "
            "zoning reduce losses by giving communities time to evacuate. "
            "Glacial lake outburst floods are an additional risk in the "
            "mountainous north."
        ),
    ),
    Document(
        id="groundwater",
        title="Groundwater use",
        text=(
            "Groundwater is a major source of drinking water and irrigation "
            "in Pakistan. Farmers pump groundwater with tube wells when canal "
            "water is scarce or arrives at the wrong time. Excessive pumping "
            "lowers the water table, which increases pumping costs and can "
            "dry up shallow wells. In coastal areas near the Indus delta, "
            "over-pumping can draw seawater into freshwater aquifers. "
            "Recharge from rainfall, rivers and canals replenishes aquifers, "
            "but recharge is slower than extraction in many districts."
        ),
    ),
    Document(
        id="rag-verification",
        title="Citation verification in retrieval-augmented generation",
        text=(
            "Retrieval-augmented generation systems retrieve documents and "
            "then generate an answer conditioned on those documents. A common "
            "failure is a fluent answer whose claims are not supported by "
            "the retrieved evidence. Citation verification checks each claim "
            "in the answer against the source chunks it cites. Unsupported "
            "claims can be removed, flagged for review, or used to trigger "
            "abstention when the evidence is too weak. Faithfulness metrics "
            "measure the fraction of answer claims that are supported by the "
            "retrieved context."
        ),
    ),
    Document(
        id="agent-evaluation",
        title="Evaluating AI agents",
        text=(
            "Evaluating an AI agent requires tasks with checkable outcomes, "
            "not just plausible-looking transcripts. Task success rate "
            "measures how often the agent reaches the goal state. Cost and "
            "latency matter because an agent that succeeds slowly or "
            "expensively may still be unusable in production. Held-out tasks "
            "that the agent was not tuned on give a more honest estimate of "
            "generalisation. Human review of failures reveals error classes "
            "that aggregate metrics hide."
        ),
    ),
    Document(
        id="embeddings-retrieval",
        title="Embeddings and vector retrieval",
        text=(
            "Text embeddings map sentences or passages to vectors so that "
            "semantically similar texts lie close together. Cosine "
            "similarity is the standard measure for comparing embedding "
            "vectors. TF-IDF is a lexical baseline that weights rare terms "
            "more heavily than common terms. Dense embedding models usually "
            "retrieve paraphrases better than TF-IDF, but TF-IDF remains "
            "strong for exact names, codes and rare technical terms. Hybrid "
            "retrieval combines lexical and dense scores to get both "
            "behaviours."
        ),
    ),
)


def load_sample_corpus() -> list[Document]:
    """Return the built-in sample documents (fresh list each call)."""
    return list(SAMPLE_DOCUMENTS)


def load_corpus_json(path: str | Path) -> list[Document]:
    """Load documents from a JSON file: a list of {id, title, text} objects.

    Malformed entries raise ``ValueError`` naming the entry index and the
    offending field, instead of a bare ``KeyError``/``TypeError`` or a
    silently stringified ``null`` title. Extra fields are ignored so
    corpora can carry their own metadata alongside the required keys.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("corpus file must contain a JSON list of documents")
    documents: list[Document] = []
    for index, entry in enumerate(data):
        if not isinstance(entry, dict):
            raise ValueError(
                f"corpus entry {index} must be an object with id, title and text"
            )
        fields: dict[str, str] = {}
        for field in ("id", "title", "text"):
            value = entry.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"corpus entry {index}: {field!r} must be a non-empty string"
                )
            fields[field] = value
        documents.append(Document(**fields))
    return documents
