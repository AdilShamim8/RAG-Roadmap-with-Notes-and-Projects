"""Module 07 example: knowledge-graph RAG on a small entity graph (framework-free).

Run:  python "Module 07/examples/01_graph_rag.py"

Builds a tiny knowledge graph from triples, answers a multi-hop question by
graph traversal, and compares against plain vector retrieval. Educational
implementation: the point is to see WHY graph retrieval answers multi-hop
questions that chunk retrieval cannot.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rag_engineering.embeddings import HashEmbedder  # noqa: E402
from rag_engineering.schemas import Chunk, DocumentMetadata  # noqa: E402
from rag_engineering.stores import InMemoryVectorStore  # noqa: E402

# Triple store: (subject, relation, object)
TRIPLES = [
    ("ada", "wrote", "first_algorithm"),
    ("first_algorithm", "described_in", "analytical_engine_notes"),
    ("analytical_engine_notes", "published_in", "1843"),
    ("analytical_engine", "designed_by", "charles_babbage"),
    ("charles_babbage", "collaborated_with", "ada"),
    ("analytical_engine_notes", "about_machine", "analytical_engine"),
    ("ada", "full_name", "augusta_ada_king_noel_countess_of_lovelace"),
    ("analytical_engine", "era", "victorian"),
]

# The same knowledge as flat text chunks (for the vector side)
TEXTS = {
    "t-ada": "Ada Lovelace wrote the first algorithm. Her full name was Augusta Ada King Noel, Countess of Lovelace.",
    "t-engine": "The Analytical Engine was designed by Charles Babbage in the Victorian era.",
    "t-notes": "The notes about the Analytical Engine were published in 1843. They described the machine and contained the first algorithm.",
    "t-collab": "Charles Babbage collaborated with Ada Lovelace on the Analytical Engine project.",
}

MULTIHOP_QUESTION = "In which year were the notes describing the machine designed by Ada's collaborator published?"


class MiniKnowledgeGraph:
    def __init__(self, triples: list[tuple[str, str, str]]) -> None:
        self.triples = triples
        self.by_subject: dict[str, list[tuple[str, str]]] = {}
        self.by_object: dict[str, list[tuple[str, str]]] = {}
        for s, r, o in triples:
            self.by_subject.setdefault(s, []).append((r, o))
            self.by_object.setdefault(o, []).append((r, s))

    def neighbors(self, entity: str) -> list[tuple[str, str, str]]:
        return [(entity, r, o) for r, o in self.by_subject.get(entity, [])] + [
            (s, r, entity) for r, s in self.by_object.get(entity, [])
        ]

    def objects_of(self, subject: str, relation: str) -> list[str]:
        return [o for r, o in self.by_subject.get(subject, []) if r == relation]

    def reverse_objects_of(self, obj: str, relation: str) -> list[str]:
        """Entities linked TO obj via relation (obj is the object, find subjects)."""
        return [s for r, s in self.by_object.get(obj, []) if r == relation]

    def subjects_of(self, relation: str, obj: str) -> list[str]:
        return [s for r, s in self.by_object.get(obj, []) if r == relation]

    def answer_multi_hop(self, hops: list[tuple[str, str]]) -> list[str]:
        """Follow relation hops: [('ada','collaborated_with' reversed), ...].

        Hops given as (start_entities, relation) chains; each step expands the
        frontier along one relation in either direction.
        """
        frontier = [hops[0][0]]
        for _, relation in hops:
            next_frontier: list[str] = []
            for e in frontier:
                next_frontier.extend(self.objects_of(e, relation))
                next_frontier.extend(self.subjects_of(relation, e))
            frontier = list(dict.fromkeys(next_frontier))  # dedupe, keep order
            if not frontier:
                return []
        return frontier


def main() -> None:
    kg = MiniKnowledgeGraph(TRIPLES)

    print("=" * 76)
    print("MODULE 07 — knowledge-graph RAG: multi-hop by traversal")
    print("=" * 76)
    print(f"\ntriples: {len(TRIPLES)}")
    print(f"multi-hop question: {MULTIHOP_QUESTION}")

    print("\n-- the hops, made explicit --")
    print("  hop 1: ada --collaborated_with--> charles_babbage")
    print("  hop 2: charles_babbage --designed_by<-- analytical_engine")
    print("  hop 3: analytical_engine <--about_machine-- notes")
    print("  hop 4: notes --published_in--> ???")

    # walk it step by step so the traversal is visible
    step1 = kg.subjects_of("collaborated_with", "ada")                # babbage -> ada (reverse)
    step2 = kg.reverse_objects_of("charles_babbage", "designed_by")   # engine -> babbage
    step3 = kg.subjects_of("about_machine", "analytical_engine")      # notes -> engine
    step4 = kg.objects_of("analytical_engine_notes", "published_in")  # notes -> 1843
    print(f"\n  ada collaborated with:        {step1}")
    print(f"  who designed the engine:     {step2}")
    print(f"  notes about that machine:    {step3}")
    print(f"  those notes published in:    {step4}")

    # vector side on the same knowledge
    store = InMemoryVectorStore(HashEmbedder(dimension=256))
    chunks = [
        Chunk(id=cid, document_id="doc-kg", content=text, index=i,
              metadata=DocumentMetadata(source=f"kg/{cid}.md"))
        for i, (cid, text) in enumerate(TEXTS.items())
    ]
    store.upsert(chunks)
    dense_hits = store.search(MULTIHOP_QUESTION, top_k=2)
    print("\n-- vector retrieval on the same knowledge --")
    for chunk, score in dense_hits:
        print(f"  [{chunk.id}] {score:.3f} :: {chunk.content[:60]}...")
    print("  -> the question's words ('year', 'notes', 'machine', 'collaborator') overlap")
    print("     EVERY chunk diffusely; no single chunk states the full chain.")

    print("\nConclusion: graph retrieval ANSWERS multi-hop by construction (the path")
    print("IS the derivation); chunk retrieval can only hope the answer was written")
    print("down in one place. That is the GraphRAG trade: build cost vs query power.")


if __name__ == "__main__":
    main()
