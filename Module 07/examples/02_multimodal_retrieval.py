"""Module 07 example: multimodal retrieval — text, table, and image-desc proxy.

Run:  python "Module 07/examples/02_multimodal_retrieval.py"

Completes the multimodal topic the original module lacked (audit F6). Real
image embeddings need a vision model ([local] extra / CLIP); this example
implements the ARCHITECTURE honestly with text-surrogate image
representations: images are represented by their captions + OCR text, which is
also a real production pattern (text-side multimodal RAG). The modality
registry, per-modality retrievers, fused ranking, and modality-aware citation
are the durable lessons.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rag_engineering.embeddings import HashEmbedder  # noqa: E402
from rag_engineering.retrieval import reciprocal_rank_fusion  # noqa: E402
from rag_engineering.schemas import Chunk, DocumentMetadata  # noqa: E402
from rag_engineering.stores import InMemoryVectorStore  # noqa: E402

# A multimodal page: same document, three modality representations.
PAGE_ITEMS = [
    # (id, modality, text-for-retrieval, provenance)
    ("p1-text", "text", "Quarterly revenue grew 18 percent driven by enterprise subscriptions in the EMEA region.", "report-q3.pdf#page=4"),
    ("p1-table", "table", "region revenue_musd growth_pct | EMEA 42 18 | AMER 31 9 | APAC 19 24", "report-q3.pdf#page=4#table=1"),
    ("p1-figure", "image", "figure: bar chart of revenue by region, EMEA tallest, caption reads 'Q3 revenue by region (millions USD)'", "report-q3.pdf#page=4#figure=1"),
    ("p2-text", "text", "The support team reduced median response time from six hours to ninety minutes after the triage rewrite.", "report-q3.pdf#page=5"),
    ("p2-table", "table", "metric before after | median_response 6h 90m | csat 71 84", "report-q3.pdf#page=5#table=1"),
    ("p2-figure", "image", "figure: line chart trending down, caption reads 'Median response time, weekly'", "report-q3.pdf#page=5#figure=1"),
]


class MultimodalRetriever:
    """One retriever per modality + cross-modal fusion.

    Production notes: with CLIP-style models the image branch embeds pixels
    directly; with layout parsers the table branch keeps row structure. The
    fusion and citation logic below is identical either way.
    """

    def __init__(self, items: list[tuple[str, str, str, str]]) -> None:
        self.items = {i[0]: i for i in items}
        self.stores: dict[str, InMemoryVectorStore] = {}
        for modality in {m for _, m, _, _ in items}:
            store = InMemoryVectorStore(HashEmbedder(dimension=256))
            mod_chunks = [
                Chunk(
                    id=cid,
                    document_id="doc-multimodal",
                    content=text,
                    index=0,
                    metadata=DocumentMetadata(source=src, title=f"{modality}:{cid}", extra={"modality": modality, "locator": src}),
                )
                for cid, m, text, src in items
                if m == modality
            ]
            store.upsert(mod_chunks)
            self.stores[modality] = store

    def retrieve(self, query: str, top_k: int = 3) -> list[tuple[str, float, str]]:
        """Search each modality, fuse rankings with RRF, return (id, score, modality)."""
        rankings: list[list[str]] = []
        for modality, store in self.stores.items():
            hits = store.search(query, top_k=top_k * 2)
            rankings.append([chunk.id for chunk, _ in hits])
        fused = reciprocal_rank_fusion(rankings)
        order = sorted(fused.items(), key=lambda x: -x[1])[:top_k]
        return [(cid, score, self.items[cid][1]) for cid, score in order]


def main() -> None:
    print("=" * 76)
    print("MODULE 07 — multimodal retrieval: text + tables + figures, fused")
    print("=" * 76)
    mm = MultimodalRetriever(PAGE_ITEMS)
    print(f"modality stores: {sorted(mm.stores)} "
          f"({ {m: s.count() for m, s in mm.stores.items()} })")

    queries = [
        "Which region grew fastest?",
        "How did response time change?",
        "Show me the chart of revenue by region",
    ]
    for q in queries:
        print(f"\nQ: {q}")
        for cid, score, modality in mm.retrieve(q, top_k=3):
            item = mm.items[cid]
            print(f"  [{modality:<6}] {cid:<10} rrf={score:.4f}  ({item[3]})")
            print(f"           {item[2][:70]}...")

    print("\n-- what just happened, honestly --")
    print("- Each modality was retrieved independently (per-modality stores).")
    print("- RRF fused the rankings; items found by several modalities rose.")
    print("- Citations carry MODALITY + LOCATOR (page/table/figure), because")
    print("  'where is the evidence' differs per modality.")
    print("- Images used caption/OCR text surrogates here; with a CLIP embedder")
    print("  the image branch scores pixels — the fusion code is unchanged.")
    print("- Table retrieval kept row structure as text: fine for lookup, weak")
    print("  for aggregation — that boundary is the open engineering problem.")


if __name__ == "__main__":
    main()
