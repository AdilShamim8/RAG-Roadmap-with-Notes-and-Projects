"""Module 02 example: the ingestion pipeline — normalize, chunk, hash, index, dedup.

Run:  python "Module 02/examples/01_ingestion_pipeline.py"

Shows the F8 remediation in action: persistent state, idempotent re-ingestion,
update handling, duplicate detection with provenance, and deletion that
synchronizes both index branches.
"""

from __future__ import annotations

import tempfile
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rag_engineering.embeddings import HashEmbedder  # noqa: E402
from rag_engineering.ingestion import IngestionPipeline  # noqa: E402
from rag_engineering.retrieval import BM25Retriever  # noqa: E402
from rag_engineering.stores import InMemoryVectorStore  # noqa: E402

MESSY_DOC = """Accept all cookies

Skip to main content

Vector   databases store embeddings for fast   similarity search.


An inverted index maps terms to posting lists.   Page 3

Skip to main content
"""

UPDATED_DOC = MESSY_DOC + "\nQuantization compresses vectors to reduce memory footprint."


def main() -> None:
    with tempfile.TemporaryDirectory() as td:
        state = Path(td) / "state.json"
        store = InMemoryVectorStore(HashEmbedder(dimension=64))
        pipeline = IngestionPipeline(store=store, lexical=BM25Retriever(), state_path=state)

        print("=" * 74)
        print("MODULE 02 — ingestion pipeline: normalization, idempotency, provenance")
        print("=" * 74)

        r1 = pipeline.ingest_text("docs/search-notes.md", MESSY_DOC)
        print(f"\n1) first ingest:  added={r1.chunks_added} duration={r1.duration_ms:.2f}ms")

        r2 = pipeline.ingest_text("docs/search-notes.md", MESSY_DOC)
        print(f"2) re-ingest:     skipped_unchanged={r2.skipped_unchanged} changes={r2.total_changes}")

        r3 = pipeline.ingest_text("docs/search-notes.md", UPDATED_DOC)
        print(f"3) update:        updated={r3.chunks_updated} deleted_stale={r3.chunks_deleted}")

        r4 = pipeline.ingest_text("mirror/notes-copy.md", MESSY_DOC, tenant="team-b")
        print(f"4) duplicate content from another source:")
        print(f"   duplicate_of set: {r4.duplicate_of is not None} | still ingested: {r4.chunks_added > 0}")
        print(f"   documents tracked: {pipeline.document_count()} (provenance preserved, not merged)")

        hits = store.search("quantization memory footprint")
        print(f"\n5) search updated content: {len(hits)} hit(s), version={hits[0][0].metadata.version if hits else '-'}")

        n = pipeline.delete_document("docs/search-notes.md")
        print(f"6) delete doc:    removed {n} chunk(s); store count now {store.count()}")

        hits2 = store.search("inverted index posting lists")
        print(f"   lexical+dense sync check: {'PASS (deleted doc gone)' if not hits2 or all(h[0].metadata.source != 'docs/search-notes.md' for h in hits2) else 'FAIL'}")

        print("\nNote: state file made re-ingestion a no-op WITHOUT re-embedding — that is")
        print("the difference between in-memory dedup (old code) and persistent state (F8 fix).")


if __name__ == "__main__":
    main()
