"""Module 02 example: metadata design — provenance, versioning, access tiers."""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from rag_engineering.schemas import AccessLevel, Chunk, DocumentMetadata

rows = [
    DocumentMetadata(source="hr/policy.md", tenant="corp", access_level=AccessLevel.INTERNAL, version=2, page=3),
    DocumentMetadata(source="board/minutes.md", tenant="corp", access_level=AccessLevel.RESTRICTED, version=1),
    DocumentMetadata(source="wiki/public.md", tenant="public"),
]
for m in rows:
    print(f"{m.source:<20} tenant={m.tenant:<7} access={m.access_level.value:<12} v{m.version} page={m.page}")
print("\nEvery chunk carries its own copy: filtering, authorization, and citation all read the same record.")
