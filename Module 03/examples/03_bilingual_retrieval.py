"""Module 03 example: English/Bengali cross-lingual retrieval experiment.

Run:  python "Module 03/examples/03_bilingual_retrieval.py"

Question this experiment answers honestly: can retrieval cross the language
barrier, and what does each component actually do?

- A lexical index (BM25 over token overlap) cannot match 'সূর্য' to 'sun':
  the scripts share no tokens. Measured expectation: near-zero cross-lingual hits.
- The HashEmbedder is lexical too (hashed words) — same limitation, honestly shown.
- A real multilingual embedder (sentence-transformers, [local] extra) maps both
  languages into one space. When installed, this script measures it; otherwise
  it reports SKIP and explains what would change.

Dataset: datasets/rag-roadmap-core/bilingual.json (original, MIT).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from rag_engineering.data import load_bilingual  # noqa: E402
from rag_engineering.embeddings import HashEmbedder  # noqa: E402
from rag_engineering.lexicon import BM25, InvertedIndex  # noqa: E402
from rag_engineering.stores import InMemoryVectorStore  # noqa: E402


def main() -> None:
    pairs = load_bilingual()
    print("=" * 74)
    print("MODULE 03 — English/Bengali cross-lingual retrieval experiment")
    print("=" * 74)
    print(f"parallel pairs: {len(pairs)} (English query -> Bengali corpus match)\n")

    en_queries = [p["en"] for p in pairs]
    bn_corpus = {p["id"]: p["bn"] for p in pairs}

    # --- 1) lexical BM25 across languages -------------------------------
    index = InvertedIndex()
    for pid, bn in bn_corpus.items():
        index.add(pid, bn)
    bm = BM25(index=index)
    hits = 0
    for p in pairs:
        top = bm.search(p["en"], top_k=1)
        if top and top[0][0] == p["id"]:
            hits += 1
    print(f"1) BM25 (lexical) on Bengali corpus, English queries:")
    print(f"   exact-match@1: {hits}/{len(pairs)}")
    print("   expected ~0: no shared tokens across scripts — this is the vocabulary gap.\n")

    # --- 2) hash embedder (also lexical in nature) -----------------------
    emb = HashEmbedder(dimension=512)
    hits_h = 0
    for p in pairs:
        scores = [
            (float(emb.embed_query(p["en"]) @ emb.embed_documents([bn])[0]), pid)
            for pid, bn in bn_corpus.items()
        ]
        scores.sort(reverse=True)
        if scores and scores[0][1] == p["id"]:
            hits_h += 1
    print(f"2) HashEmbedder (hashed lexical features): exact-match@1 = {hits_h}/{len(pairs)}")
    print("   also lexical — cross-script words hash to unrelated slots. Honest baseline.\n")

    # --- 3) real multilingual embedder (optional) ------------------------
    try:
        from rag_engineering.embeddings import SentenceTransformerEmbedder

        model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        mult = SentenceTransformerEmbedder(model_name)
        vecs = mult.embed_documents(list(bn_corpus.values()))
        ids = list(bn_corpus.keys())
        hits_m = 0
        for p in pairs:
            q = mult.embed_query(p["en"])
            scores = vecs @ q
            best = ids[int(scores.argmax())]
            if best == p["id"]:
                hits_m += 1
        print(f"3) Multilingual neural embedder ({model_name}):")
        print(f"   exact-match@1: {hits_m}/{len(pairs)}")
        print("   meaning-based vectors bridge the script gap — this is what 'multilingual'")
        print("   in an embedding model actually buys.")
    except ImportError:
        print("3) Multilingual neural embedder: SKIPPED")
        print("   install the extra to run it:  pip install 'rag-engineering[local]'")
        print("   expected outcome: substantial cross-lingual hits (>half), because the")
        print("   model was trained to place translations near each other.")

    print("\nConclusion to write down: the language barrier is crossed by the *embedding")
    print("model's training objective*, not by retrieval machinery. BM25 stays exact-match")
    print("per language — which is why multilingual systems still run lexical per language")


if __name__ == "__main__":
    main()
