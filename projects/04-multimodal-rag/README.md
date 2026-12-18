# Project 4 — Multimodal Document Retrieval

**Problem:** retrieve evidence across text, tables, and figures with modality-aware citations.
**Implementation:** `Module 07/examples/02_multimodal_retrieval.py` (per-modality stores + RRF + locators).
**Run:** the example above; corpus is built-in (original, MIT).
**Evaluation:** 10 questions spanning "which region grew fastest" (table), "show the chart" (figure), narrative (text) — measure per-modality hit rates.
**Honest limitations:** images use caption/OCR text surrogates (swap for CLIP with [local] extra — fusion code unchanged); table search is text-lookup, weak at aggregation.
**Common failures:** ambiguous locators (citations fail); caption-less figures (image branch blind); table header loss.
**Extensions:** real image embeddings; page-level retrieval; table-aware serialization.
