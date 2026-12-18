# Module 07 — Quiz (10 questions)

8+ → Module 08; 5–7 → revisit notes; <5 → redo the examples.

---

**1.** In Self-RAG's paper, what are reflection tokens and what distinguishes them from a prompted self-check?

**2.** Name CRAG's three post-retrieval branches and the bounded-resource guarantee any implementation must add.

**3.** Why is the web-search fallback disabled by default in this repository's materials?

**4.** Give the hop chain for: "Who published the notes describing the machine Ada's collaborator designed?" — as entity → relation → entity steps.

**5.** Why do multi-hop questions fundamentally strain chunk-based retrieval?

**6.** What is GraphRAG's central trade (cost versus capability)?

**7.** In the multimodal example, how were images represented, and what would a production system change?

**8.** Why must multimodal citations carry modality and locator information?

**9.** What is entity resolution in a knowledge graph, and what query symptom exposes its failure?

**10.** Describe the hybrid vector + graph retrieval pattern in two sentences.

---

<details>
<summary>Answers</summary>

**1.** Special tokens the model is *trained* to emit, marking its own retrieval needs and the relevance/support of what it generated. A prompted self-check is the same *idea* without the training — uncalibrated and typically agreeable, which is why this repo never labels the prompt version "Self-RAG".

**2.** Correct → use; ambiguous → rewrite and retry once; incorrect → alternate source or abstention. Implementations must bound retries and total retrievals per request (the loop otherwise never terminates).

**3.** Sending user queries (and potentially private context) to an external search service is a privacy decision that must be made explicitly per deployment — never a silent default.

**4.** ada ←collaborated_with− babbage ←designed_by− analytical_engine ←about_machine− notes −published_in→ year.

**5.** The answer spans multiple facts living in different chunks; no single chunk contains the full chain, and the question's surface terms overlap all of them diffusely — retrieval cannot concentrate score on the right one.

**6.** Significant build cost (LLM-driven entity/relation extraction per document, plus entity resolution) in exchange for query-time power: multi-hop traversal, aggregation, and temporal reasoning that embedding search cannot express.

**7.** Caption/OCR text surrogates — a real pattern (text-side multimodal RAG) chosen so the example runs keyless. Production would add a CLIP-style image encoder so the image branch scores pixels; the fusion and citation code is unchanged.

**8.** Because "where is the evidence" has a different grammar per modality — `page=4`, `#table=1`, `#figure=1` are different kinds of places. A citation without modality and locator cannot be checked by a human, which defeats its purpose.

**9.** Deciding that two surface forms (e.g., "Ada" and "Lovelace") are the same entity. Symptom: split-brain traversal — paths through one alias miss facts attached to the other, so multi-hop answers become incomplete or unstable.

**10.** Use vector search to find the *entry entities* in the question (robust to phrasing), then expand along graph edges from those entities (multi-hop power), and fuse the two result sets — vector for recall of mentions, graph for derivations.

</details>
