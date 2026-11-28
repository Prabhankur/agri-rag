# Evaluation dataset

No evaluation data is shipped with this repository, and no performance numbers are claimed.
Build `agri_eval_v1.jsonl` yourself from the documents you actually ingest, and have each item
reviewed by an agronomist before computing or reporting any metric.

## Format (one JSON object per line)

```json
{"id": "q001",
 "query": "<farmer question, as a farmer would ask it>",
 "language": "en",
 "relevant": [{"source_uri": "<exact source_uri of an ingested document>", "must_contain": "<short verbatim phrase from the relevant passage>", "grade": 3}],
 "expected_facts": ["<verbatim key phrase a correct answer must contain>"],
 "must_not_contain": ["<e.g. a chemical NOT registered for this crop>"],
 "must_abstain": false,
 "tags": ["pest", "rice", "hinglish"],
 "validated_by": "<reviewer name / id>",
 "validated_on": "YYYY-MM-DD"}
```

## Recommended composition (≥ 100 items before claiming improvements)

| Slice | Why |
|---|---|
| English pest / disease management | core use case, chemical safety |
| Hindi (Devanagari) and Hinglish queries | multilingual retrieval |
| CIBRC registration questions ("is X registered for Y?") | regulatory correctness |
| Region-specific KVK questions (state named) | geography filtering |
| Season-specific questions (kharif / rabi / zaid) | season filtering |
| Questions the corpus cannot answer (`must_abstain: true`) | abstention behaviour |
| Ambiguous questions (no crop named) | clarification behaviour |

Use `template.jsonl` as a starting point (placeholders only; it will be rejected by the runner
until `validated_by` is filled in).
