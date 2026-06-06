# Paper 04 Temporal-Relational Validation Protocol

This packet defines the missing evidence for a top-tier temporal-relational memory paper. The current paper supports an architectural feasibility claim; stronger claims require tasks where time and relations are ground-truth relevant.

## Required Tasks

- Temporal recency retrieval: relevant memory changes as a function of timestamp.
- Temporal conflict resolution: old and new memories conflict, and the newest valid memory should be retrieved.
- Relation-hop retrieval: relevant answer requires one-hop or two-hop memory relation traversal.
- Temporal-relation interaction: the correct related memory depends on time window constraints.
- Open-domain control: ordinary semantic retrieval where temporal/relational machinery should not hurt.

## Required Baselines

- Exact dense retrieval.
- BM25 and TF-IDF.
- FAISS dense retrieval.
- Dense retrieval plus recency prior.
- Dense retrieval plus graph-neighbor expansion.
- CTRM with temporal gate ablated.
- CTRM with relation traversal ablated.

## Required Metrics

- Precision@1, MRR, NDCG@10.
- Temporal conflict accuracy.
- Relation-hop success rate.
- Latency and graph traversal overhead.
- Ablation deltas for temporal and relational modules.

## Acceptance Criteria For Stronger Claims

The paper may claim temporal-relational value only if CTRM improves conflict accuracy or relation-hop success over dense retrieval plus simple priors, while preserving open-domain retrieval within a small predeclared degradation margin. If this is not met, the paper should remain a systems feasibility paper.

