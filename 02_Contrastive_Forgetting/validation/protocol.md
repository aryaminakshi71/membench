# Paper 02 Compression/Fidelity Validation Protocol

This packet defines the evidence needed to turn Paper 02 into a top-tier diagnostic paper on selective memory compression. The central claim is not that the current policy is solved; it is that the pipeline exposes when high importance-classification accuracy fails to preserve retrieval geometry.

## Required Conditions

- Original embeddings without compression.
- Uniform 8-bit, 4-bit, and 2-bit min-max quantization.
- Current importance-routed policy.
- Calibrated importance-routed policy after temperature scaling or threshold tuning.
- Optional PCA or product-quantization baseline when available.

## Required Metrics

- Retrieval overlap at K.
- MRR delta versus original embeddings.
- NDCG@10 delta versus original embeddings.
- Cosine reconstruction error.
- Compression ratio.
- Query latency and index size.
- Bucket utilization entropy.
- Calibration error for importance scores.

## Acceptance Criteria For Stronger Claims

The paper may claim selective compression is useful only if the calibrated routed policy:

- uses at least two non-empty compression buckets,
- improves retrieval-overlap fidelity over uniform quantization at the same compression ratio,
- keeps MRR and NDCG@10 degradation below a predeclared threshold,
- reports confidence intervals over folds or bootstrap samples,
- reports failure cases where calibration still collapses.

If these conditions are not met, the paper remains a top-tier diagnostic/negative-results paper: it contributes a reproducible failure mode showing that high supervised importance accuracy is insufficient for retrieval-preserving forgetting.

