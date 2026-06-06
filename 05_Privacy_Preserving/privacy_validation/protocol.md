# Paper 05 Privacy Attack-Evaluation Protocol

This packet defines the evidence needed before Paper 05 can make top-tier privacy claims. The current paper verifies instrumentation and a privacy-applied local audit, but not attack resistance.

## Threat Models

- Released privatized memory embeddings.
- Similarity-score access through a retrieval API.
- Top-k retrieval transcript access.
- Auxiliary corpus access for linkage or attribute inference.

## Required Attacks

- Membership inference: predict whether a target record is in the memory store.
- Attribute inference: infer protected labels from privatized embeddings or retrieval scores.
- Linkage attack: match two privatized records that correspond to the same entity or source.
- Reconstruction proxy: recover sensitive tokens or nearest raw text from privatized vectors.

## Required Conditions

- No-privacy baseline.
- Gaussian mechanism at several epsilon values.
- Corrected privacy-accounted PPCMM path.
- Utility-matched baseline where possible.

## Required Metrics

- Attack AUC, accuracy, precision, recall.
- Attack advantage over random guessing.
- Utility metrics: MRR, NDCG@10, Precision@1.
- Privacy-operation count and composition report.
- Utility/privacy frontier over epsilon.

## Acceptance Criteria For Stronger Claims

The paper may claim empirical privacy benefit only if the applied mechanism reduces attack advantage over no-privacy baselines at a usable utility point and reports the complete privacy-utility frontier. Without this, the paper should remain an implementation and audit paper.

