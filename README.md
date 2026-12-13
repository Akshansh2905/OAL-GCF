# Reducing Expert Effort in Online Active Learning using Grouped Corrective Feedback (OAL-GCF)

## Overview

Online Active Learning (OAL) allows machine learning models to learn continuously from incoming data with the help of human feedback. However, reviewing every sample predicted as the target class can require significant expert effort.

This project explores **Online Active Learning with Grouped Corrective Feedback (OAL-GCF)**, a method designed to reduce repetitive human annotation by grouping similar audio samples and asking an expert to label only one representative sample from each group.

The expert's label is then propagated to the remaining samples in that cluster, reducing annotation effort while allowing the model to continue learning from the incoming data stream.

## Objectives

- Reduce repetitive human annotation in online active learning.
- Group similar predicted-target audio samples using clustering.
- Minimise expert effort while maintaining detection performance.
- Evaluate the trade-off between annotation cost and classification accuracy.

## Methodology

The OAL-GCF approach modifies the corrective feedback stage of the existing OAL-CF framework.

1. **Online Active Learning:** Audio samples arrive in sessions, and the classifier identifies uncertain samples for expert labelling.
2. **Corrective Feedback:** The classifier identifies samples predicted as the target class.
3. **Feature Extraction:** ECAPA-TDNN generates 256-dimensional speech embeddings for the predicted-target samples.
4. **Clustering:** Agglomerative hierarchical clustering groups similar samples using cosine distance and average linkage.
5. **Representative Selection:** The sample with the highest predicted target probability is selected from each cluster.
6. **Label Propagation:** The expert labels the representative sample, and its label is copied to the other samples in that cluster.
7. **Model Adaptation:** The labelled samples are added to the adaptation pool for further model training.

## Technologies and Techniques

- Python
- Machine Learning
- Online Active Learning
- Human-in-the-Loop Learning
- ECAPA-TDNN Speech Embeddings
- Cosine Distance
- Agglomerative Hierarchical Clustering
- Average Linkage
- Label Propagation
- Spoken Language Verification

## Dataset and Evaluation

The research evaluates OAL-GCF against OAL-CF for spoken language verification across **20 target languages** using four Common Voice corpora.

The evaluation uses:

- **IMLM (Interactive Machine Learning Metric):** Measures the overall cost of expert annotation and classifier errors.
- **DCF (Detection Cost Function):** Evaluates detection performance.
- **FNR (False Negative Rate):** Measures missed target samples.
- **FPR (False Positive Rate):** Measures incorrectly detected non-target samples.

## Key Results

The research reports the following findings:

- Approximately **22% reduction in labelling cost**.
- **6.2% reduction in average IMLM** compared with OAL-CF.
- Lower IMLM in **18 out of 20 languages**.
- Detection accuracy remained within ±5% of OAL-CF for the typical language.
- Most annotation savings came from sessions with heavier corrective-feedback workloads.

## Limitations

- Clusters may contain both target and non-target samples.
- Incorrectly propagated labels can introduce label noise.
- A small number of wrong labels can significantly affect performance for certain languages.
- The effectiveness of the approach depends on the quality of the embeddings and cluster formation.

## Conclusion

OAL-GCF demonstrates how clustering can reduce repetitive expert annotation in online active learning. By labelling representative samples instead of reviewing every predicted-target sample individually, the approach reduces annotation cost while maintaining comparable detection performance for most evaluated languages.

The method highlights the potential of combining clustering techniques with human-in-the-loop machine learning to make continuous model adaptation more efficient.
