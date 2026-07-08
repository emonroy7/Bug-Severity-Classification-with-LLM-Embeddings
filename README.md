# A Contrastive Learning Approach to Bug Severity Classification with Large Language Model Embeddings

![Task](https://img.shields.io/badge/task-bug%20severity%20classification-blue)
![Model](https://img.shields.io/badge/backbone-CodeBERT-orange)
![Method](https://img.shields.io/badge/method-contrastive%20learning-green)
![LLM](https://img.shields.io/badge/LLM-fine--tuning-8A2BE2)



---

## Overview

Bug severity indicates the level of impact a bug or error has on a software system — its effect on functionality, performance, or user experience. Accurate severity assessment lets development teams **prioritize fixes based on criticality**, but manual triage is slow and inconsistent as report volumes grow.

This project proposes an automated bug severity classifier that fine-tunes a large language model (**CodeBERT**) using a **contrastive learning** objective. By teaching the model to pull together semantically similar reports and push apart dissimilar ones, the approach learns richer representations that generalize better to **unseen projects** and hold up under **class imbalance** — two settings where prior methods tend to struggle.
 
**The number impact.**
- Predicts bug severity with up to **~98% accuracy (F1-score)**.
- On the hardest case, reports from a brand-new project the model has never seen, contrastive learning improved results by about **56%** over the same model without it.
- Stays reliable on messy, imbalanced, real-world reports, where simpler methods often fall below **50% accuracy**.

---

## Problem Statement

Bug severity measures how badly a defect affects functionality, performance, or user experience. Teams use it to **prioritize fixes by criticality** but assigning it by hand doesn't scale.

Existing automated approaches fall short: traditional ML (Naive Bayes, KNN) leans on hand-built keyword dictionaries, and static word embeddings (Word2Vec, GloVe) assign one vector per word regardless of context. Both struggle with the long, unstructured, imbalanced text found in real bug reports and neither generalizes well across different projects.

---

## Methodology

The model runs in two stages. First, **contrastive fine-tuning**: reports are cleaned, tokenized, and formed into positive/negative pairs; CodeBERT encodes each pair, and an **NT-Xent contrastive loss** on the cosine similarity of the two embeddings updates the weights via backpropagation. Second, **classification**: a single report is encoded and passed through a dense layer that predicts its severity.

<p align="center">
  <img src="images/approach-overview.png" alt="Overview of the proposed contrastive learning approach" width="760"><br>
  <em>Fig 1: End-to-end pipeline: pairing → contrastive fine-tuning → classification head.</em>
</p>

### Model Architecture

| Component            | Detail                                       |
| -------------------- | -------------------------------------------- |
| Backbone             | CodeBERT (RoBERTa-based)                      |
| Input length         | 256 tokens                                   |
| Embedding dimension  | 768                                          |
| Contrastive loss     | NT-Xent, temperature = 0.5                   |
| Classification head  | Fully connected (768 → num classes)          |
| Loss / Optimizer     | Cross-Entropy / Adam (lr = 2e-5)             |

### Experimental Settings

We evaluate the following:

- **LLM + Contrastive Learning** (ours)
- **LLM without Contrastive Learning**
- **Doc2Vec + MLP** (baseline from prior work)

Key metrics include **Accuracy** and **F1-score**, especially relevant for imbalanced datasets.

### Datasets
- **NASA PITS Dataset** (5 projects, 3,282 combined bug reports)  
- **Mozilla Bug Reports** (9,998 bug reports across multiple severity levels)

Only the bug descriptions and severity levels are used for training. The models are tested in both same-project and cross-project settings.

---

## Skills

`Contrastive Learning (NT-Xent)` · `LLM Fine-Tuning` · `CodeBERT / Transformers` · `NLP & Text Classification` · `PyTorch` · `Transfer Learning` · `Cross-Project Generalization` · `Imbalanced Data Handling` · `Embedding Visualization (t-SNE)` · `Experimental Design & Benchmarking`

---
## Experiments

The evaluation is organized around four research questions:

- **RQ1** — How effective is the proposed model at classifying bug severity **within the same project** (accuracy, precision, recall)?
- **RQ2** — How does performance vary when the model is trained on one or more projects and tested on a **completely different, unseen project** (cross-project performance)?
- **RQ3** — How much does **contrastive learning** improve classification compared to a non-contrastive approach?
- **RQ4** — How well do LLMs classify bug severity compared to **traditional embedding methods** such as Doc2Vec?

These are addressed through four experiments:

1. **Train and test on the same project.** Individual PITS (A–E), Combined PITS, and Mozilla are split 80% train / 20% test. *(Addresses RQ1.)*
2. **Train on one or more projects, test on an unseen project.** Models are trained on various combinations of PITS datasets and tested on a different, held-out PITS project to evaluate generalizability. *(Addresses RQ2.)*
3. **Contrastive vs. non-contrastive learning.** CodeBERT is fine-tuned both with and without contrastive learning, then evaluated under the Experiment 1 and 2 settings. *(Addresses RQ3.)*
4. **LLMs vs. traditional embeddings.** The Doc2Vec + MLP baseline [5] is recreated and compared against the fine-tuned LLMs under the Experiment 1 and 2 settings. Doc2Vec + MLP is trained on bug summaries and on bug report descriptions separately for a fair comparison. *(Addresses RQ4.)*

## Results

### Same-project performance (Experiments 1, 3, 4)

<p align="center">
  <img src="images/results-same-project.png" alt="F1 score comparison across same-project datasets" width="600"><br>
  <em>Fig 2: F1 by model, same-project. Contrastive learning (blue) leads across all datasets.</em>
</p>

- The LLM trained with **contrastive learning outperforms all other models across every dataset**.
- Traditional methods like Doc2Vec performed better when trained on **summaries** rather than full descriptions.
- On simpler datasets such as **PITS D**, all methods performed similarly, reflecting the dataset's minimal complexity.

### Cross-project performance (Experiments 2, 3, 4)

<p align="center">
  <img src="images/results-cross-project.png" alt="F1 score comparison on unseen projects" width="600"><br>
  <em>Fig 3: F1 on unseen projects. Contrastive learning holds up where non-contrastive collapses.</em>
</p>


- The contrastively fine-tuned LLM **outperforms other models in most cases**.
- On challenging, highly imbalanced and diverse splits (e.g., testing on **B, C, E → D**), contrastive learning shows clear **robustness**, beating both non-contrastive fine-tuning and Doc2Vec.
- Doc2Vec achieves the highest F1-score (**0.8249**) on smaller datasets such as PITS (A, B → C), leveraging structured summaries effectively.

## Explainability

To interpret what contrastive learning changes internally, the learned embedding spaces are visualized with and without the contrastive objective.

| Without contrastive learning | With contrastive learning |
|---|---|
| ![Embeddings without contrastive learning](images/tsne-without-contrastive.png) | ![Embeddings with contrastive learning](images/tsne-with-contrastive.png) |

*Figs. 7 & 8 — LLM embedding visualizations. Contrastive learning produces more clearly separated severity clusters.*

## Discussion

- **Contrastive learning** performs best on larger, richer, and more diverse datasets.
- **LLMs (e.g., CodeBERT)** outperform Doc2Vec on diverse datasets with unstructured descriptions.
- **Doc2Vec** performs well on smaller datasets or structured summaries and requires less compute, but struggles with long descriptions (accuracy < 0.50 in cross-project evaluations).

## Limitations

- **Class imbalance** — models would benefit from more balanced datasets.
- **Computational cost** — LLMs require substantially more compute than traditional embedding models.
- **Pre-trained model dependency** — reliance on CodeBERT embeddings may miss domain-specific nuances in bug reports.

## Future Work

- Evaluate **lightweight models** such as TinyBERT and MobileBERT as more cost-effective alternatives for bug classification.
- **Expand testing** to more diverse datasets to further assess scalability and robustness.


---

## About This Project

This work originated as a course project in the graduate course **Applications of LLMs to Software Engineering** at **Ontario Tech University**, developed under the supervision of **Professor Jeremy Bradbury**. It was later extended into a research paper submitted to the **COMPSAC 2025 SETA track**.

**Paper:** DOI [10.1109/COMPSAC65507.2025.00172](https://doi.org/10.1109/COMPSAC65507.2025.00172)

