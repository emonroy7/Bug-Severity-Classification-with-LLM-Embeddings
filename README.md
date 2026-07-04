# A Contrastive Learning Approach to Bug Severity Classification with Large Language Model Embeddings

![Task](https://img.shields.io/badge/task-bug%20severity%20classification-blue)
![Model](https://img.shields.io/badge/backbone-CodeBERT-orange)
![Method](https://img.shields.io/badge/method-contrastive%20learning-green)
![LLM](https://img.shields.io/badge/LLM-fine--tuning-8A2BE2)



---

## Executive Summary

Bug severity describes how much a bug affects a software system, including its functionality, performance, or user experience. Teams rely on it to decide which bugs to fix first. But judging severity by hand is slow and inconsistent, and it does not scale as reports pile up. When severity is wrong, critical bugs get delayed while minor ones are fixed first.
 
**The solution.** We fine-tune a large language model (**CodeBERT**) with **contrastive learning** to classify bug severity automatically. Contrastive learning teaches the model to tell similar and dissimilar bug reports apart, which improves its understanding and helps it generalize to new, diverse, and imbalanced projects. The result is a scalable, efficient tool for automated bug severity classification in real software projects.
 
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

## Results

**Same-project.** Contrastive learning won on **every** dataset, with the largest margins on the richer, more complex sets.

<p align="center">
  <img src="images/results-same-project.png" alt="F1 score comparison across same-project datasets" width="600"><br>
  <em>Fig 2: F1 by model, same-project. Contrastive learning (blue) leads across all datasets.</em>
</p>

**Cross-project (unseen).** Contrastive learning generalized best in most cases and was clearly the most robust on the hardest, most imbalanced split (B, C, E → D). Doc2Vec only won on the small, well-structured A, B → C set (F1 = 0.8249).

<p align="center">
  <img src="images/results-cross-project.png" alt="F1 score comparison on unseen projects" width="600"><br>
  <em>Fig 3: F1 on unseen projects. Contrastive learning holds up where non-contrastive collapses.</em>
</p>

**Why it works.** With contrastive learning the embeddings form cleaner, better-separated severity clusters.

<p align="center">
  <img src="images/tsne-without-contrastive.png" alt="t-SNE without contrastive learning" width="380">
  <img src="images/tsne-with-contrastive.png" alt="t-SNE with contrastive learning" width="380"><br>
  <em>Figs 4 & 5: t-SNE of embeddings: without contrastive learning (left) vs. with it (right).</em>
</p>


---

## Next Steps

- Evaluate **lightweight models (TinyBERT, MobileBERT)** for cost-effective, possibly on-device classification.
- **Expand testing to more diverse datasets** to confirm scalability and robustness.
- **Address class imbalance** through resampling or balanced training sets.
- Reduce **pre-trained model dependency** by exploring domain-adapted embeddings that capture bug-report-specific nuances.


---

## About This Project

This work originated as a course project in the graduate course **Applications of LLMs to Software Engineering** at **Ontario Tech University**, developed under the supervision of **Professor Jeremy Bradbury**. It was later extended into a research paper submitted to the **COMPSAC 2025 SETA track**.

**Paper:** DOI [10.1109/COMPSAC65507.2025.00172](https://doi.org/10.1109/COMPSAC65507.2025.00172)

