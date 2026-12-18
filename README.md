# Model Compression via Knowledge Distillation

End-to-end transformer model compression pipeline that fine-tunes a BERT teacher model for binary phishing URL classification and distills it into a smaller, faster custom DistilBERT student model using KL-divergence soft-target distillation.

## Overview

| Stage | Notebook | Model Architecture | Key Details |
|---|---|---|---|
| **1. Teacher Fine-Tuning** | `train-teacher.ipynb` | `google-bert/bert-base-uncased` | Freezes base encoder, fine-tunes pooler + classification head (`lr=2e-4`, `batch_size=8`, `10 epochs`); evaluates Accuracy & ROC AUC |
| **2. Knowledge Distillation** | `knowledge_distillation.ipynb` | Custom `DistilBertConfig(n_heads=8, n_layers=4)` | Compresses teacher into a 4-layer, 8-head student using combined soft KL-divergence + hard cross-entropy loss (`T=2.0`, `alpha=0.5`, `lr=1e-4`, `5 epochs`) |

## Dataset

- **Source:** `shawhin/phishing-site-classification` (Hugging Face Datasets)
- **Labels:** `0` (`Safe`) / `1` (`Not Safe`)
- **Splits:** `train`, `test`, `validation`

## Setup & Usage

```bash
pip install torch transformers datasets evaluate scikit-learn numpy
```

1. **Train the teacher model:** Run `train-teacher.ipynb` (GPU recommended).
2. **Distill into the student model:** Run `knowledge_distillation.ipynb` to train the compressed student and compare teacher vs. student validation Accuracy, Precision, Recall, and F1.

## Distillation Objective

$$\mathcal{L} = \alpha \cdot \mathcal{L}_{\text{CE}}(y, \hat{y}_s) + (1 - \alpha) \cdot T^2 \cdot \text{KL}\!\left(\sigma\!\left(\frac{z_t}{T}\right) \,\middle\|\, \sigma\!\left(\frac{z_s}{T}\right)\right)$$

with temperature $T = 2.0$ and weighting factor $\alpha = 0.5$.
