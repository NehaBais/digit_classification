# QMNIST Digit Classification — MLP Ablation Study

10-class handwritten digit classification on QMNIST (a quality-controlled reimplementation of MNIST with 60K test samples). Conducts a systematic ablation across optimizers, activation functions, regularization strategies, batch sizes, and epoch counts to identify the best-performing MLP configuration.

---

## Dataset

- **Source:** QMNIST (auto-downloaded via `torchvision.datasets.QMNIST`)
- **Train:** 60,000 samples | **Test:** 60,000 samples
- **Input:** 28×28 grayscale images, flattened to 784-dim vectors, normalized (mean=0, std=1)
- **Classes:** 10 (digits 0–9)

---

## Base Architecture

```
Linear(784 → 256) → ReLU → Linear(256 → 64) → ReLU → Linear(64 → 10)
```

CrossEntropyLoss, batch size 64, DataLoader shuffle=True.

---

## Ablation Experiments

| Model | Optimizer | Activation | Regularization | Epochs | Test Accuracy |
|-------|-----------|------------|----------------|--------|---------------|
| Baseline (128 hidden) | Adam lr=0.001 | ReLU | None | 5 | 0.9704 |
| 256 hidden | Adam lr=0.001 | ReLU | None | 5 | 0.9745 |
| 256 hidden | Adadelta (default) | ReLU | None | 5 | 0.9759 |
| **256 hidden** | **Adadelta** | **ReLU** | **None** | **20** | **0.9816** |
| 256 hidden | Adadelta | ReLU | Dropout(0.3) | 5 | 0.9742 |
| 256 hidden | Adadelta | Sigmoid | None | 5 | 0.9672 |
| 256 hidden | Adadelta | Sigmoid | Dropout(0.3) | 5 | 0.9640 |
| 256 hidden | Adadelta | Sigmoid | None | 20 | 0.9752 |

---

## Key Findings

- **Best configuration:** 256-unit MLP + Adadelta + 20 epochs → **98.16% test accuracy**
- Replacing Adam with Adadelta (default lr=1.0) gave a consistent +0.0055 accuracy gain; using lr=0.001 collapsed accuracy to ~68%
- Sigmoid activation consistently hurt performance vs. ReLU (−0.87% at 5 epochs)
- Dropout(0.3) at 5 epochs marginally underperformed clean Adadelta but outperformed all Sigmoid variants
- Epoch count was the single most impactful lever — 20-epoch ReLU (0.9816) vs. all 5-epoch ReLU variants (0.9704–0.9759)
- Also includes a hand-derived backpropagation derivation for a 3-layer MLP (submitted as PDF)

---

## Setup

```bash
pip install torch torchvision numpy matplotlib
```

Open `digit_classification.ipynb` in Jupyter and run all cells. QMNIST data downloads automatically.
