# BeliefFlow

**Interpretable Belief Dynamics in Frontier AI**

> Track 2: Frontier AI / Research — IITM Synaptix Hackathon

---

## Overview

BeliefFlow explores how AI models form and update beliefs when processing sequential evidence. We leverage the **Baby Dragon Hatchling (BDH)** architecture—a biologically-inspired neural network with Hebbian memory—to study belief dynamics across two domains:

- **Medical Diagnosis:** How does confidence in a diagnosis evolve as symptoms are revealed?
- **Financial Distress:** How do market signals accumulate to predict corporate failure?

We compare BDH against a standard Transformer baseline to highlight fundamental differences in how these architectures process information.

---

## Key Findings

| Property | BDH | Transformer |
|----------|-----|-------------|
| Belief Updates | Smooth, monotonic | Volatile, jumpy |
| Memory | Hebbian synapses (constant size) | KV-cache (grows with context) |
| Sparsity | ~5-10% active neurons | Dense activations |
| Complexity | O(T) linear | O(T²) quadratic |

---

## Installation

```bash
git clone https://github.com/Sanjaykrishnaob/IITM-Synaptix-Frontier-AI-Hackathon.git
cd IITM-Synaptix-Frontier-AI-Hackathon
pip install -r requirements.txt
```

Requires PyTorch with CUDA support for GPU training.

---

## Quick Start

Run the interactive menu:

```bash
python run.py
```

Options:
1. Train Medical BDH
2. Train Financial BDH
3. Train Transformer Baseline
4. Compare Models (Medical)
5. Compare Models (Financial)
6. View Belief Plots
7. Exit

---

## CLI Usage

```bash
# Train BDH on medical data
python train_gpu.py --domain medical --plot-path belief_medical.png

# Train BDH on financial data
python train_gpu.py --domain financial --plot-path belief_financial.png

# Compare BDH vs Transformer
python train_gpu.py --domain medical --train-baseline --plot-path belief_compare.png

# Custom hyperparameters
python train_gpu.py --max-iters 2000 --batch-size 16 --lr 2e-4
```

---

## Project Structure

```
├── bdh.py                 # BDH architecture
├── baseline_transformer.py # Transformer baseline
├── train_gpu.py           # Training script
├── medical_data.py        # Dataset generators
├── run.py                 # Interactive menu
├── belief_dump.py         # Belief score analysis
├── eval_model.py          # Model evaluation
├── requirements.txt       # Dependencies
└── figs/                  # Generated plots
```

---

## Architecture

BDH introduces three key innovations from neuroscience:

1. **Hebbian Plasticity:** Synaptic weights update during inference, creating runtime memory without gradient updates. This implements the principle "neurons that fire together, wire together."

2. **Sparse Activations:** Only 5-10% of neurons fire per layer, similar to biological neural networks. This enables efficient, interpretable computation.

3. **Linear Attention:** The attention mechanism simplifies to O(T) complexity, enabling infinite context windows with constant memory usage.

---

## Results

Belief evolution plots demonstrate:

- BDH maintains smoother confidence trajectories as evidence accumulates
- Transformer shows sharper fluctuations due to full-context re-attention
- Both models trained with identical hyperparameters for fair comparison

See `belief_compare.png` and `belief_financial.png` for visualizations.

---

## References

- Kosowski et al., "The Dragon Hatchling: The Missing Link between the Transformer and Models of the Brain", arXiv (2025)
- [Pathway](https://pathway.com) — Original BDH implementation

---

## Acknowledgements

- Pathway Research Team for the BDH architecture
- Andrej Karpathy for nanoGPT inspiration
- IIT Madras for hosting the Synaptix Hackathon

---

## License

MIT License
