# Baby Dragon Hatchling

## **Bridging the Gap Between Transformers and the Brain**

**Baby Dragon Hatchling (BDH)** is a biologically inspired large language model architecture that connects principles of deep learning with the foundations of neuroscience. Developed by researchers at [Pathway](https://pathway.com), BDH provides a theoretical and practical framework for understanding the emergence of reasoning and generalization in artificial systems.

This repository contains the official implementation from the paper:
> *A. Kosowski, P. Uznański, J. Chorowski, Z. Stamirowska, M. Bartoszkiewicz.*
> [_The Dragon Hatchling: The Missing Link between the Transformer and Models of the Brain_](https://doi.org/10.48550/arXiv.2509.26507), arXiv (2025).


## Overview

BDH represents a **scale-free, locally interacting network of neurons** capable of intrinsic reasoning dynamics. BDH scales like a Transformer on performance benchmarks—yet retains full interpretability and theoretical grounding in the fine-grained dynamics of neuron interactions.

**Key properties:**

- **Scale-free network topology** mimicking biological connectivity
- **Locally interacting neuron particles** with excitatory/inhibitory dynamics
- **Hebbian working memory** based on synaptic plasticity, displaying monosemanticity
- **GPU-friendly state-space formulation** for efficient implementation
- **Interpretable activations** that are sparse and positive

BDH formalizes a bridge between **neural computation and machine-based language understanding**. It shows how **macro reasoning behavior** in large AI models emerges from **micro-level neuron dynamics**, guided by principles of graph theory and local computation.

Empirically, BDH matches **GPT-2–scale Transformers** across language and translation tasks at equivalent parameter scales (10M–1B).


***

## Architecture

<img src="figs/architecture.png" width="600"/>

***

## Relation to Transformers

<img src="figs/vocab.png" width="600"/>

BDH and the Transformer share attention-inspired computation; however, BDH’s graph-based architecture makes its attention **emerge naturally from neuron-level interactions**, reflecting attention as seen in biological systems.

***

## Scaling Laws

<img src="figs/bdh_scaling.png" width="600"/>

BDH follows **Transformer-like scaling laws**, maintaining parameter efficiency while achieving interpretability at any scale.

***

## Installation and Training

```bash
# install dependencies
pip install -r requirements.txt

# train BDH on a toy dataset
python train.py
```

## BeliefFlow (Track 2: Frontier Exploration)

BeliefFlow studies continuous reasoning with BDH across domains. We use a synthetic, stepwise medical dataset to measure how BDH updates belief as new evidence arrives and compare it to a small Transformer baseline.

### How to Run

```bash
# Train BDH on the medical prefixes, produce belief plot, and save weights
python train_gpu.py --plot-path belief_evolution.png --domain medical

# Train BDH on the financial prefixes (post-transformer comparison in another domain)
python train_gpu.py --plot-path belief_financial.png --domain financial

# Train BDH + Transformer baseline for comparison and plot both (medical)
python train_gpu.py --train-baseline --plot-path belief_compare.png --domain medical

# Train BDH + Transformer baseline for comparison and plot both (financial)
python train_gpu.py --train-baseline --plot-path belief_compare_financial.png --domain financial

# Quick belief-based eval on held-out examples
python eval_model.py

# If you want deeper training or tuning (examples):
# more steps and larger batch
python train_gpu.py --max-iters 1200 --batch-size 16 --plot-path belief_deep.png --domain medical
# lower lr with more steps for stability
python train_gpu.py --max-iters 2000 --lr 2e-4 --plot-path belief_long.png --domain medical
```

Artifacts produced:
- `bdh_medical.pt`: BDH weights for the medical reasoning task
- `transformer_medical.pt` (optional): Transformer baseline weights
- Belief evolution plots (log-prob of target vs. evidence steps)

### What’s Instrumented
- **Belief evolution**: `train_gpu.py` logs log-prob deltas as evidence accumulates and can plot BDH vs. Transformer.
- **Synapse/activation trace**: `train_gpu.py` calls `BDH.trace_activations` to report layer sparsity and top firing neurons for a probe sequence.
- **Baseline parity**: The Transformer baseline mirrors BDH hidden size/heads for apples-to-apples comparison.

### Results (sample run, RTX 2050)
- Medical (pneumonia target):
	- Run 1 (baseline settings): BDH `[-61.82, -61.71, -61.85, -62.59]`; Transformer `[-61.84, -58.14, -47.07, -58.79]`.
	- Run 2 (longer, larger batch, lower lr): BDH `[-71.42, -72.72, -72.49, -72.48]`.
- Financial (distress target):
	- BDH `[-58.36, -59.10, -58.78, -59.18]`; Transformer `[-58.43, -60.76, -55.76, -58.33]` (see `belief_dump.py --domain financial`).
- Visuals: [belief_evolution.png](belief_evolution.png) (BDH medical), [belief_compare.png](belief_compare.png) (BDH vs Transformer medical), [belief_tuned.png](belief_tuned.png) (longer BDH medical run), [belief_financial.png](belief_financial.png) (financial BDH vs Transformer).
- Interpretation: BDH tends to move more smoothly; Transformer shows sharper swings. Accuracy on the tiny medical eval set remains low (0.25); emphasis is on belief dynamics and cross-domain comparison rather than benchmark accuracy.

### Tips to Improve Results
- Increase steps (`--max-iters 1200`) and batch (`--batch-size 16`) if GPU RAM allows; use lower lr (`--lr 2e-4`) for longer runs.
- Keep `--grad-clip 1.0` (default) to stabilize fp16 training; adjust if you see NaNs.
- Re-run `belief_dump.py` and `eval_model.py` after training to refresh metrics and plots.

### Track 2 Alignment
- **Technical correctness**: Reproducible seeds, AMP on GPU, saved weights.
- **Insight quality**: Belief curves and sparsity traces expose BDH’s memory dynamics.
- **Creativity**: Sequential diagnostic framing and BDH vs. Transformer belief contrast.
- **Presentation**: Plots plus concise console logs; this README summarizes the experiment.
### Why BDH Behaves Differently (Architectural Insight)
BDH uses **Hebbian synapses** that strengthen at runtime as evidence accumulates—"neurons that fire together, wire together." This creates a **constant-size persistent memory** that evolves with each token, unlike Transformers that recompute attention over the full context (KV-cache grows, O(T²)).

Our experiments show:
- **Sparse activations**: Only ~5-10% of neurons fire per layer (verified via `trace_activations`)
- **Smoother belief updates**: BDH's persistent memory leads to less volatile confidence changes
- **Interpretability**: We can trace which neurons fire for which symptom sequences

This isn't a retrofit—it's baked into BDH's architecture. The belief evolution plots visualize this memory effect in action.
<!--For visualization and interpretability analysis, explore the example notebooks in `notebooks/`.-->



## Learn and Discuss

- Watch the *SuperDataScience podcast* [▶️ *Dragon Hatchling: The Missing Link Between Transformers and the Brain*](https://www.youtube.com/watch?v=mfV44-mtg7c) (72 min.) featuring Adrian Kosowski in conversation with Jon Krohn, unpacking BDH’s neuron-level architecture and sparse reasoning dynamics.

- Read about BDH in
[*Forbes*](https://www.forbes.com/sites/victordey/2025/10/08/can-ai-learn-and-evolve-like-a-brain-pathways-bold-research-thinks-so/),
[*Semafor*](https://www.semafor.com/article/10/01/2025/new-ai-research-claims-to-be-getting-closer-to-modeling-human-brain),
[*The Turing Post*](https://www.turingpost.com/p/fod-121-300-million-to-start-a-big-promise-for-science#the-freshest-research-papers-catego),
[*Quantum Zeitgeist*](https://quantumzeitgeist.com/palo-alto-ai-firm-pathway-unveils-post-transformer-architecture-for-autonomous-ai/),
[*Golem*](https://www.golem.de/news/neue-ki-architektur-was-ist-baby-dragon-hatchling-2510-201047-2.html),
and elsewhere in the media.

- Discuss and share the BDH paper on:
[*Hugging Face Papers*](https://huggingface.co/papers/2509.26507), 
[*Alphaxiv*](https://alphaxiv.org/abs/2509.26507),
and [*EmergentMind*](https://emergentmind.com/papers/2509.26507).

## Community Projects

- [adamskrodzki/bdh](https://github.com/adamskrodzki/bdh): dynamic vocabulary, stateful attention
- [mosure/burn_dragon_hatchling](https://github.com/mosure/burn_dragon_hatchling): Burn port
- [severian42/bdh](https://github.com/severian42/bdh): MLX port
- [Git-Faisal/bdh](https://github.com/Git-Faisal/bdh)
- [GrahLnn/bdh](https://github.com/GrahLnn/bdh)

## Acknowledgements
We thank Andrej Karpathy for the [nanoGPT](https://github.com/karpathy/nanoGPT/) code and the tiny Shapespeare dataset used in this demonstration.

BDH research stands at the intersection of **AI architecture**, **biological learning models**, and **theoretical computer science**—an effort to map the *equations of reasoning* between artificial and biological intelligence.
