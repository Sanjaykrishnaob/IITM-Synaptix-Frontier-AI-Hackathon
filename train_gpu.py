# Copyright Pathway Technology, Inc.

import argparse
import os
from contextlib import nullcontext

import bdh
import numpy as np
import torch
import torch.nn.functional as F

import baseline_transformer
from medical_data import RESPIRATORY_DISEASES as DISEASES


# -----------------------------
# DEVICE
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# -----------------------------
# DTYPE
# -----------------------------
if device.type == "cuda":
    ctx = torch.amp.autocast("cuda", dtype=torch.float16)
    scaler = torch.amp.GradScaler("cuda")
else:
    ctx = nullcontext()
    scaler = None

torch.manual_seed(1337)
if device.type == "cuda":
    torch.cuda.manual_seed(1337)

# -----------------------------
# CONFIG (SMALL MODEL – INTENTIONAL)
# -----------------------------
BDH_CONFIG = bdh.BDHConfig(
    n_layer=4,
    n_head=4,
    n_embd=128
)

BLOCK_SIZE = 128
BATCH_SIZE = 8
MAX_ITERS = 400
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.1
LOG_FREQ = 50
GRAD_CLIP = 1.0

input_file_path = os.path.join(os.path.dirname(__file__), "input_medical.txt")

# -----------------------------
# DATA
# -----------------------------
FIN_SCENARIOS = {
    "distress": [
        "liquidity_crunch",
        "rating_downgrade",
        "covenant_breach",
        "sudden_outflows",
    ],
    "stable": [
        "steady_cashflows",
        "solid_guidance",
        "refinancing_success",
        "cost_controls",
    ],
    "recovery": [
        "capital_injection",
        "debt_reschedule",
        "margin_improvement",
        "guidance_upgrade",
    ],
}


def build_medical_text():
    samples = []
    for disease, symptoms in DISEASES.items():
        for i in range(1, len(symptoms) + 1):
            prefix = " ".join(symptoms[:i])
            samples.append(f"{prefix} => {disease}\n")
    return "".join(samples)


def build_financial_text():
    samples = []
    for label, events in FIN_SCENARIOS.items():
        for i in range(1, len(events) + 1):
            prefix = " ".join(events[:i])
            samples.append(f"{prefix} => {label}\n")
    return "".join(samples)


def fetch_data(domain: str, path: str):
    if domain == "medical":
        text = build_medical_text()
    elif domain == "financial":
        text = build_financial_text()
    else:
        raise ValueError(f"Unknown domain {domain}")

    with open(path, "w", encoding="utf-8") as f:
        f.write(text)

def get_batch(batch_size: int, block_size: int, path: str):
    data = np.memmap(path, dtype=np.uint8, mode="r")
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([
        torch.from_numpy(data[i:i+block_size].astype(np.int64))
        for i in ix
    ])
    y = torch.stack([
        torch.from_numpy(data[i+1:i+1+block_size].astype(np.int64))
        for i in ix
    ])

    return x.to(device), y.to(device)

# -----------------------------
# CONFIDENCE FUNCTION
# -----------------------------
def belief_score(model, text, target):
    tokens = torch.tensor(
        bytearray(text, "utf-8"),
        dtype=torch.long,
        device=device
    ).unsqueeze(0)

    with torch.no_grad():
        logits, _ = model(tokens, tokens)
        log_probs = torch.log_softmax(logits[0, -1], dim=-1)

    score = 0.0
    for c in target:
        score += log_probs[ord(c)].item()

    return score

def belief_gain(model, prev_text, new_text, target):
    return belief_score(model, new_text, target) - belief_score(model, prev_text, target)


def belief_curve(model, steps, target):
    scores = []
    for s in steps:
        scores.append(belief_score(model, s, target))
    return scores


def plot_curves(curves, steps, out_path):
    # Lazy import to keep dependency optional during training-only runs.
    import matplotlib.pyplot as plt

    plt.figure(figsize=(8, 4))
    for name, values in curves.items():
        plt.plot(range(len(steps)), values, marker="o", label=name)
    plt.xticks(range(len(steps)), steps, rotation=20, ha="right")
    plt.ylabel("log-prob(target)")
    plt.xlabel("evidence step")
    plt.title("Belief evolution toward target")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    print(f"Saved belief plot to {out_path}")


def inspect_synapses(model, probe_text):
    tokens = torch.tensor(
        bytearray(probe_text, "utf-8"), dtype=torch.long, device=device
    ).unsqueeze(0)
    _, stats = model.trace_activations(tokens, top_k=6)
    print("\nSynapse/activation trace for probe:", probe_text)
    for s in stats:
        print(
            f"Layer {s['layer']}: sparsity={s['sparsity']:.4f} | top neurons {s['top_neurons']}"
        )



# -----------------------------
# MAIN
# -----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train BDH medical model and probes")
    parser.add_argument("--train-baseline", action="store_true", help="Train transformer baseline for comparison")
    parser.add_argument("--skip-plot", action="store_true", help="Skip plotting belief curves")
    parser.add_argument("--plot-path", default="belief_evolution.png", help="Output path for belief plot")
    parser.add_argument("--max-iters", type=int, default=MAX_ITERS, help="Training steps for BDH (default 400)")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="Learning rate (default 3e-4)")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Batch size (default 8)")
    parser.add_argument("--grad-clip", type=float, default=GRAD_CLIP, help="Gradient clip norm (default 1.0)")
    parser.add_argument("--domain", choices=["medical", "financial"], default="medical", help="Domain to train/evaluate")
    args = parser.parse_args()

    # Override defaults with CLI
    MAX_ITERS = args.max_iters
    LEARNING_RATE = args.lr
    BATCH_SIZE = args.batch_size
    GRAD_CLIP = args.grad_clip

    input_file_path = os.path.join(os.path.dirname(__file__), f"input_{args.domain}.txt")
    fetch_data(args.domain, input_file_path)

    model = bdh.BDH(BDH_CONFIG).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    x, y = get_batch(BATCH_SIZE, BLOCK_SIZE, input_file_path)
    model.train()

    loss_acc = 0.0
    steps_acc = 0

    for step in range(MAX_ITERS):
        with ctx:
            _, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        if device.type == "cuda":
            scaler.scale(loss).backward()
            if GRAD_CLIP is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if GRAD_CLIP is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()

        x, y = get_batch(BATCH_SIZE, BLOCK_SIZE, input_file_path)

        loss_acc += loss.item()
        steps_acc += 1

        if step % LOG_FREQ == 0:
            print(f"Step {step}/{MAX_ITERS} | Loss {loss_acc / steps_acc:.4f}")
            loss_acc = 0.0
            steps_acc = 0

    # Save BDH weights for reuse.
    bdh_out = f"bdh_{args.domain}.pt"
    torch.save(model.state_dict(), bdh_out)
    print(f"BDH model saved: {bdh_out}")

    if args.domain == "medical":
        steps = [
            "fever",
            "fever cough",
            "fever cough elevated_wbc",
            "fever cough elevated_wbc lung_inflammation",
        ]
        target = "pneumonia"
    else:
        steps = [
            "liquidity_crunch",
            "liquidity_crunch rating_downgrade",
            "liquidity_crunch rating_downgrade covenant_breach",
            "liquidity_crunch rating_downgrade covenant_breach sudden_outflows",
        ]
        target = "distress"

    print("\nBelief evolution (BDH, sequential evidence):\n")
    prev = steps[0]
    print(f"{prev:55s} -> baseline")
    for s in steps[1:]:
        delta = belief_gain(model, prev, s, target)
        print(f"{s:55s} -> Δbelief {delta:+.3f}")
        prev = s

    inspect_synapses(model, probe_text=steps[-1])

    curves = {"BDH": belief_curve(model, steps, target)}

    if args.train_baseline:
        print("\nTraining transformer baseline for comparison...\n")
        transformer_model = baseline_transformer.train_transformer(
            input_file_path=input_file_path,
            device=device,
            config=baseline_transformer.TransformerConfig(
                n_layer=BDH_CONFIG.n_layer,
                n_head=BDH_CONFIG.n_head,
                n_embd=BDH_CONFIG.n_embd,
                block_size=BLOCK_SIZE,
            ),
            batch_size=BATCH_SIZE,
            max_iters=MAX_ITERS,
            lr=LEARNING_RATE,
            weight_decay=WEIGHT_DECAY,
            log_freq=LOG_FREQ,
        )
        transformer_out = f"transformer_{args.domain}.pt"
        torch.save(transformer_model.state_dict(), transformer_out)
        print(f"Transformer baseline saved: {transformer_out}")

        def transformer_belief(text, target):
            tokens = torch.tensor(
                bytearray(text, "utf-8"),
                dtype=torch.long,
                device=device,
            ).unsqueeze(0)
            with torch.no_grad():
                logits, _ = transformer_model(tokens, tokens)
                log_probs = torch.log_softmax(logits[0, -1], dim=-1)
            score = 0.0
            for c in target:
                score += log_probs[ord(c)].item()
            return score

        curves["Transformer"] = [transformer_belief(s, target) for s in steps]

    if not args.skip_plot:
        plot_curves(curves, steps, args.plot_path)

    # Final generation demo remains BDH-only to showcase streaming reasoning.
    model.eval()
    prompt = torch.tensor(
        bytearray("fever cough", "utf-8"),
        dtype=torch.long,
        device=device
    ).unsqueeze(0)

    out = model.generate(prompt, max_new_tokens=60, top_k=5)
    print("\nGenerated diagnosis (BDH):\n")
    print(bytes(out[0].cpu().numpy()).decode(errors="replace"))
