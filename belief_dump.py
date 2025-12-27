import argparse

import torch

import bdh
import baseline_transformer


MEDICAL_STEPS = [
    "fever",
    "fever cough",
    "fever cough elevated_wbc",
    "fever cough elevated_wbc lung_inflammation",
]

FINANCIAL_STEPS = [
    "liquidity_crunch",
    "liquidity_crunch rating_downgrade",
    "liquidity_crunch rating_downgrade covenant_breach",
    "liquidity_crunch rating_downgrade covenant_breach sudden_outflows",
]


def run(domain: str):
    if domain == "medical":
        steps = MEDICAL_STEPS
        target = "pneumonia"
    else:
        steps = FINANCIAL_STEPS
        target = "distress"

    cfg = bdh.BDHConfig(n_layer=4, n_head=4, n_embd=128)
    bdh_model = bdh.BDH(cfg)
    bdh_model.load_state_dict(torch.load(f"bdh_{domain}.pt", map_location="cpu", weights_only=True))
    bdh_model.eval()

    def belief(model, text: str) -> float:
        tokens = torch.tensor(bytearray(text, "utf-8"), dtype=torch.long).unsqueeze(0)
        with torch.no_grad():
            logits, _ = model(tokens, tokens)
            log_probs = torch.log_softmax(logits[0, -1], dim=-1)
        return sum(log_probs[ord(c)].item() for c in target)

    bdh_scores = [belief(bdh_model, s) for s in steps]

    try:
        t_cfg = baseline_transformer.TransformerConfig(
            n_layer=cfg.n_layer,
            n_head=cfg.n_head,
            n_embd=cfg.n_embd,
            block_size=128,
        )
        t_model = baseline_transformer.TinyTransformer(t_cfg)
        t_model.load_state_dict(torch.load(f"transformer_{domain}.pt", map_location="cpu", weights_only=True))
        t_model.eval()
        transformer_scores = [belief(t_model, s) for s in steps]
    except FileNotFoundError:
        transformer_scores = None

    print(f"Domain: {domain}")
    print("BDH belief scores:", bdh_scores)
    if transformer_scores is not None:
        print("Transformer belief scores:", transformer_scores)
    else:
        print("Transformer weights not found; skipping baseline scores.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--domain", choices=["medical", "financial"], default="medical")
    args = parser.parse_args()
    run(args.domain)
