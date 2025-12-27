import torch
import bdh
import torch.nn.functional as F
from medical_data import DISEASES

# -----------------------------
# DEVICE
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# -----------------------------
# LOAD MODEL
# -----------------------------
config = bdh.BDHConfig(
    n_layer=4,
    n_head=4,
    n_embd=128
)

model = bdh.BDH(config).to(device)

state_dict = torch.load(
    "bdh_medical.pt",
    map_location=device,
    weights_only=True
)
model.load_state_dict(state_dict)
model.eval()

print("Model loaded.")

# -----------------------------
# TOKENIZER (char-level)
# -----------------------------
def encode(text):
    return torch.tensor(
        bytearray(text, "utf-8"),
        dtype=torch.long,
        device=device
    ).unsqueeze(0)

# -----------------------------
# BELIEF SCORE (log-prob of string)
# -----------------------------
def belief_score(context, target):
    tokens = encode(context)

    with torch.no_grad():
        logits, _ = model(tokens, tokens)
        log_probs = torch.log_softmax(logits[0, -1], dim=-1)

    score = 0.0
    for c in target:
        score += log_probs[ord(c)].item()

    return score

# -----------------------------
# PREDICT BY MAX BELIEF
# -----------------------------
def predict_disease(context, candidate_diseases):
    scores = {
        d: belief_score(context, d)
        for d in candidate_diseases
    }
    return max(scores, key=scores.get), scores

# -----------------------------
# TEST SET
# -----------------------------
eval_set = [
    ("fever cough lung_inflammation", "pneumonia"),
    ("persistent_cough night_sweats", "tuberculosis"),
    ("wheezing shortness_of_breath", "asthma"),
    ("persistent_cough mucus_production", "bronchitis"),
]

print("\n=== Disease Separation Test (Belief-Based) ===\n")

correct = 0
for context, label in eval_set:
    pred, scores = predict_disease(context, list(DISEASES.keys()))

    print(f"Input: {context}")
    print(f"Predicted: {pred}")
    print(f"Expected : {label}")
    print(f"Top beliefs:", sorted(scores.items(), key=lambda x: -x[1])[:3])
    print("Result:", "CORRECT" if pred == label else "INCORRECT")
    print("-" * 60)

    correct += int(pred == label)

print(f"\nFinal Accuracy: {correct / len(eval_set):.2f}")
