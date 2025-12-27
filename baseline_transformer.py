import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from medical_data import RESPIRATORY_DISEASES as DISEASES


@dataclass
class TransformerConfig:
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1
    vocab_size: int = 256
    block_size: int = 128


class CausalSelfAttention(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=config.n_embd,
            num_heads=config.n_head,
            dropout=config.dropout,
            batch_first=True,
        )
        self.proj = nn.Linear(config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor):
        T = x.size(1)
        mask = torch.full((T, T), float("-inf"), device=x.device)
        mask = torch.triu(mask, diagonal=1)
        attn_out, _ = self.attn(x, x, x, attn_mask=mask)
        out = self.proj(attn_out)
        return self.dropout(out)


class MLP(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        hidden = 4 * config.n_embd
        self.fc1 = nn.Linear(config.n_embd, hidden)
        self.fc2 = nn.Linear(hidden, config.n_embd)
        self.drop = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor):
        return self.drop(self.fc2(F.gelu(self.fc1(x))))


class Block(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.mlp = MLP(config)

    def forward(self, x: torch.Tensor):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class TinyTransformer(nn.Module):
    def __init__(self, config: TransformerConfig):
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_emb = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.size()
        pos = torch.arange(0, T, device=idx.device).unsqueeze(0)
        x = self.token_emb(idx) + self.pos_emb(pos)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.head(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, top_k: int | None = None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]
            if top_k is not None:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < values[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            idx_next = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, idx_next), dim=1)
        return idx


def _build_medical_text():
    samples = []
    for disease, symptoms in DISEASES.items():
        for i in range(1, len(symptoms) + 1):
            prefix = " ".join(symptoms[:i])
            samples.append(f"{prefix} => {disease}\n")
    return "".join(samples)


def ensure_data(input_file_path: str):
    if not os.path.exists(input_file_path):
        with open(input_file_path, "w", encoding="utf-8") as f:
            f.write(_build_medical_text())


def _load_arrays(input_file_path: str):
    with open(input_file_path, "rb") as f:
        data = np.frombuffer(f.read(), dtype=np.uint8)
    split = int(0.9 * len(data))
    return data[:split], data[split:]


def _get_batch(arr: np.ndarray, block_size: int, batch_size: int, device: torch.device):
    ix = torch.randint(len(arr) - block_size, (batch_size,))
    x = torch.stack([
        torch.from_numpy(arr[i : i + block_size].astype(np.int64))
        for i in ix
    ])
    y = torch.stack([
        torch.from_numpy(arr[i + 1 : i + 1 + block_size].astype(np.int64))
        for i in ix
    ])
    return x.to(device), y.to(device)


def train_transformer(
    input_file_path: str,
    device: torch.device,
    config: TransformerConfig = TransformerConfig(),
    batch_size: int = 8,
    max_iters: int = 400,
    lr: float = 3e-4,
    weight_decay: float = 0.1,
    log_freq: int = 50,
):
    ensure_data(input_file_path)
    train_arr, val_arr = _load_arrays(input_file_path)

    model = TinyTransformer(config).to(device)
    model.train()
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    loss_acc = 0.0
    steps_acc = 0
    for step in range(max_iters):
        x, y = _get_batch(train_arr, config.block_size, batch_size, device)
        logits, loss = model(x, y)

        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()

        loss_acc += loss.item()
        steps_acc += 1

        if step % log_freq == 0:
            print(f"[Transformer] step {step}/{max_iters} | loss {loss_acc / steps_acc:.4f}")
            loss_acc = 0.0
            steps_acc = 0

    return model


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    input_file_path = os.path.join(os.path.dirname(__file__), "input.txt")
    model = train_transformer(input_file_path, device)
    torch.save(model.state_dict(), "transformer_medical.pt")
    print("Saved transformer_medical.pt")
