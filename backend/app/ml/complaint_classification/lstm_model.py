"""PyTorch BiLSTM complaint classifier with train-only vocabulary."""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(str(text or "").lower())


def build_vocab(texts: list[str], max_vocab: int = 20_000, min_freq: int = 2) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for text in texts:
        counter.update(tokenize(text))
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for word, freq in counter.most_common(max_vocab - 2):
        if freq < min_freq:
            break
        vocab[word] = len(vocab)
    return vocab


def encode_texts(texts: list[str], vocab: dict[str, int], max_len: int = 200) -> np.ndarray:
    unk = vocab["<UNK>"]
    arr = np.zeros((len(texts), max_len), dtype=np.int64)
    for i, text in enumerate(texts):
        tokens = tokenize(text)[:max_len]
        for j, tok in enumerate(tokens):
            arr[i, j] = vocab.get(tok, unk)
    return arr


class TokenDataset(Dataset):
    def __init__(self, x: np.ndarray, y: np.ndarray | None = None) -> None:
        self.x = torch.from_numpy(np.array(x, copy=True))
        self.y = torch.from_numpy(np.array(y, copy=True)).long() if y is not None else None

    def __len__(self) -> int:
        return len(self.x)

    def __getitem__(self, idx: int):
        if self.y is None:
            return self.x[idx]
        return self.x[idx], self.y[idx]


class BiLSTMClassifier(nn.Module):
    """Bidirectional LSTM with mean+max masked pooling over sequence outputs."""

    def __init__(
        self,
        vocab_size: int,
        num_classes: int = 7,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(
            embed_dim,
            hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 4, num_classes)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        mask = (input_ids != 0).unsqueeze(-1).float()
        emb = self.dropout(self.embedding(input_ids))
        out, _ = self.lstm(emb)
        lengths = mask.sum(dim=1).clamp(min=1.0)
        mean_pool = (out * mask).sum(dim=1) / lengths
        masked_out = out.masked_fill(mask == 0, -1e4)
        max_pool = masked_out.max(dim=1).values
        pooled = self.dropout(torch.cat([mean_pool, max_pool], dim=1))
        return self.fc(pooled)


def train_and_predict_lstm(
    train_texts: list[str],
    train_labels: np.ndarray,
    val_texts: list[str],
    val_labels: np.ndarray,
    test_texts: list[str],
    *,
    num_classes: int = 7,
    max_len: int = 200,
    batch_size: int = 64,
    epochs: int = 6,
    lr: float = 1.5e-3,
    device: str | None = None,
) -> tuple[BiLSTMClassifier, dict[str, int], np.ndarray, list[dict[str, Any]]]:
    """Train BiLSTM on 2021-2022, checkpoint best val macro-F1, return test probabilities."""
    from sklearn.metrics import f1_score

    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    vocab = build_vocab(train_texts, max_vocab=20_000, min_freq=2)

    X_tr = encode_texts(train_texts, vocab, max_len=max_len)
    X_val = encode_texts(val_texts, vocab, max_len=max_len)
    X_te = encode_texts(test_texts, vocab, max_len=max_len)

    tr_loader = DataLoader(TokenDataset(X_tr, train_labels), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TokenDataset(X_val, val_labels), batch_size=128, shuffle=False)
    te_loader = DataLoader(TokenDataset(X_te), batch_size=128, shuffle=False)

    # Softened inverse-frequency class weights to boost macro-F1 without destabilizing precision
    counts = np.bincount(train_labels, minlength=num_classes).astype(float)
    weights = np.sqrt(counts.sum() / np.maximum(counts, 1.0) / num_classes)
    class_weights = torch.tensor(weights, dtype=torch.float32, device=dev)

    torch.manual_seed(42)
    model = BiLSTMClassifier(vocab_size=len(vocab), num_classes=num_classes).to(dev)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_f1 = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in tr_loader:
            bx, by = bx.to(dev), by.to(dev)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(bx)
        scheduler.step()

        model.eval()
        val_preds = []
        with torch.no_grad():
            for bx, _ in val_loader:
                logits = model(bx.to(dev))
                val_preds.extend(logits.argmax(dim=1).cpu().numpy().tolist())
        val_macro_f1 = float(f1_score(val_labels, val_preds, average="macro", zero_division=0))
        avg_loss = total_loss / len(train_labels)
        history.append({"epoch": epoch, "train_loss": round(avg_loss, 4), "val_macro_f1": round(val_macro_f1, 4)})
        print(f"  [BiLSTM] Epoch {epoch}/{epochs} loss={avg_loss:.4f} val_macro_f1={val_macro_f1:.4f}")

        if val_macro_f1 > best_f1:
            best_f1 = val_macro_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    probs_list = []
    with torch.no_grad():
        for bx in te_loader:
            logits = model(bx.to(dev))
            probs = torch.softmax(logits, dim=1).cpu().numpy()
            probs_list.append(probs)
    test_probs = np.vstack(probs_list)
    return model, vocab, test_probs, history
