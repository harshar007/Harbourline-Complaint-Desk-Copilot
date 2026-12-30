"""Fine-tuned DistilBERT complaint classifier for 7 product groups."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from backend.app.ml.complaint_classification.preprocessing import ID_TO_LABEL, LABEL_TO_ID

BASE_MODEL_NAME = "distilbert-base-uncased"


class HFComplaintDataset(Dataset):
    def __init__(self, encodings: dict[str, Any], labels: np.ndarray | None = None) -> None:
        self.encodings = encodings
        self.labels = labels

    def __len__(self) -> int:
        return len(self.encodings["input_ids"])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        item = {k: torch.tensor(v[idx], dtype=torch.long) for k, v in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = torch.tensor(int(self.labels[idx]), dtype=torch.long)
        return item


def train_and_predict_distilbert(
    train_texts: list[str],
    train_labels: np.ndarray,
    val_texts: list[str],
    val_labels: np.ndarray,
    test_texts: list[str],
    *,
    save_dir: Path,
    model_name: str = BASE_MODEL_NAME,
    max_len: int = 192,
    batch_size: int = 16,
    epochs: int = 2,
    lr: float = 3e-5,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Fine-tune DistilBERT, save best checkpoint to save_dir, return 2023 test probs."""
    from sklearn.metrics import f1_score

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = dev.type == "cuda"
    print(f"  [DistilBERT] device={dev}, amp={use_amp}, epochs={epochs}, batch_size={batch_size}, max_len={max_len}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tr_enc = tokenizer(train_texts, truncation=True, padding=True, max_length=max_len)
    val_enc = tokenizer(val_texts, truncation=True, padding=True, max_length=max_len)
    te_enc = tokenizer(test_texts, truncation=True, padding=True, max_length=max_len)

    tr_loader = DataLoader(HFComplaintDataset(tr_enc, train_labels), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(HFComplaintDataset(val_enc, val_labels), batch_size=batch_size * 2, shuffle=False)
    te_loader = DataLoader(HFComplaintDataset(te_enc), batch_size=batch_size * 2, shuffle=False)

    num_classes = len(LABEL_TO_ID)
    counts = np.bincount(train_labels, minlength=num_classes).astype(float)
    weights = np.sqrt(counts.sum() / np.maximum(counts, 1.0) / num_classes)
    class_weights = torch.tensor(weights, dtype=torch.float32, device=dev)

    torch.manual_seed(42)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_classes,
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    ).to(dev)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(tr_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(0.1 * total_steps)), num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_f1 = -1.0
    history: list[dict[str, Any]] = []
    save_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in tr_loader:
            input_ids = batch["input_ids"].to(dev)
            attention_mask = batch["attention_mask"].to(dev)
            labels = batch["labels"].to(dev)
            optimizer.zero_grad()
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = criterion(outputs.logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total_loss += float(loss.item()) * len(labels)

        model.eval()
        val_preds = []
        with torch.no_grad():
            for batch in val_loader:
                with torch.amp.autocast("cuda", enabled=use_amp):
                    outputs = model(
                        input_ids=batch["input_ids"].to(dev),
                        attention_mask=batch["attention_mask"].to(dev),
                    )
                val_preds.extend(outputs.logits.argmax(dim=1).cpu().numpy().tolist())
        val_macro_f1 = float(f1_score(val_labels, val_preds, average="macro", zero_division=0))
        avg_loss = total_loss / len(train_labels)
        history.append({"epoch": epoch, "train_loss": round(avg_loss, 4), "val_macro_f1": round(val_macro_f1, 4)})
        print(f"  [DistilBERT] Epoch {epoch}/{epochs} loss={avg_loss:.4f} val_macro_f1={val_macro_f1:.4f}")

        if val_macro_f1 > best_f1:
            best_f1 = val_macro_f1
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)

    # Reload best checkpoint for 2023 test predictions
    best_model = AutoModelForSequenceClassification.from_pretrained(save_dir).to(dev)
    best_model.eval()
    probs_list = []
    with torch.no_grad():
        for batch in te_loader:
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = best_model(
                    input_ids=batch["input_ids"].to(dev),
                    attention_mask=batch["attention_mask"].to(dev),
                )
            probs = torch.softmax(outputs.logits.float(), dim=1).cpu().numpy()
            probs_list.append(probs)
    test_probs = np.vstack(probs_list)
    return test_probs, history
