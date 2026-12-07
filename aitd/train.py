"""Single-architecture fine-tuning with best-validation checkpoint export."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader

from aitd.data import TextDataset, make_tokenizer
from aitd.features import POS2ID, UPOS
from aitd.models import Detector


def train(model_id: str, data_dir: Path, output_dir: Path, *, epochs=3, batch_size=4,
          learning_rate=2e-5, max_length=512, seed=42, device="auto"):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else
                          "cpu" if device == "auto" else device)
    tokenizer = make_tokenizer()
    datasets = {k: TextDataset(pd.read_csv(data_dir / f"{k}.csv"), tokenizer, max_length)
                for k in ("train", "validation")}
    loaders = {k: DataLoader(v, batch_size=batch_size, shuffle=k == "train") for k, v in datasets.items()}
    model = Detector(model_id).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    best_f1 = -1.0
    output_dir.mkdir(parents=True, exist_ok=True)
    for epoch in range(epochs):
        model.train()
        for batch in loaders["train"]:
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(**{k: v for k, v in batch.items() if k != "labels"})["logits"], batch["labels"])
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); optimizer.step()
        model.eval(); y_true, y_pred = [], []
        with torch.no_grad():
            for batch in loaders["validation"]:
                batch = {k: v.to(device) for k, v in batch.items()}
                logits = model(**{k: v for k, v in batch.items() if k != "labels"})["logits"]
                y_true.extend(batch["labels"].cpu().tolist()); y_pred.extend(logits.argmax(-1).cpu().tolist())
        score = f1_score(y_true, y_pred, average="macro", zero_division=0)
        if score > best_f1:
            best_f1 = score
            torch.save(model.state_dict(), output_dir / "model.pt")
            tokenizer.save_pretrained(output_dir)
            metadata = {"model_id": model_id, "model_name": model_id, "encoder": "microsoft/deberta-v3-base",
                        "max_length": max_length, "pos2id": POS2ID, "upos": list(UPOS),
                        "threshold": 0.5, "score_type": "uncalibrated_score", "seed": seed,
                        "epoch": epoch + 1, "validation_macro_f1": score, "best_validation_accuracy": accuracy_score(y_true, y_pred)}
            (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return best_f1
