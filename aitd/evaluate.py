"""Held-out evaluation and artifact writer."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from torch.utils.data import DataLoader

from aitd.data import TextDataset, make_tokenizer
from aitd.models import Detector


def evaluate(model_id: str, data_dir: Path, model_dir: Path, output_file: Path,
             batch_size=4, device="auto") -> dict:
    device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else
                          "cpu" if device == "auto" else device)
    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    tokenizer = make_tokenizer(metadata["encoder"])
    ds = TextDataset(pd.read_csv(data_dir / "test.csv"), tokenizer, metadata["max_length"])
    loader = DataLoader(ds, batch_size=batch_size)
    model = Detector(model_id, encoder_name=metadata["encoder"]).to(device)
    model.load_state_dict(torch.load(model_dir / "model.pt", map_location=device, weights_only=True))
    model.eval(); truth, scores = [], []
    with torch.no_grad():
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            logits = model(**{k: v for k, v in batch.items() if k != "labels"})["logits"]
            truth.extend(batch["labels"].cpu().tolist()); scores.extend(torch.softmax(logits, -1)[:, 1].cpu().tolist())
    pred = (np.asarray(scores) >= float(metadata.get("threshold", 0.5))).astype(int)
    result = {"model_id": model_id, "model_version": metadata.get("version", "local"),
              "sample_count": len(truth), "accuracy": accuracy_score(truth, pred),
              "balanced_accuracy": balanced_accuracy_score(truth, pred),
              "macro_f1": f1_score(truth, pred, average="macro", zero_division=0),
              "ai_precision": precision_score(truth, pred, zero_division=0),
              "ai_recall": recall_score(truth, pred, zero_division=0),
              "human_false_positive_rate": 1 - recall_score(1-np.asarray(truth), 1-pred, zero_division=0),
              "roc_auc": roc_auc_score(truth, scores) if len(set(truth)) == 2 else None,
              "confusion_matrix": confusion_matrix(truth, pred, labels=[0, 1]).tolist(),
              "score_type": metadata.get("score_type", "uncalibrated_score")}
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
