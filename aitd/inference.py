"""Checkpoint discovery, lazy model loading, and prediction formatting."""
from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from aitd.features import POS2ID, aligned_pos_ids, pos_features, tag_words
from aitd.models import Detector

MODEL_NAMES = {"A1": "DeBERTa baseline", "A2": "DeBERTa + POS statistics",
               "A3": "DeBERTa + POS BiLSTM", "A4": "DeBERTa + POS aware gated fusion"}


class ModelRegistry:
    def __init__(self, root: Path, device="auto"):
        self.root = root
        self.device = torch.device("cuda" if device == "auto" and torch.cuda.is_available() else
                                   "cpu" if device == "auto" else device)
        self.loaded = {}
        self.status = {}
        for model_id in MODEL_NAMES:
            path = root / model_id
            self.status[model_id] = {"model_id": model_id, "model_name": MODEL_NAMES[model_id],
                                     "status": "ready" if (path / "model.pt").exists() else "unavailable",
                                     "reason": None if (path / "model.pt").exists() else "Checkpoint not found"}

    def list_models(self): return list(self.status.values())

    def get(self, model_id):
        if model_id not in MODEL_NAMES: raise KeyError(model_id)
        if self.status[model_id]["status"] != "ready": raise FileNotFoundError("Checkpoint not found")
        if model_id not in self.loaded:
            path = self.root / model_id
            metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
            tokenizer = AutoTokenizer.from_pretrained(path, use_fast=True)
            model = Detector(model_id, encoder_name=metadata["encoder"]).to(self.device)
            model.load_state_dict(torch.load(path / "model.pt", map_location=self.device, weights_only=True))
            model.eval()
            self.loaded[model_id] = (model, tokenizer, metadata)
        return self.loaded[model_id]

    def predict(self, model_id, text, explain=False):
        model, tokenizer, metadata = self.get(model_id)
        tags, spans = tag_words(text)
        encoded = tokenizer(text, truncation=True, max_length=metadata["max_length"],
                            return_offsets_mapping=True, return_tensors="pt")
        offsets = [tuple(x) for x in encoded.pop("offset_mapping")[0].tolist()]
        pos_ids = aligned_pos_ids(text, offsets)
        features = pos_features(tags, text)
        inputs = {k: v.to(self.device) for k, v in encoded.items()}
        inputs["pos_ids"] = torch.tensor([pos_ids], device=self.device)
        inputs["pos_features"] = torch.tensor([features], device=self.device)
        with torch.no_grad():
            output = model(**inputs)
            probs = torch.softmax(output["logits"], dim=-1)[0].cpu().tolist()
        threshold = float(metadata.get("threshold", 0.5))
        response = {"model_id": model_id, "model_name": MODEL_NAMES[model_id],
                    "model_version": metadata.get("version", "local"), "ai_score": probs[1],
                    "human_score": probs[0], "score_type": metadata.get("score_type", "uncalibrated_score"),
                    "predicted_label": "AI" if probs[1] >= threshold else "HUMAN", "threshold": threshold,
                    "explanations": {"status": "unavailable", "message": "Token attribution is not enabled for this checkpoint."},
                    "warnings": ["Experimental estimate; not proof of authorship."]}
        if explain:
            response["explanations"] = {"status": "available", "method": "POS contribution summary",
                "message": "POS-tag spans are descriptive inputs, not word-level authorship evidence.",
                "pos_spans": [{"start": start, "end": end, "tag": tag} for tag, (start, end) in zip(tags, spans)]}
        return response
