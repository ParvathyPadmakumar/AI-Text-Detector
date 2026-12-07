"""CSV ingestion, deterministic grouped split, and text dataset."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Dataset
from transformers import AutoTokenizer

from aitd.features import POS2ID, aligned_pos_ids, pos_features, tag_words
from aitd.labels import normalize_label


def load_dataset(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    lower = {str(c).lower(): c for c in frame.columns}
    text_col = lower.get("text") or lower.get("content")
    label_col = lower.get("label") or lower.get("class")
    if text_col is None or label_col is None:
        raise ValueError("CSV requires text and label columns")
    out = pd.DataFrame({"text": frame[text_col].fillna("").astype(str),
                        "label": frame[label_col].map(normalize_label)})
    group_col = lower.get("group_id") or lower.get("generator") or lower.get("source")
    out["group"] = frame[group_col].fillna("unknown").astype(str) if group_col else out["text"].map(
        lambda value: hashlib.sha256(value.strip().lower().encode()).hexdigest())
    out = out[out.text.str.strip().ne("")].drop_duplicates(subset="text").reset_index(drop=True)
    return out


def split_dataset(frame: pd.DataFrame, output_dir: Path, seed: int = 42) -> dict:
    """Group-aware train/validation/test split, saved as reusable CSV manifests."""
    output_dir.mkdir(parents=True, exist_ok=True)
    indices = list(range(len(frame)))
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    trainval, test = next(splitter.split(indices, frame.label, frame.group))
    tv = frame.iloc[trainval]
    splitter2 = GroupShuffleSplit(n_splits=1, test_size=0.125, random_state=seed + 1)
    train_rel, val_rel = next(splitter2.split(tv.index, tv.label, tv.group))
    splits = {"train": tv.iloc[train_rel], "validation": tv.iloc[val_rel], "test": frame.iloc[test]}
    for name, subset in splits.items(): subset.to_csv(output_dir / f"{name}.csv", index=False)
    manifest = {"seed": seed, "rows": {k: len(v) for k, v in splits.items()},
                "groups": {k: sorted(v.group.unique().tolist()) for k, v in splits.items()}}
    (output_dir / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


class TextDataset(Dataset):
    def __init__(self, frame, tokenizer, max_length=512):
        self.frame, self.tokenizer, self.max_length = frame.reset_index(drop=True), tokenizer, max_length

    def __len__(self): return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        text = row.text
        enc = self.tokenizer(text, truncation=True, max_length=self.max_length,
                             padding="max_length", return_offsets_mapping=True, return_tensors="pt")
        offsets = [tuple(x) for x in enc.pop("offset_mapping")[0].tolist()]
        tags, _ = tag_words(text)
        ids = aligned_pos_ids(text, offsets)
        feats = pos_features(tags, text)
        return {"input_ids": enc["input_ids"].squeeze(0), "attention_mask": enc["attention_mask"].squeeze(0),
                "pos_ids": torch.tensor(ids), "pos_features": torch.tensor(feats, dtype=torch.float32),
                "labels": torch.tensor(int(row.label), dtype=torch.long)}


def make_tokenizer(name="microsoft/deberta-v3-base"):
    return AutoTokenizer.from_pretrained(name, use_fast=True)
