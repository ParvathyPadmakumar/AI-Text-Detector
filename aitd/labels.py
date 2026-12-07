LABELS = ("HUMAN", "AI")
LABEL2ID = {label: index for index, label in enumerate(LABELS)}


def normalize_label(value: object) -> int:
    text = str(value).strip().lower()
    mapping = {"human": 0, "0": 0, "real": 0, "human_written": 0,
               "ai": 1, "1": 1, "machine": 1, "synthetic": 1, "ai_generated": 1}
    if text not in mapping:
        raise ValueError(f"Unsupported label {value!r}; use HUMAN/AI or 0/1")
    return mapping[text]
