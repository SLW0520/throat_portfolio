"""Canonical label definitions shared by every experiment."""

LABEL_TO_ID = {
    "1咽部良性肿瘤": 1,
    "2咽部恶性肿瘤": 2,
    "3喉良性肿瘤": 3,
    "4喉恶性肿瘤": 4,
    "5声带息肉": 5,
}
ID_TO_LABEL = {value: key for key, value in LABEL_TO_ID.items()}
CLASS_IDS = tuple(sorted(ID_TO_LABEL))


def normalize_label(value: str) -> int:
    text = str(value).strip()
    if text in LABEL_TO_ID:
        return LABEL_TO_ID[text]
    if text in {str(class_id) for class_id in CLASS_IDS}:
        return int(text)
    raise ValueError(f"Unknown class label: {value!r}")
