
"""Clean and deduplicate data/raw/dataset.jsonl."""

import json
import unicodedata

from common import LABELS, ROOT, read_jsonl


def clean(text):
    text = unicodedata.normalize("NFC", text)
    return " ".join(text.split())


def main():
    input_path = ROOT / "data/raw/dataset.jsonl"
    output_path = ROOT / "data/processed/dataset.jsonl"

    rows = read_jsonl(input_path)

    if any(row.get("review") == 1 for row in rows):
        rows = [row for row in rows if row.get("review") == 1]
        print("Using reviewed rows only")

    unique = {}
    conflicts = 0

    for n, row in enumerate(rows, start=1):
        missing = [label for label in LABELS if row.get(label) not in (0, 1)]

        if missing:
            raise SystemExit(
                f"Row {n}: label(s) {missing} must be 0 or 1"
            )

        text = clean(row["text"])

        if not text:
            continue

        item = {
            "text": text,
            **{label: int(row[label]) for label in LABELS}
        }

        previous = unique.get(text)

        if previous and previous != item:
            conflicts += 1

        unique[text] = item

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as file:
        for item in unique.values():
            file.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"{len(rows)} rows -> {len(unique)} unique sentences")

    if conflicts:
        print(
            f"WARNING: {conflicts} duplicates had different labels "
            "(last one kept)"
        )

    for label in LABELS:
        count = sum(item[label] for item in unique.values())
        print(f"  {label:14s}{count}")


if __name__ == "__main__":
    main()
