"""Generate maternal-link suggestions from a lynx identity CSV export."""

import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path

JUVENILE_CODE = re.compile(
    r"(?P<mother>.+?)[_\s]+(?:juv\.?\s*[0-9]{2}(?:[0-9]{2})?|[0-9]{4})\s*-\s*[0-9]+",
    re.IGNORECASE,
)


def suggest_mothers(rows):
    """Match the maternal reference to an exact code or name in the same export."""
    identities_by_reference = defaultdict(set)
    for row in rows:
        for column in ("code", "name"):
            reference = row.get(column, "").strip().casefold()
            if reference:
                identities_by_reference[reference].add(row["id"])

    for row in rows:
        juvenile_code = row["juv_code"].strip()
        if not juvenile_code or row.get("mother_id", "").strip():
            continue
        match = JUVENILE_CODE.fullmatch(juvenile_code)
        reference = match["mother"].strip("_ ").strip() if match else ""
        matches = identities_by_reference[reference.casefold()]
        mother_id = ""
        if not reference:
            status = "unrecognized_code"
        elif not matches:
            status = "mother_not_found"
        elif len(matches) > 1:
            status = "ambiguous_mother"
        elif row["id"] in matches:
            status = "self_reference"
        else:
            status = "suggested"
            mother_id = next(iter(matches))
        yield {
            "id": row["id"],
            "source_juv_code": juvenile_code,
            "mother_reference": reference,
            "mother_id": mother_id,
            "status": status,
        }


def main():
    """Write a review CSV of suggested mother identities from the exported records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("export", type=Path, help="CSV export from the lynx workgroup")
    parser.add_argument("review", type=Path, help="New CSV to review before importing")
    args = parser.parse_args()

    with args.export.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not {"id", "name", "code", "juv_code"}.issubset(reader.fieldnames or []):
            parser.error("The export must contain id, name, code and juv_code.")
        rows = list(reader)

    with args.review.open("x", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=["id", "source_juv_code", "mother_reference", "mother_id", "status"])
        writer.writeheader()
        writer.writerows(suggest_mothers(rows))


if __name__ == "__main__":
    main()
