"""Convert the SIGNOR interaction table to the project's ``from,to`` edge list.

The supplied ``Signor.csv`` has columns ``source``, ``mor``, and ``target``.
In this file, ``source`` and ``mor`` contain the endpoint gene names, while
``target`` contains the interaction type (for example, ``activation`` or
``inhibition``). The interaction type is omitted from the output because the
current network loader accepts an unweighted edge list.

Run from the repository root with::

    python mln/convert_signor.py

This writes ``mln/data/networks/Signor_from_to.csv`` and leaves the original
file unchanged. Optional positional arguments can override the input and
output paths.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


DEFAULT_INPUT = Path(__file__).parent / "data/networks/Signor.csv"
DEFAULT_OUTPUT = Path(__file__).parent / "data/networks/Signor_from_to.csv"


def convert_signor(input_path: Path, output_path: Path) -> None:
    """Write SIGNOR source/target-gene endpoints as ``from,to`` columns."""
    with input_path.open("r", newline="", encoding="utf-8-sig") as source_file:
        reader = csv.DictReader(source_file)
        required = {"source", "mor"}
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            found = reader.fieldnames or []
            raise ValueError(
                f"Expected columns {sorted(required)} in {input_path}; "
                f"found {found}."
            )
        rows = [
            (row["source"].strip(), row["mor"].strip())
            for row in reader
            if row.get("source") and row.get("mor")
            and row["source"].strip() and row["mor"].strip()
        ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(["from", "to"])
        writer.writerows(rows)
    print(f"Wrote {len(rows)} edges to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", nargs="?", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("output", nargs="?", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    convert_signor(args.input, args.output)


if __name__ == "__main__":
    main()
