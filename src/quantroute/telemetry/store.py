"""Append-only JSONL store for ProfileRecords.

The profiling log is the project's results: one JSON line per (prompt x lane) outcome. JSONL
is chosen for streaming appends and trivial inspection; a parquet export is provided for the
aggregation/plotting step and for anyone who wants columnar analytics.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator

from quantroute.contracts import ProfileRecord


class RecordStore:
    """Write ProfileRecords as JSON lines."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def open(self, *, truncate: bool = True) -> "RecordStore":
        self._fh = self.path.open("w" if truncate else "a", encoding="utf-8")
        return self

    def write(self, record: ProfileRecord) -> None:
        self._fh.write(record.model_dump_json() + "\n")

    def write_all(self, records: Iterable[ProfileRecord]) -> None:
        for r in records:
            self.write(r)

    def close(self) -> None:
        if getattr(self, "_fh", None) is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> "RecordStore":
        return self.open()

    def __exit__(self, *exc) -> None:
        self.close()


def read_records(path: str | Path) -> Iterator[ProfileRecord]:
    """Stream ProfileRecords back from a JSONL file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"No records file at {p}. Run the profiler first.")
    with p.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield ProfileRecord.model_validate_json(line)


def export_parquet(records_path: str | Path, parquet_path: str | Path) -> None:
    """Optional columnar export (needs pandas + pyarrow)."""
    import pandas as pd

    rows = [json.loads(r.model_dump_json()) for r in read_records(records_path)]
    pd.DataFrame(rows).to_parquet(parquet_path, index=False)
