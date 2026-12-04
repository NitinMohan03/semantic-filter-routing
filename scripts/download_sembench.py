"""Download the pinned SemBench CSVs and print a per-filter summary.

    python scripts/download_sembench.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from semroute.data.sembench import DEFAULT_RAW_DIR, FILTERS, download, load_task  # noqa: E402


def main() -> int:
    download(DEFAULT_RAW_DIR)
    print(f"{'filter':<22}{'n':>6}{'pos':>6}{'sel':>8}  category    origin")
    for fid, spec in FILTERS.items():
        t = load_task(fid)
        pos = sum(r.label for r in t.records)
        print(f"{fid:<22}{len(t.records):>6}{pos:>6}{t.selectivity:>8.1%}  {spec.category:<11} {spec.origin}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
