"""Test all input rows with the distributed MAJIQ parser."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from braid.adapters.parsers import parse_majiq

if __name__ == "__main__":
    for study in ["GSE59335", "GSE54651", "SRS354082"]:
        p = Path(sys.argv[1]) / study / "majiq/deltapsi.tsv"
        result = parse_majiq(p, return_summary=True)
        print(study, result.summary, flush=True)
        assert result.summary.parsed == len({x.event_id for x in result.events})
        del result
