"""Build a brief from SYNTHETIC fixtures to preview the output format.

The result is NOT a real market finding; it is marked data_origin=synthetic_fixture
and the Markdown carries a banner saying so. Output goes to runs/ (gitignored).

Usage:  python scripts/demo_synthetic_brief.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scout.analysis.market import analyse_market  # noqa: E402
from scout.brief_builder import BriefContext, build_brief  # noqa: E402
from scout.report.markdown import render_markdown  # noqa: E402
from tests.synthetic_fixtures import AS_OF, market_dataset  # noqa: E402


def main() -> None:
    postings = market_dataset()
    stats = analyse_market(postings, AS_OF)
    brief = build_brief(stats, postings, BriefContext(
        request="Data Analyst, Bengaluru (synthetic demo)", role="Data Analyst", location="Bengaluru",
        data_origin="synthetic_fixture", data_source="synthetic fixtures (tests/synthetic_fixtures.py)",
        generated_at=AS_OF, postings_fetched=len(postings),
    ))
    out = ROOT / "runs" / "synthetic_demo"
    out.mkdir(parents=True, exist_ok=True)
    (out / "brief.json").write_text(brief.model_dump_json(indent=2))
    (out / "brief.md").write_text(render_markdown(brief))
    print(f"Wrote {out / 'brief.json'} and {out / 'brief.md'}")


if __name__ == "__main__":
    main()
