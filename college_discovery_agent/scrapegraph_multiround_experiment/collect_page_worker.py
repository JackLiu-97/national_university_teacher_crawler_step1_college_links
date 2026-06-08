from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from college_discovery_agent.discover_colleges import clean_text, collect_page  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect one rendered page for multiround college discovery.")
    parser.add_argument("--source-url", required=True)
    parser.add_argument("--school-url", required=True)
    parser.add_argument("--wait-ms", type=int, default=5000)
    parser.add_argument("--max-candidates", type=int, default=420)
    parser.add_argument("--max-body-chars", type=int, default=7000)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> int:
    args = parse_args()
    collect_args = SimpleNamespace(
        wait_ms=args.wait_ms,
        max_candidates=args.max_candidates,
        max_body_chars=args.max_body_chars,
    )
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            headless=True,
            args=["--disable-blink-features=AutomationControlled"],
        )
        try:
            page = collect_page(browser, args.source_url, collect_args, args.school_url)
        finally:
            browser.close()
    write_json(Path(args.output), {"source_url": args.source_url, "page": page})
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        parsed = parse_args()
        write_json(Path(parsed.output), {"source_url": parsed.source_url, "error": clean_text(exc)})
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
