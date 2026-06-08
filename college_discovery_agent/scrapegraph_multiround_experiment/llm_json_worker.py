from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from college_discovery_agent.discover_colleges import (  # noqa: E402
    clean_text,
    content_to_text,
    make_llm,
    parse_json_response,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="OpenAI-compatible LLM JSON worker.")
    parser.add_argument("--prompt-file", required=True)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def invoke_json(prompt: str) -> dict[str, Any]:
    llm = make_llm()
    response = llm.invoke(prompt)
    text = content_to_text(response.content)
    try:
        return parse_json_response(text)
    except Exception as original_exc:
        repair_prompt = f"""
下面的内容本应是 JSON，但格式不合法。请只输出修复后的严格 JSON，不要解释，不要 Markdown。

原始内容：
{text}
""".strip()
        try:
            repaired = llm.invoke(repair_prompt)
            return parse_json_response(content_to_text(repaired.content))
        except Exception:
            raise original_exc


def main() -> int:
    args = parse_args()
    prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    result = invoke_json(prompt)
    write_json(Path(args.output), {"result": result})
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        parsed = parse_args()
        write_json(Path(parsed.output), {"error": clean_text(exc)})
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
