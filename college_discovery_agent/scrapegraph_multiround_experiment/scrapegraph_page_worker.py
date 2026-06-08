from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from scrapegraphai.graphs import SmartScraperGraph

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from college_discovery_agent.discover_colleges import clean_text, make_llm  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Single-page ScrapeGraphAI worker for college discovery.")
    parser.add_argument("--source-url", required=True)
    parser.add_argument("--school-name", required=True)
    parser.add_argument("--school-url", required=True)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def build_prompt(school_name: str, school_url: str) -> str:
    return f"""
你是高校官网导航与抽取 agent。当前任务是在“{school_name}”官网中寻找二级学院、学部、系、书院等院系单位官网链接。

请只基于当前网页内容和当前网页里的链接作答。不要编造 URL。

你需要同时返回两类结果：
1. college_homepages：当前网页上已经出现的真实二级学院/学部/系/书院官网链接。
2. next_pages：如果当前页还不是完整院系列表页，请返回 5 个以内最值得继续点击的校内链接，这些链接最可能包含二级学院列表，例如“机构设置、组织机构、院系设置、学院部门、教学科研单位、Schools、Colleges、Departments、Academic Units”。

排除：新闻、通知、招生、就业、图书馆、行政处室、党政机关、研究生院/教务处/人事处、科学技术研究院、社会科学研究院、技术转化机构、实验室、中心、医院、校友会、基金会、专题页、下载、登录。

只返回严格 JSON，不要 Markdown：
{{
  "page_type": "school_home | organization_index | academic_unit_index | college_index | college_home | irrelevant",
  "contains_college_list": false,
  "college_homepages": [
    {{"college_name": "", "url": "", "confidence": 0.0, "evidence": ""}}
  ],
  "next_pages": [
    {{"page_name": "", "url": "", "priority": 0.0, "reason": ""}}
  ]
}}

学校官网：{school_url}
""".strip()


def main() -> int:
    args = parse_args()
    llm = make_llm()
    graph = SmartScraperGraph(
        prompt=build_prompt(args.school_name, args.school_url),
        source=args.source_url,
        config={
            "llm": {
                "model_instance": llm,
                "model_tokens": int(os.environ.get("LLM_MODEL_TOKENS", "8192")),
            },
            "headless": True,
            "verbose": False,
            "timeout": args.timeout,
        },
    )
    result = graph.run()
    write_json(Path(args.output), {"source_url": args.source_url, "result": result})
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        parsed = parse_args()
        write_json(Path(parsed.output), {"source_url": parsed.source_url, "error": clean_text(exc)})
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
