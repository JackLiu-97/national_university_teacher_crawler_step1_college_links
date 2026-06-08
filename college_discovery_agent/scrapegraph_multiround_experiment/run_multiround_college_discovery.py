from __future__ import annotations

import argparse
import json
import os
import re
import signal
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, TypedDict
from urllib.parse import urlparse

from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from college_discovery_agent.discover_colleges import (  # noqa: E402
    COLLEGE_KEYWORDS,
    ENTRY_KEYWORDS,
    clean_text,
    float_or_zero,
    is_noisy_college_name,
    is_rejected_unit_name,
    is_static_url,
    make_llm,
    normalize_url,
    parse_json_response,
    rule_link_score,
    same_school_domain,
)


DEFAULT_SCHOOLS_FILE = Path(__file__).with_name("sample_schools.json")
DEFAULT_OUTPUT_DIR = Path(__file__).with_name("outputs")
TRAILING_PUNCTUATION = "，,。；;、）)]}"
GENERIC_COLLEGE_LABELS = {
    "学院",
    "学院部门",
    "学院设置",
    "学院系",
    "学院（系）",
    "学院(系)",
    "院系",
    "院系设置",
    "院系导航",
    "院部设置",
    "二级学院",
    "学院学科",
    "学院部所",
    "各学院",
    "各系",
    "系部",
    "教学单位",
    "教学科研单位",
    "机构设置",
    "组织机构",
}
NOISY_NAME_PATTERNS = [
    r"\d{4}",
    r"\d{1,2}/\d{1,2}",
    r"\d{1,2}\s*[-_]\s*\d{1,2}",
    r"[年月日]",
    r"新闻|通知|公告|动态|快讯|要闻|媒体",
    r"招生|就业|招聘|采购|招标|下载|登录",
    r"调研|走访|开展|发表|获批|立项|来访|访问|举办|召开|会议|讲座|报告",
    r"本科生|研究生|团队|成果|项目|论文|活动|学生|辅导员|师生",
    r"讲堂|启动|共建|党建|思政|进展|成功|比赛|获奖|代表团|赴|走进|频道",
    r"开幕|隆重|反响|二十大|音乐节",
    r"^创造学院$",
    r"系统|体系|机构|科研|实践|内网|登陆|登录|孔子学院",
    r"国际交流|港澳台|先锋|服务|专题|艺术节|党纪|学习教育|科学院|院士",
]
REJECT_NEXT_KEYWORDS = [
    "新闻",
    "通知",
    "公告",
    "动态",
    "快讯",
    "要闻",
    "媒体",
    "招生",
    "就业",
    "招聘",
    "采购",
    "招标",
    "下载",
    "登录",
    "邮箱",
    "电邮",
    "邮件",
    "OA",
    "VPN",
    "人事",
    "财务",
    "校友",
    "基金",
    "信息公开",
    "服务",
]
REJECT_NEXT_URL_PATTERNS = [
    r"/news/",
    r"/xw",
    r"/tz",
    r"/tzgg",
    r"/gg",
    r"/notice",
    r"/announcement",
    r"/admission",
    r"/zhaosheng",
    r"/zs",
    r"/job",
    r"/jy",
    r"/hr",
    r"/rsc",
    r"/mail",
    r"/email",
    r"/oa",
    r"/vpn",
    r"/login",
    r"/download",
    r"/page.htm$",
]


class DiscoveryState(TypedDict, total=False):
    school_name: str
    school_url: str
    current_url: str
    rounds: int
    visited: list[str]
    college_links: list[dict[str, str]]
    next_pages: list[dict[str, Any]]
    errors: list[dict[str, str]]
    finished: bool
    stop_reason: str
    last_page_title: str
    last_extract: dict[str, Any]
    judge: dict[str, Any]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Use ScrapeGraphAI + LangGraph to navigate university sites and output college links."
    )
    parser.add_argument("--schools-file", default=str(DEFAULT_SCHOOLS_FILE))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--limit-schools", type=int, default=0)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-rounds", type=int, default=5)
    parser.add_argument("--top-next-pages", type=int, default=5)
    parser.add_argument("--min-colleges-to-stop", type=int, default=5)
    parser.add_argument("--max-candidates", type=int, default=420)
    parser.add_argument("--max-body-chars", type=int, default=7000)
    parser.add_argument("--wait-ms", type=int, default=5000)
    parser.add_argument(
        "--collect-timeout",
        type=int,
        default=int(os.environ.get("COLLEGE_PAGE_COLLECT_TIMEOUT", "90")),
        help="Per-page Playwright collection timeout in seconds.",
    )
    parser.add_argument(
        "--llm-call-timeout",
        type=int,
        default=int(os.environ.get("LLM_CALL_TIMEOUT", "90")),
    )
    parser.add_argument(
        "--scrapegraph-timeout",
        type=int,
        default=int(os.environ.get("SCRAPEGRAPH_PAGE_TIMEOUT", "90")),
        help="Per-page SmartScraperGraph timeout in seconds before falling back to LangChain extraction.",
    )
    parser.add_argument("--show-browser", action="store_true")
    parser.add_argument(
        "--skip-existing-pass",
        action="store_true",
        help="Skip schools whose output JSON already exists and has at least --min-colleges-to-stop links.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run even if an output JSON already exists.",
    )
    parser.add_argument(
        "--no-scrapegraph",
        action="store_true",
        help="Disable SmartScraperGraph and use the LangChain page-analysis fallback only.",
    )
    return parser.parse_args()


def scrapegraph_prompt(school_name: str, school_url: str) -> str:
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


def langchain_extract_prompt(
    school_name: str,
    school_url: str,
    page: dict[str, Any],
    top_next_pages: int,
) -> str:
    candidates = sorted(
        page.get("candidates", []),
        key=lambda item: float_or_zero(item.get("rule_score")),
        reverse=True,
    )[:120]
    return f"""
你是高校官网导航与抽取 agent。请分析当前网页，帮助找到“{school_name}”的二级学院、学部、系、书院等院系单位官网链接。

要求：
1. college_homepages 只放当前 candidates 中真实的二级学院/学部/系/书院官网链接。
2. next_pages 放最多 {top_next_pages} 个最值得继续点击的入口页，优先“机构设置、组织机构、院系设置、学院部门、教学科研单位、Schools、Colleges、Departments、Academic Units”。
3. 排除新闻、招生、就业、图书馆、行政部门、专题页、下载、登录、实验室、中心、医院、科研管理机构。
4. URL 必须来自 candidates 或由 candidates 中 URL 规范化得到，不要编造。
5. 只输出严格 JSON。

返回结构：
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
当前 URL：{page.get("final_url", page.get("url", ""))}
页面标题：{page.get("title", "")}
页面正文：
{page.get("body_text", "")}

candidates:
{json.dumps(candidates, ensure_ascii=False, indent=2)}
""".strip()


def judge_prompt(
    school_name: str,
    school_url: str,
    current_url: str,
    college_links: list[dict[str, str]],
    next_pages: list[dict[str, Any]],
    min_colleges_to_stop: int,
) -> str:
    return f"""
你是高校官网导航流程的裁判。请判断当前是否已经找到可信的“{school_name}”二级学院/学部/系/书院官网链接列表；如果还不够，请从 next_pages 中选择下一轮最值得访问的 URL。

终止建议：
- 如果 college_links 至少有 {min_colleges_to_stop} 个，并且大多看起来是学院/学部/系/书院官网，可以 is_sufficient=true。
- 如果数量不足、明显混入行政/新闻/招生/图书馆/医院/中心/实验室等噪声，或者当前页不像院系列表页，请继续。
- next_url 必须来自 next_pages，不要编造。

只输出严格 JSON：
{{
  "is_sufficient": false,
  "confidence": 0.0,
  "reason": "",
  "next_url": "",
  "next_reason": ""
}}

学校官网：{school_url}
当前 URL：{current_url}
college_links:
{json.dumps(college_links, ensure_ascii=False, indent=2)}

next_pages:
{json.dumps(next_pages, ensure_ascii=False, indent=2)}
""".strip()


def invoke_with_timeout(func: Any, timeout_seconds: int) -> Any:
    if timeout_seconds <= 0:
        return func()

    def handle_timeout(signum: int, frame: Any) -> None:
        raise TimeoutError(f"operation exceeded {timeout_seconds} seconds")

    previous_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, handle_timeout)
    signal.setitimer(signal.ITIMER_REAL, timeout_seconds)
    try:
        return func()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


def run_worker_command(command: list[str], timeout_seconds: int) -> tuple[int, str, str]:
    process = subprocess.Popen(
        command,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        stdout, stderr = process.communicate(timeout=timeout_seconds)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            stdout, stderr = process.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = process.communicate()
        raise TimeoutError(f"worker exceeded {timeout_seconds} seconds: {' '.join(command[:3])}\n{stderr[-1000:]}")
    return process.returncode, stdout or "", stderr or ""


def run_llm_json(prompt: str, args: argparse.Namespace) -> dict[str, Any]:
    worker = Path(__file__).with_name("llm_json_worker.py")
    prompt_path = None
    output_path = None
    try:
        with NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as prompt_file:
            prompt_path = Path(prompt_file.name)
            prompt_file.write(prompt)
        with NamedTemporaryFile("w", suffix=".json", delete=False) as output_file:
            output_path = Path(output_file.name)
        returncode, stdout, stderr = run_worker_command(
            [
                sys.executable,
                str(worker),
                "--prompt-file",
                str(prompt_path),
                "--output",
                str(output_path),
            ],
            args.llm_call_timeout + 10,
        )
        if output_path.exists() and output_path.stat().st_size:
            payload = json.loads(output_path.read_text(encoding="utf-8"))
        else:
            payload = {}
        if returncode != 0:
            raise RuntimeError(payload.get("error") or clean_text(stderr or stdout) or f"llm worker exited with {returncode}")
        return payload.get("result", payload)
    finally:
        for path in [prompt_path, output_path]:
            if path and path.exists():
                try:
                    path.unlink()
                except OSError:
                    pass


def run_collect_page(source_url: str, school_url: str, args: argparse.Namespace) -> dict[str, Any]:
    worker = Path(__file__).with_name("collect_page_worker.py")
    tmp_path = None
    try:
        with NamedTemporaryFile("w", suffix=".json", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        returncode, stdout, stderr = run_worker_command(
            [
                sys.executable,
                str(worker),
                "--source-url",
                source_url,
                "--school-url",
                school_url,
                "--wait-ms",
                str(args.wait_ms),
                "--max-candidates",
                str(args.max_candidates),
                "--max-body-chars",
                str(args.max_body_chars),
                "--output",
                str(tmp_path),
            ],
            args.collect_timeout + 10,
        )
        if tmp_path.exists() and tmp_path.stat().st_size:
            payload = json.loads(tmp_path.read_text(encoding="utf-8"))
        else:
            payload = {}
        if returncode != 0:
            raise RuntimeError(payload.get("error") or clean_text(stderr or stdout) or f"collect worker exited with {returncode}")
        return payload["page"]
    finally:
        if tmp_path and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def run_scrapegraph_page(llm: ChatOpenAI, school_name: str, school_url: str, source_url: str, args: argparse.Namespace) -> dict[str, Any]:
    if args.no_scrapegraph:
        raise RuntimeError("ScrapeGraphAI disabled by --no-scrapegraph")
    worker = Path(__file__).with_name("scrapegraph_page_worker.py")
    tmp_path = None
    try:
        with NamedTemporaryFile("w", suffix=".json", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        returncode, stdout, stderr = run_worker_command(
            [
                sys.executable,
                str(worker),
                "--source-url",
                source_url,
                "--school-name",
                school_name,
                "--school-url",
                school_url,
                "--timeout",
                str(args.scrapegraph_timeout),
                "--output",
                str(tmp_path),
            ],
            args.scrapegraph_timeout + 15,
        )
        if tmp_path.exists() and tmp_path.stat().st_size:
            payload = json.loads(tmp_path.read_text(encoding="utf-8"))
        else:
            payload = {}
        if returncode != 0:
            error = payload.get("error") or clean_text(stderr or stdout)
            raise RuntimeError(error or f"scrapegraph worker exited with {returncode}")
        return payload.get("result", payload)
    finally:
        if tmp_path and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def as_json_object(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, str):
        try:
            return parse_json_response(value)
        except Exception:
            return {"raw_text": value}
    return {"raw": value}


def list_from_key(payload: dict[str, Any], keys: list[str]) -> list[Any]:
    for key in keys:
        value = payload.get(key)
        if isinstance(value, list):
            return value
    return []


def walk_values(value: Any) -> list[Any]:
    values = [value]
    if isinstance(value, dict):
        for child in value.values():
            values.extend(walk_values(child))
    elif isinstance(value, list):
        for child in value:
            values.extend(walk_values(child))
    return values


def get_url(item: dict[str, Any]) -> str:
    return clean_text(
        item.get("url")
        or item.get("homepage_url")
        or item.get("college_url")
        or item.get("link")
        or item.get("href")
        or item.get("官网")
        or ""
    ).rstrip(TRAILING_PUNCTUATION)


def get_college_name(item: dict[str, Any]) -> str:
    name = clean_text(
        item.get("college_name")
        or item.get("name")
        or item.get("title")
        or item.get("text")
        or item.get("学院")
        or ""
    )
    name = re.sub(r"^[^\w\u4e00-\u9fa5]+", "", name)
    if len(name) > 32 and any(re.search(pattern, name, flags=re.IGNORECASE) for pattern in NOISY_NAME_PATTERNS):
        return name
    if len(name) <= 24 and (
        "学院" in name
        or "学部" in name
        or "书院" in name
        or re.search(r"系$", name)
        or re.search(r"\b(School|College|Faculty|Department)\b", name, flags=re.IGNORECASE)
    ):
        return name

    context = clean_text(item.get("context") or item.get("parent_text") or "")
    if context:
        first_token = re.sub(r"^[^\w\u4e00-\u9fa5]+", "", context.split(" ", 1)[0])
        if len(first_token) <= 24 and (
            "学院" in first_token
            or "学部" in first_token
            or "书院" in first_token
            or re.search(r"系$", first_token)
        ):
            return first_token

    if len(name) > 32:
        match = re.match(
            r"(.{2,24}?(?:学院|学部|书院|系))(?=是|于|成立|组建|下设|历史|培养|设有|，|。|\s|$)",
            name,
        )
        if match:
            return match.group(1)
    return name


def get_page_name(item: dict[str, Any]) -> str:
    return clean_text(item.get("page_name") or item.get("name") or item.get("title") or item.get("text") or "")


def dedupe_links(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    deduped: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    seen_names: set[str] = set()
    for row in rows:
        name = clean_text(row.get("college_name", ""))
        url = clean_text(row.get("url", ""))
        if not name or not url:
            continue
        key_url = re.sub(r"/+$", "", url)
        key_name = re.sub(r"\s+", "", name).lower()
        if key_url in seen_urls or key_name in seen_names:
            continue
        seen_urls.add(key_url)
        seen_names.add(key_name)
        deduped.append({"college_name": name, "url": url})
    return deduped


def is_valid_college_link(name: str, url: str, school_url: str, school_name: str = "") -> bool:
    if not name or not url:
        return False
    compact = re.sub(r"\s+", "", name).lower()
    if compact in {re.sub(r"\s+", "", item).lower() for item in GENERIC_COLLEGE_LABELS}:
        return False
    if school_name and compact == re.sub(r"\s+", "", school_name).lower():
        return False
    if any(re.search(pattern, name, flags=re.IGNORECASE) for pattern in NOISY_NAME_PATTERNS):
        return False
    if not same_school_domain(school_url, url) or is_static_url(url):
        return False
    if len(name) > 32:
        return False
    has_unit_word = (
        "学院" in name
        or "学部" in name
        or "书院" in name
        or bool(re.search(r"系$", name))
        or bool(re.search(r"\b(School|College|Faculty|Department)\b", name, flags=re.IGNORECASE))
    )
    if not has_unit_word:
        return False
    if is_noisy_college_name(name) or is_rejected_unit_name(name):
        return False
    path = urlparse(url).path.lower()
    host = urlparse(url).hostname or ""
    if "zhuanti" in host.lower() or "zhuanti" in path:
        return False
    if path.endswith("/page.htm") and not re.search(r"xy|xueyuan|school|college|dept|department", url, re.I):
        return False
    return True


def is_valid_next_page(page_name: str, url: str, school_url: str) -> bool:
    if not url or not same_school_domain(school_url, url) or is_static_url(url):
        return False
    label = f"{page_name} {url}".lower()
    if any(keyword.lower() in label for keyword in REJECT_NEXT_KEYWORDS):
        return False
    path = urlparse(url).path.lower()
    if any(re.search(pattern, path, flags=re.IGNORECASE) for pattern in REJECT_NEXT_URL_PATTERNS):
        if not re.search(r"yuanxi|xueyuan|xy|jgsz|zzjg|jxky|school|college|department|academic", label, re.I):
            return False
    return True


def prune_links_with_llm(
    llm: ChatOpenAI,
    school_name: str,
    school_url: str,
    links: list[dict[str, str]],
    args: argparse.Namespace,
) -> list[dict[str, str]]:
    rule_filtered = [
        item
        for item in dedupe_links(links)
        if is_valid_college_link(item["college_name"], item["url"], school_url, school_name)
    ]
    if not rule_filtered:
        return []
    prompt = f"""
请从下面候选链接中只保留“{school_name}”真实的二级学院、学部、系、书院等院系单位官网链接。

必须删除：
- 新闻、通知、公告、招生、就业、活动、论文、调研、会议等文章页
- “学院部门/院系设置/机构设置”等入口页
- 行政部门、图书馆、医院、实验室、中心、研究院、基金会、专题页
- 不属于该校官网域名体系的链接

只输出严格 JSON：
{{"college_links":[{{"college_name":"","url":""}}]}}

学校官网：{school_url}
候选：
{json.dumps(rule_filtered, ensure_ascii=False, indent=2)}
""".strip()
    try:
        payload = run_llm_json(prompt, args)
    except Exception:
        return rule_filtered
    cleaned = []
    for item in payload.get("college_links", []):
        if not isinstance(item, dict):
            continue
        name = get_college_name(item)
        url = normalize_url(school_url, get_url(item))
        if is_valid_college_link(name, url, school_url, school_name):
            cleaned.append({"college_name": name, "url": url})
    cleaned = dedupe_links(cleaned)
    if len(cleaned) >= args.min_colleges_to_stop:
        return cleaned
    if len(rule_filtered) >= args.min_colleges_to_stop:
        return rule_filtered
    return cleaned or rule_filtered


def normalize_extraction(
    payload: Any,
    page: dict[str, Any],
    school_url: str,
    args: argparse.Namespace,
    school_name: str = "",
) -> dict[str, Any]:
    data = as_json_object(payload)
    current_url = page.get("final_url") or page.get("url") or school_url
    college_sources = list_from_key(data, ["college_homepages", "colleges", "college_links"])
    next_sources = list_from_key(data, ["next_pages", "next_links", "recommended_links"])

    if not college_sources:
        college_sources = [
            item for item in walk_values(data) if isinstance(item, dict) and get_college_name(item) and get_url(item)
        ]

    colleges: list[dict[str, str]] = []
    for item in college_sources:
        if not isinstance(item, dict):
            continue
        name = get_college_name(item)
        url = normalize_url(current_url, get_url(item))
        if is_valid_college_link(name, url, school_url, school_name):
            colleges.append({"college_name": name, "url": url})

    for candidate in page.get("candidates", []):
        name = get_college_name(candidate)
        url = normalize_url(current_url, candidate.get("url", ""))
        if is_valid_college_link(name, url, school_url, school_name):
            colleges.append({"college_name": name, "url": url})

    next_pages: list[dict[str, Any]] = []
    for item in next_sources:
        if not isinstance(item, dict):
            continue
        page_name = get_page_name(item)
        url = normalize_url(current_url, get_url(item))
        if not is_valid_next_page(page_name, url, school_url):
            continue
        priority = float_or_zero(item.get("priority") or item.get("confidence")) or rule_link_score(page_name, url, item.get("reason", ""))
        next_pages.append(
            {
                "page_name": page_name or url,
                "url": url,
                "priority": max(0.0, min(1.0, priority)),
                "reason": clean_text(item.get("reason") or item.get("evidence") or "ScrapeGraphAI/LLM 推荐"),
            }
        )

    for candidate in page.get("candidates", []):
        text = clean_text(candidate.get("text", ""))
        url = normalize_url(current_url, candidate.get("url", ""))
        if not is_valid_next_page(text, url, school_url):
            continue
        score = rule_link_score(text, url, candidate.get("context", ""))
        if score >= 0.18 or any(word.lower() in f"{text} {url}".lower() for word in ENTRY_KEYWORDS):
            next_pages.append(
                {
                    "page_name": text or url,
                    "url": url,
                    "priority": min(0.85, max(score, 0.2)),
                    "reason": "规则补充：入口关键词命中",
                }
            )

    next_pages = dedupe_next_pages(next_pages, args.top_next_pages)
    return {
        "page_type": clean_text(data.get("page_type", "")),
        "contains_college_list": bool(data.get("contains_college_list")),
        "college_homepages": dedupe_links(colleges),
        "next_pages": next_pages,
        "raw": data,
    }


def dedupe_next_pages(rows: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in sorted(rows, key=lambda item: float_or_zero(item.get("priority")), reverse=True):
        url = clean_text(row.get("url", ""))
        key = re.sub(r"/+$", "", url)
        if not url or key in seen:
            continue
        seen.add(key)
        deduped.append(row)
        if len(deduped) >= limit:
            break
    return deduped


def choose_local_next(next_pages: list[dict[str, Any]], visited: list[str], school_url: str = "") -> str:
    visited_keys = {re.sub(r"/+$", "", item) for item in visited}
    for row in sorted(next_pages, key=lambda item: float_or_zero(item.get("priority")), reverse=True):
        url = clean_text(row.get("url", ""))
        if school_url and not is_valid_next_page(clean_text(row.get("page_name", "")), url, school_url):
            continue
        if url and re.sub(r"/+$", "", url) not in visited_keys:
            return url
    return ""


def slug_for_school(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-\u4e00-\u9fa5]+", "_", name).strip("_")


def load_schools(args: argparse.Namespace) -> list[dict[str, Any]]:
    rows = json.loads(Path(args.schools_file).read_text(encoding="utf-8"))
    for original_index, row in enumerate(rows, start=1):
        if isinstance(row, dict):
            row["_catalog_index"] = original_index
    if args.start_index:
        rows = rows[args.start_index :]
    if args.limit_schools:
        rows = rows[: args.limit_schools]
    return rows


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def read_existing_links(path: Path, school_url: str = "", school_name: str = "") -> list[dict[str, str]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if not isinstance(payload, list):
        return []
    rows = []
    for item in payload:
        if isinstance(item, dict) and set(item) == {"college_name", "url"} and item.get("college_name") and item.get("url"):
            name = get_college_name(item)
            url = clean_text(item["url"])
            if school_url and not is_valid_college_link(name, url, school_url, school_name):
                continue
            rows.append({"college_name": name, "url": url})
    return rows


def write_incremental_summary(output_dir: Path, args: argparse.Namespace, summaries: list[dict[str, Any]]) -> None:
    failures = [
        item
        for item in summaries
        if item.get("status") == "fail" or int(item.get("college_link_count") or 0) == 0
    ]
    write_json(
        output_dir / "run_summary.json",
        {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "schools_file": str(args.schools_file),
            "school_count": len(summaries),
            "pass_count": sum(1 for item in summaries if item.get("status") == "pass"),
            "fail_count": len(failures),
            "skipped_count": sum(1 for item in summaries if item.get("skipped_existing_pass")),
            "schools": summaries,
        },
    )
    write_json(
        output_dir / "failures.json",
        {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "failure_count": len(failures),
            "failures": failures,
        },
    )


def build_discovery_graph(llm: ChatOpenAI, args: argparse.Namespace) -> Any:
    def scrape_current_page(state: DiscoveryState) -> DiscoveryState:
        school_name = state["school_name"]
        school_url = state["school_url"]
        current_url = state["current_url"]
        errors = list(state.get("errors", []))
        print(f"    [round {state.get('rounds', 0) + 1}/{args.max_rounds}] {current_url}", flush=True)
        try:
            page = run_collect_page(current_url, school_url, args)
        except Exception as exc:
            errors.append({"stage": "collect_page", "url": current_url, "error": clean_text(exc)})
            return {
                **state,
                "errors": errors,
                "finished": True,
                "stop_reason": "collect_page_failed",
            }

        extraction = normalize_extraction({}, page, school_url, args, school_name)
        if len(extraction["college_homepages"]) < args.min_colleges_to_stop:
            extraction_payload: Any
            try:
                extraction_payload = run_scrapegraph_page(llm, school_name, school_url, page["final_url"], args)
            except Exception as exc:
                errors.append({"stage": "scrapegraph", "url": page["final_url"], "error": clean_text(exc)})
                try:
                    extraction_payload = run_llm_json(
                        langchain_extract_prompt(school_name, school_url, page, args.top_next_pages),
                        args,
                    )
                except Exception as fallback_exc:
                    errors.append({"stage": "langchain_extract", "url": page["final_url"], "error": clean_text(fallback_exc)})
                    extraction_payload = {}
            extraction = normalize_extraction(extraction_payload, page, school_url, args, school_name)
        college_links = dedupe_links(list(state.get("college_links", [])) + extraction["college_homepages"])
        visited = list(state.get("visited", []))
        if page["final_url"] not in visited:
            visited.append(page["final_url"])
        return {
            **state,
            "rounds": state.get("rounds", 0) + 1,
            "visited": visited,
            "college_links": college_links,
            "next_pages": extraction["next_pages"],
            "last_page_title": page.get("title", ""),
            "last_extract": extraction,
            "errors": errors,
        }

    def judge_and_route(state: DiscoveryState) -> DiscoveryState:
        college_links = list(state.get("college_links", []))
        next_pages = list(state.get("next_pages", []))
        visited = list(state.get("visited", []))
        errors = list(state.get("errors", []))
        if state.get("rounds", 0) >= args.max_rounds:
            return {**state, "finished": True, "stop_reason": "max_rounds_reached"}
        if not next_pages and len(college_links) < args.min_colleges_to_stop:
            return {**state, "finished": True, "stop_reason": "no_next_pages"}

        try:
            judge = run_llm_json(
                judge_prompt(
                    state["school_name"],
                    state["school_url"],
                    state["current_url"],
                    college_links,
                    next_pages,
                    args.min_colleges_to_stop,
                ),
                args,
            )
        except Exception as exc:
            errors.append({"stage": "judge", "url": state["current_url"], "error": clean_text(exc)})
            judge = {
                "is_sufficient": len(college_links) >= args.min_colleges_to_stop,
                "reason": "local fallback judge",
                "next_url": choose_local_next(next_pages, visited, state["school_url"]),
            }

        if bool(judge.get("is_sufficient")) and len(college_links) >= args.min_colleges_to_stop:
            return {
                **state,
                "judge": judge,
                "errors": errors,
                "finished": True,
                "stop_reason": clean_text(judge.get("reason", "judge_sufficient")) or "judge_sufficient",
            }

        next_url = normalize_url(state["school_url"], clean_text(judge.get("next_url", "")))
        valid_next_urls = {clean_text(item.get("url", "")) for item in next_pages}
        if not next_url or next_url not in valid_next_urls or next_url in visited:
            next_url = choose_local_next(next_pages, visited, state["school_url"])
        if not next_url:
            return {
                **state,
                "judge": judge,
                "errors": errors,
                "finished": True,
                "stop_reason": "no_unvisited_next_page",
            }
        return {
            **state,
            "judge": judge,
            "errors": errors,
            "current_url": next_url,
            "finished": False,
            "stop_reason": "",
        }

    def should_continue(state: DiscoveryState) -> str:
        return END if state.get("finished") else "scrape_current_page"

    workflow = StateGraph(DiscoveryState)
    workflow.add_node("scrape_current_page", scrape_current_page)
    workflow.add_node("judge_and_route", judge_and_route)
    workflow.set_entry_point("scrape_current_page")
    workflow.add_edge("scrape_current_page", "judge_and_route")
    workflow.add_conditional_edges("judge_and_route", should_continue)
    return workflow.compile()


def run_school(llm: ChatOpenAI, school: dict[str, str], args: argparse.Namespace) -> dict[str, Any]:
    graph = build_discovery_graph(llm, args)
    initial_state: DiscoveryState = {
        "school_name": school["school_name"],
        "school_url": school["school_url"],
        "current_url": school["school_url"],
        "rounds": 0,
        "visited": [],
        "college_links": [],
        "next_pages": [],
        "errors": [],
        "finished": False,
        "stop_reason": "",
    }
    result = graph.invoke(initial_state, {"recursion_limit": args.max_rounds * 3 + 10})
    result["college_links"] = prune_links_with_llm(
        llm,
        school["school_name"],
        school["school_url"],
        result.get("college_links", []),
        args,
    )
    return result


def main() -> int:
    args = parse_args()
    schools = load_schools(args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    llm = make_llm()
    summaries: list[dict[str, Any]] = []

    for index, school in enumerate(schools, start=1):
        school_path = output_dir / f"{slug_for_school(school['school_name'])}.json"
        catalog_index = school.get("_catalog_index", index)
        print(
            f"[school {index}/{len(schools)} catalog={catalog_index}] {school['school_name']} {school['school_url']}",
            flush=True,
        )
        started_at = datetime.now().isoformat(timespec="seconds")
        if args.skip_existing_pass and not args.overwrite and school_path.exists():
            links = read_existing_links(school_path, school["school_url"], school["school_name"])
            if len(links) >= args.min_colleges_to_stop:
                write_json(school_path, links)
                summary = {
                    "school_name": school["school_name"],
                    "school_url": school["school_url"],
                    "catalog_index": catalog_index,
                    "output_file": str(school_path),
                    "college_link_count": len(links),
                    "rounds": 0,
                    "visited": [],
                    "stop_reason": "skipped_existing_pass",
                    "error_count": 0,
                    "status": "pass",
                    "skipped_existing_pass": True,
                    "started_at": started_at,
                    "finished_at": datetime.now().isoformat(timespec="seconds"),
                }
                summaries.append(summary)
                write_incremental_summary(output_dir, args, summaries)
                print(f"    skipped existing pass links={len(links)}", flush=True)
                continue

        errors: list[dict[str, str]] = []
        try:
            result = run_school(llm, school, args)
            links = result.get("college_links", [])
            errors = result.get("errors", [])
            status = "pass" if len(links) >= args.min_colleges_to_stop else "fail"
            stop_reason = result.get("stop_reason", "")
            rounds = result.get("rounds", 0)
            visited = result.get("visited", [])
        except Exception as exc:
            links = []
            errors = [{"stage": "run_school", "url": school["school_url"], "error": clean_text(exc)}]
            status = "fail"
            stop_reason = "run_school_exception"
            rounds = 0
            visited = []
        write_json(school_path, links)
        summaries.append(
            {
                "school_name": school["school_name"],
                "school_url": school["school_url"],
                "catalog_index": catalog_index,
                "output_file": str(school_path),
                "college_link_count": len(links),
                "rounds": rounds,
                "visited": visited,
                "stop_reason": stop_reason,
                "error_count": len(errors),
                "errors": errors[:8],
                "status": status,
                "skipped_existing_pass": False,
                "started_at": started_at,
                "finished_at": datetime.now().isoformat(timespec="seconds"),
            }
        )
        write_incremental_summary(output_dir, args, summaries)
        print(
            f"    wrote={school_path} links={len(links)} rounds={rounds} status={status} stop={stop_reason}",
            flush=True,
        )
    return 0 if all(item.get("status") == "pass" for item in summaries) else 1


if __name__ == "__main__":
    raise SystemExit(main())
