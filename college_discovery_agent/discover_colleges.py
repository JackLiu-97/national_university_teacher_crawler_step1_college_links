from __future__ import annotations

import argparse
import heapq
import html
import ssl
import json
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from html.parser import HTMLParser
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any
from urllib.parse import urljoin, urlparse
from urllib.request import Request, urlopen

from langchain_openai import ChatOpenAI
from playwright.sync_api import TimeoutError as PlaywrightTimeoutError
from playwright.sync_api import sync_playwright

try:
    from scrapegraphai.graphs import SmartScraperGraph
except Exception:  # pragma: no cover - optional runtime path
    SmartScraperGraph = None


DEFAULT_SCHOOLS_FILE = "college_discovery_agent/schools.json"
DEFAULT_OUTPUT_DIR = "college_discovery_agent/outputs"
TRAILING_URL_PUNCTUATION = "，,。；;、）)]}"
STATIC_EXTENSIONS = {
    ".css",
    ".js",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".svg",
    ".ico",
    ".webp",
    ".pdf",
    ".doc",
    ".docx",
    ".xls",
    ".xlsx",
    ".ppt",
    ".pptx",
    ".zip",
    ".rar",
    ".mp4",
    ".mp3",
}
ENTRY_KEYWORDS = [
    "学院",
    "院系",
    "学部",
    "机构",
    "机构设置",
    "组织机构",
    "学校机构",
    "教学科研",
    "教学单位",
    "教学机构",
    "学院部门",
    "院部",
    "单位",
    "部门院系",
    "Schools",
    "Colleges",
    "Departments",
    "Academic",
    "Faculties",
]
COLLEGE_KEYWORDS = [
    "学院",
    "学部",
    "系",
    "书院",
    "School",
    "College",
    "Faculty",
    "Department",
]
RESEARCH_UNIT_KEYWORDS = ["研究院", "研究所", "Institute"]
REJECT_UNIT_KEYWORDS = [
    "科学技术研究院",
    "社会科学研究院",
    "技术转化",
    "技术转移",
    "推广中心",
    "附属医院",
    "医院",
    "实验室",
    "研究中心",
    "协同创新中心",
    "图书馆",
    "博物馆",
    "档案馆",
    "出版社",
    "基金会",
]
NOISE_KEYWORDS = [
    "新闻",
    "通知",
    "公告",
    "招生",
    "就业",
    "校友",
    "图书馆",
    "基金",
    "采购",
    "招标",
    "下载",
    "登录",
    "邮箱",
    "OA",
    "党建",
    "学生",
    "专题",
    "首页",
    "办公室",
    "事务室",
    "协调",
    "挂靠",
    "English",
    "EN",
]


@dataclass(order=True)
class QueueItem:
    priority: float
    order: int
    url: str = field(compare=False)
    depth: int = field(compare=False)
    path: list[str] = field(compare=False, default_factory=list)
    reason: str = field(compare=False, default="")


class StaticPageParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title_parts: list[str] = []
        self.body_parts: list[str] = []
        self.anchors: list[dict[str, Any]] = []
        self._tag_stack: list[str] = []
        self._in_title = False
        self._skip_depth = 0
        self._current_anchor: dict[str, Any] | None = None

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        self._tag_stack.append(tag)
        if tag in {"script", "style", "noscript"}:
            self._skip_depth += 1
        if tag == "title":
            self._in_title = True
        if tag == "a":
            attr_map = {key.lower(): value or "" for key, value in attrs}
            self._current_anchor = {
                "dom_index": len(self.anchors),
                "text_parts": [],
                "title": attr_map.get("title", ""),
                "href": attr_map.get("href", ""),
                "raw_href": attr_map.get("href", ""),
                "data_href": attr_map.get("data-href", "") or attr_map.get("data-url", ""),
                "onclick": attr_map.get("onclick", ""),
            }

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "a" and self._current_anchor is not None:
            text = clean_text(" ".join(self._current_anchor.pop("text_parts", [])))
            self.anchors.append(
                {
                    **self._current_anchor,
                    "text": text,
                    "parent_text": text,
                }
            )
            self._current_anchor = None
        if tag == "title":
            self._in_title = False
        if tag in {"script", "style", "noscript"} and self._skip_depth:
            self._skip_depth -= 1
        for index in range(len(self._tag_stack) - 1, -1, -1):
            if self._tag_stack[index] == tag:
                del self._tag_stack[index:]
                break

    def handle_data(self, data: str) -> None:
        text = clean_text(html.unescape(data))
        if not text:
            return
        if self._in_title:
            self.title_parts.append(text)
            return
        if self._skip_depth:
            return
        if "body" in self._tag_stack:
            self.body_parts.append(text)
        if self._current_anchor is not None:
            self._current_anchor["text_parts"].append(text)

    @property
    def title(self) -> str:
        return clean_text(" ".join(self.title_parts))

    @property
    def body_text(self) -> str:
        return clean_text(" ".join(self.body_parts))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Discover university college/school homepages with Playwright + LLM graph search."
    )
    parser.add_argument("--schools-file", default=DEFAULT_SCHOOLS_FILE)
    parser.add_argument("--school-name")
    parser.add_argument("--school-url")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--limit-schools", type=int, default=0)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--max-pages-per-school", type=int, default=40)
    parser.add_argument("--max-depth", type=int, default=5)
    parser.add_argument("--max-candidates", type=int, default=260)
    parser.add_argument("--max-body-chars", type=int, default=7000)
    parser.add_argument("--top-next-links", type=int, default=8)
    parser.add_argument("--max-verify", type=int, default=80)
    parser.add_argument("--wait-ms", type=int, default=7000)
    parser.add_argument(
        "--llm-call-timeout",
        type=int,
        default=int(os.environ.get("LLM_CALL_TIMEOUT", "75")),
        help="Hard timeout in seconds for a single LLM call. Use 0 to disable.",
    )
    parser.add_argument("--min-next-score", type=float, default=0.35)
    parser.add_argument("--min-college-confidence", type=float, default=0.55)
    parser.add_argument("--show-browser", action="store_true")
    parser.add_argument("--skip-verify", action="store_true")
    parser.add_argument(
        "--include-research-institutes",
        action="store_true",
        help="Also keep research institutes. By default the target is college/school/faculty/department homepages.",
    )
    parser.add_argument(
        "--use-scrapegraph-final",
        action="store_true",
        help="Run ScrapeGraphAI on pages where the LLM saw college links, then merge its extracted college URLs.",
    )
    parser.add_argument("--max-scrapegraph-pages", type=int, default=3)
    return parser.parse_args(argv)


def require_env(name: str) -> str:
    value = os.environ.get(name)
    if value:
        return value
    raise RuntimeError(f"Missing {name}. Set it in .env or export it before running.")


def make_llm() -> ChatOpenAI:
    model = require_env("LLM_MODEL")
    if model.startswith("oneapi/"):
        model = model.removeprefix("oneapi/")
    return ChatOpenAI(
        model=model,
        base_url=require_env("LLM_BASE_URL"),
        api_key=require_env("LLM_API_KEY"),
        temperature=float(os.environ.get("LLM_TEMPERATURE", "0")),
        timeout=int(os.environ.get("LLM_TIMEOUT", "120")),
    )


def build_scrapegraph_config(llm: ChatOpenAI) -> dict[str, Any]:
    return {
        "llm": {
            "model_instance": llm,
            "model_tokens": int(os.environ.get("LLM_MODEL_TOKENS", "8192")),
        },
        "headless": True,
        "verbose": False,
        "timeout": int(os.environ.get("SCRAPEGRAPH_TIMEOUT", "480")),
    }


def clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "").replace("\u3000", " ")).strip()


def clean_url(value: str) -> str:
    return clean_text(value).rstrip(TRAILING_URL_PUNCTUATION)


def extract_onclick_url(onclick: str) -> str:
    onclick = clean_text(onclick)
    if not onclick:
        return ""
    patterns = [
        r"""(?:location|window\.location|window\.open)\s*(?:\.href)?\s*=\s*['"]([^'"]+)['"]""",
        r"""window\.open\(\s*['"]([^'"]+)['"]""",
        r"""open\(\s*['"]([^'"]+)['"]""",
        r"""['"]([^'"]+\.(?:html?|aspx|jsp|php)(?:\?[^'"]*)?)['"]""",
    ]
    for pattern in patterns:
        match = re.search(pattern, onclick, flags=re.IGNORECASE)
        if match:
            return match.group(1)
    return ""


def normalize_url(base_url: str, value: str) -> str:
    value = clean_url(value)
    if not value or value == "#":
        return ""
    if value.lower().startswith(("javascript:", "mailto:", "tel:")):
        return ""
    return urljoin(base_url, value).split("#", 1)[0]


def canonical_url_key(url: str) -> str:
    parsed = urlparse(url)
    host = (parsed.hostname or "").lower()
    path = parsed.path.rstrip("/") or "/"
    query = f"?{parsed.query}" if parsed.query else ""
    return f"{host}{path}{query}"


def is_static_url(url: str) -> bool:
    path = urlparse(url).path.lower()
    return any(path.endswith(ext) for ext in STATIC_EXTENSIONS)


def decode_http_body(raw: bytes, headers: Any) -> str:
    charset = None
    get_charset = getattr(headers, "get_content_charset", None)
    if callable(get_charset):
        charset = get_charset()
    encodings = [encoding for encoding in [charset, "utf-8-sig", "utf-8", "gb18030"] if encoding]
    for encoding in encodings:
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def fetch_static_rendered_page(url: str, args: argparse.Namespace) -> dict[str, Any]:
    request = Request(
        url,
        headers={
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Encoding": "identity",
        },
    )
    timeout = max(10, min(30, int(args.wait_ms / 1000) + 10))
    context = ssl._create_unverified_context()
    with urlopen(request, timeout=timeout, context=context) as response:
        final_url = response.geturl() or url
        body = decode_http_body(response.read(), response.headers)

    parser = StaticPageParser()
    parser.feed(body)
    parser.close()
    return {
        "title": parser.title,
        "finalUrl": final_url,
        "bodyText": parser.body_text,
        "candidates": parser.anchors,
        "collectionMode": "static_html",
    }


def same_school_domain(seed_url: str, candidate_url: str) -> bool:
    seed_host = urlparse(seed_url).hostname or ""
    candidate_host = urlparse(candidate_url).hostname or ""
    if not seed_host or not candidate_host:
        return False
    if seed_host == candidate_host:
        return True
    seed_parts = seed_host.split(".")
    if len(seed_parts) < 3:
        return False
    suffix = ".".join(seed_parts[-3:]) if seed_host.endswith(".edu.cn") else ".".join(seed_parts[-2:])
    return candidate_host == suffix or candidate_host.endswith("." + suffix)


def normalize_name(value: str) -> str:
    return re.sub(r"\s+", "", clean_text(value)).lower()


def content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
        return "\n".join(parts)
    return str(content)


def parse_json_response(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?", "", stripped, flags=re.IGNORECASE).strip()
        stripped = re.sub(r"```$", "", stripped).strip()
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start >= 0 and end > start:
            return json.loads(stripped[start : end + 1])
        raise


class LLMCallTimeoutError(TimeoutError):
    pass


def invoke_llm_with_hard_timeout(llm: ChatOpenAI, prompt: str, timeout_seconds: int) -> Any:
    if timeout_seconds <= 0:
        return llm.invoke(prompt)

    def handle_timeout(signum: int, frame: Any) -> None:
        raise LLMCallTimeoutError(f"LLM call exceeded {timeout_seconds} seconds")

    previous_handler = signal.getsignal(signal.SIGALRM)
    signal.signal(signal.SIGALRM, handle_timeout)
    signal.setitimer(signal.ITIMER_REAL, timeout_seconds)
    try:
        return llm.invoke(prompt)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous_handler)


def invoke_json(llm: ChatOpenAI, prompt: str, timeout_seconds: int) -> dict[str, Any]:
    response = invoke_llm_with_hard_timeout(llm, prompt, timeout_seconds)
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
            repaired = invoke_llm_with_hard_timeout(llm, repair_prompt, timeout_seconds)
            return parse_json_response(content_to_text(repaired.content))
        except Exception:
            raise original_exc


def collect_page(browser: Any, url: str, args: argparse.Namespace, seed_url: str) -> dict[str, Any]:
    page = browser.new_page(
        ignore_https_errors=True,
        user_agent=(
            "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36"
        )
    )
    navigation_error = ""
    rendered: dict[str, Any] | None = None
    try:
        try:
            page.goto(url, wait_until="domcontentloaded", timeout=60000)
        except PlaywrightTimeoutError as exc:
            navigation_error = clean_text(exc)
        try:
            page.wait_for_load_state("networkidle", timeout=args.wait_ms)
        except PlaywrightTimeoutError:
            pass
        page.wait_for_timeout(min(args.wait_ms, 3500))
        try:
            rendered = evaluate_rendered_page(page)
        except Exception as exc:
            navigation_error = clean_text(f"{navigation_error}; evaluate_rendered_page: {exc}" if navigation_error else exc)
    finally:
        page.close()

    rendered_empty = not rendered or (not clean_text(rendered.get("bodyText", "")) and not rendered.get("candidates"))
    if rendered_empty or (navigation_error and rendered and not rendered.get("candidates")):
        try:
            static_rendered = fetch_static_rendered_page(rendered.get("finalUrl", url) if rendered else url, args)
            if clean_text(static_rendered.get("bodyText", "")) or static_rendered.get("candidates"):
                rendered = static_rendered
                navigation_error = clean_text(
                    f"{navigation_error}; used static HTML fallback" if navigation_error else "used static HTML fallback"
                )
        except Exception as exc:
            if rendered is None:
                raise
            navigation_error = clean_text(
                f"{navigation_error}; static HTML fallback failed: {exc}"
                if navigation_error
                else f"static HTML fallback failed: {exc}"
            )

    if rendered is None:
        raise RuntimeError("Failed to collect rendered or static page content")

    candidates = []
    seen: set[tuple[str, str]] = set()
    for payload in rendered["candidates"]:
        url_value = ""
        raw_values = [
            payload.get("raw_href", ""),
            payload.get("data_href", ""),
            extract_onclick_url(payload.get("onclick", "")),
        ]
        href_property = clean_text(payload.get("href", ""))
        if href_property and canonical_url_key(href_property) != canonical_url_key(rendered["finalUrl"]):
            raw_values.append(href_property)
        for raw in raw_values:
            url_value = normalize_url(rendered["finalUrl"], raw)
            if url_value:
                break
        text = clean_text(payload.get("text") or payload.get("title") or payload.get("parent_text") or "")
        context = clean_text(payload.get("parent_text") or "")[:260]
        if not url_value and not text:
            continue
        if url_value and (is_static_url(url_value) or not same_school_domain(seed_url, url_value)):
            continue
        key = (url_value, text)
        if key in seen:
            continue
        seen.add(key)
        candidates.append(
            {
                "candidate_id": len(candidates) + 1,
                "text": text[:160],
                "url": url_value,
                "context": context,
                "rule_score": rule_link_score(text, url_value, context),
            }
        )
        if len(candidates) >= args.max_candidates:
            break
    return {
        "url": url,
        "final_url": rendered["finalUrl"],
        "title": clean_text(rendered["title"]),
        "body_text": clean_text(rendered["bodyText"])[: args.max_body_chars],
        "candidates": candidates,
        "navigation_error": navigation_error,
        "collection_mode": rendered.get("collectionMode", "browser_dom"),
    }


def evaluate_rendered_page(page: Any) -> dict[str, Any]:
    script = """() => {
        const selector = ["a", "[onclick]", "[role='link']", "[data-url]", "[data-href]"].join(",");
        const elements = [...document.querySelectorAll(selector)];
        return {
            title: document.title || "",
            finalUrl: location.href,
            bodyText: document.body ? document.body.innerText || "" : "",
            candidates: elements.map((el, index) => {
                const closest = el.closest("li,td,tr,article,section,nav,div,p");
                return {
                    dom_index: index,
                    text: (el.innerText || el.textContent || "").trim(),
                    title: el.getAttribute("title") || "",
                    href: el.href || "",
                    raw_href: el.getAttribute("href") || "",
                    data_href: el.getAttribute("data-href") || el.getAttribute("data-url") || "",
                    onclick: el.getAttribute("onclick") || "",
                    parent_text: closest ? (closest.innerText || "").trim() : ""
                };
            })
        };
    }"""
    last_exc: Exception | None = None
    for _ in range(3):
        try:
            return page.evaluate(script)
        except Exception as exc:
            last_exc = exc
            page.wait_for_timeout(1000)
    if last_exc:
        raise last_exc
    raise RuntimeError("Failed to evaluate rendered page")


def contains_any(value: str, words: list[str]) -> bool:
    lowered = value.lower()
    return any(word.lower() in lowered for word in words)


def rule_link_score(text: str, url: str, context: str = "") -> float:
    label = f"{text} {urlparse(url).netloc} {urlparse(url).path} {context}"
    score = 0.0
    for word in ENTRY_KEYWORDS:
        if word.lower() in label.lower():
            score += 0.16
    if re.search(r"yuanxi|xueyuan|jgsz|zzjg|xybm|department|school|college|academic", label, re.I):
        score += 0.22
    if contains_any(label, NOISE_KEYWORDS):
        score -= 0.24
    if text and len(text) <= 20 and contains_any(text, COLLEGE_KEYWORDS):
        score += 0.12
    return max(-1.0, min(1.0, score))


def analyze_page(
    llm: ChatOpenAI,
    school_name: str,
    school_url: str,
    item: QueueItem,
    page: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    prompt = f"""
你是高校官网导航分析 agent。目标：从学校官网中找到该学校所有二级学院、学部、系、书院等院系单位的官网 URL。

学校：{school_name}
学校官网：{school_url}
当前 URL：{item.url}
当前深度：{item.depth}
访问路径：{" -> ".join(item.path + [item.url])}

通用判断规则：
1. 不要假设中间层数固定；当前页可能是首页、组织机构页、学院列表页、学院官网、新闻页或无关页。
2. college_homepages 只放真正的学院/学部/系/书院等院系单位官网链接。默认排除校级科研管理机构、科学技术研究院、社会科学研究院、技术转化机构、实验室、中心、医院、新闻、通知、招生、图书馆、行政处室、党委机关、专题页、下载文件、登录页。
3. next_links 放值得继续访问的入口页，例如：机构设置、组织机构、院系设置、学院部门、教学科研单位、Schools、Colleges、Departments、Academic Units。
4. 只允许使用 candidates 中已有 candidate_id 和 URL，不要编造 URL。
5. 如果当前页看起来是完整学院列表页，college_homepages 尽量全提取；如果不完整，也照样提取已有学院，并把可能补全的入口放入 next_links。
6. 置信度和优先级都用 0 到 1。
7. 只输出严格 JSON，不要 Markdown。

返回结构：
{{
  "page_type": "school_home | organization_index | academic_unit_index | college_index | college_home | admin_department | news_page | admission_page | irrelevant",
  "is_college_list_page": false,
  "coverage": "complete | partial | none | unknown",
  "coverage_confidence": 0.0,
  "college_homepages": [
    {{"college_name":"","url":"","candidate_id":1,"confidence":0.0,"evidence":""}}
  ],
  "next_links": [
    {{"page_name":"","url":"","candidate_id":1,"target_type":"","priority":0.0,"reason":""}}
  ],
  "should_continue": true,
  "notes": []
}}

页面标题：{page["title"]}
页面正文：
{page["body_text"]}

candidates:
{json.dumps(page["candidates"], ensure_ascii=False, indent=2)}
""".strip()
    return invoke_json(llm, prompt, args.llm_call_timeout)


def verify_college_homepage(
    llm: ChatOpenAI,
    school_name: str,
    school_url: str,
    candidate: dict[str, Any],
    page: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    prompt = f"""
你是高校官网结果验证器。请判断候选 URL 是否为“{school_name}”的二级学院/学部/系/书院等院系单位官网。

候选学院名：{candidate.get("college_name", "")}
候选 URL：{candidate.get("url", "")}
来源页：{candidate.get("source_page_url", "")}

判断要求：
1. 接受：学院、学部、系、书院等院系单位官网。
2. 默认排除：新闻详情页、通知页、招生页、图书馆、行政处室、党政机关、研究生院/教务处/人事处等管理机构、校级科研管理机构、科学技术研究院、社会科学研究院、技术转化机构、实验室、中心、医院、校友会、基金会、专题页。
3. 必须属于目标学校或其校内域名体系；不能是无关外站。
4. 证据可以包括页面标题、导航项、正文、URL、来源链接文字。
5. 只输出严格 JSON。

返回结构：
{{"is_college_homepage":false,"college_name":"","unit_type":"","confidence":0.0,"evidence":[],"reject_reason":""}}

学校官网：{school_url}
页面标题：{page["title"]}
最终 URL：{page["final_url"]}
页面正文：
{page["body_text"]}
""".strip()
    return invoke_json(llm, prompt, args.llm_call_timeout)


def fallback_page_analysis(page: dict[str, Any], args: argparse.Namespace, error: Exception) -> dict[str, Any]:
    college_homepages = []
    keywords = COLLEGE_KEYWORDS + (RESEARCH_UNIT_KEYWORDS if args.include_research_institutes else [])
    for candidate in page["candidates"]:
        text = clean_text(candidate.get("text", ""))
        url = clean_text(candidate.get("url", ""))
        if not text or not url:
            continue
        if len(text) > 42 or is_noisy_college_name(text, args.include_research_institutes):
            continue
        if not contains_any(text, keywords):
            continue
        if is_rejected_unit_name(text, args.include_research_institutes):
            continue
        college_homepages.append(
            {
                "college_name": text,
                "url": url,
                "candidate_id": candidate.get("candidate_id"),
                "confidence": 0.5,
                "evidence": "LLM 分析失败后，规则按链接文字识别",
            }
        )

    next_links = add_rule_based_next_links(page, set(), args)
    looks_like_index = bool(college_homepages) or contains_any(
        f"{page.get('title', '')} {page.get('body_text', '')[:1000]}",
        ["院系", "学院", "学部", "教学科研", "教学单位", "机构设置", "组织机构"],
    )
    if len(college_homepages) >= 3:
        page_type = "college_index"
        coverage = "partial"
    elif looks_like_index:
        page_type = "organization_index"
        coverage = "unknown"
    else:
        page_type = "irrelevant"
        coverage = "none"

    return {
        "_analysis_mode": "rule_fallback",
        "page_type": page_type,
        "is_college_list_page": len(college_homepages) >= 3,
        "coverage": coverage,
        "coverage_confidence": 0.35,
        "college_homepages": college_homepages,
        "next_links": next_links,
        "should_continue": bool(next_links),
        "notes": [f"LLM 分析失败，已启用规则兜底：{clean_text(error)}"],
    }


def fallback_verify_college_homepage(
    school_url: str,
    candidate: dict[str, Any],
    page: dict[str, Any],
    args: argparse.Namespace,
    error: Exception,
) -> dict[str, Any]:
    name = clean_text(candidate.get("college_name", ""))
    if is_rejected_unit_name(name, args.include_research_institutes):
        return {
            "is_college_homepage": False,
            "college_name": name,
            "unit_type": "",
            "confidence": 0.0,
            "evidence": [],
            "reject_reason": "名称属于默认排除类型",
            "fallback_error": clean_text(error),
        }

    haystack = normalize_name(f"{page.get('title', '')} {page.get('body_text', '')[:1600]} {page.get('final_url', '')}")
    name_key = normalize_name(name)
    url_ok = same_school_domain(school_url, page.get("final_url", ""))
    name_hit = bool(name_key and name_key in haystack)
    college_word_hit = contains_any(name, COLLEGE_KEYWORDS)
    accepted = url_ok and name_hit and college_word_hit
    return {
        "is_college_homepage": accepted,
        "college_name": name,
        "unit_type": "规则兜底",
        "confidence": 0.58 if accepted else 0.0,
        "evidence": ["LLM 验证失败；候选学院名在目标页面标题或正文中直接命中"] if accepted else [],
        "reject_reason": "" if accepted else "LLM 验证失败，规则证据不足",
        "fallback_error": clean_text(error),
    }


def candidate_from_llm_item(
    item: dict[str, Any],
    by_id: dict[int, dict[str, Any]],
    field_name: str,
    current_page: dict[str, Any],
    path: list[str],
) -> dict[str, Any] | None:
    candidate = by_id.get(item.get("candidate_id"))
    url = clean_text(item.get("url", "")) or (candidate or {}).get("url", "")
    name = clean_text(item.get(field_name, "")) or clean_text(item.get("page_name", "")) or (candidate or {}).get("text", "")
    url = normalize_url(current_page["final_url"], url)
    if not url or not name:
        return None
    return {
        "college_name" if field_name == "college_name" else "page_name": name,
        "url": url,
        "candidate_id": item.get("candidate_id"),
        "source_page_url": current_page["final_url"],
        "source_page_title": current_page["title"],
        "source_path": path + [current_page["final_url"]],
        "confidence": item.get("confidence", item.get("priority", "")),
        "evidence": clean_text(item.get("evidence", item.get("reason", ""))),
        "raw": item,
    }


def merge_college_candidate(rows: list[dict[str, Any]], candidate: dict[str, Any]) -> None:
    url = candidate.get("url", "")
    url_key = canonical_url_key(url)
    name_key = normalize_name(candidate.get("college_name", ""))
    for existing in rows:
        if canonical_url_key(existing.get("url", "")) == url_key or normalize_name(existing.get("college_name", "")) == name_key:
            if float_or_zero(candidate.get("confidence")) > float_or_zero(existing.get("confidence")):
                existing.update(candidate)
            return
    rows.append(candidate)


def float_or_zero(value: Any) -> float:
    try:
        return float(value)
    except Exception:
        return 0.0


def is_rejected_unit_name(name: str, include_research_institutes: bool = False) -> bool:
    normalized = clean_text(name)
    compact = normalize_name(normalized)
    if not normalized:
        return True
    generic_names = {
        "学院",
        "院系",
        "学院系",
        "学院（系）",
        "学院(系)",
        "学院网站",
        "学院设置",
        "二级学院",
        "学部",
        "学部院系",
        "教学科研单位",
        "机构设置",
        "联系校领导",
    }
    if normalized in generic_names or compact in {normalize_name(item) for item in generic_names}:
        return True
    if contains_any(normalized, REJECT_UNIT_KEYWORDS):
        return True
    if not include_research_institutes and contains_any(normalized, RESEARCH_UNIT_KEYWORDS):
        return True
    return False


def is_noisy_college_name(name: str, include_research_institutes: bool = False) -> bool:
    normalized = clean_text(name)
    compact = normalize_name(normalized)
    if not normalized:
        return True
    exact_noise = {
        "新闻",
        "通知",
        "公告",
        "通知公告",
        "招生",
        "就业",
        "校友",
        "下载",
        "登录",
        "邮箱",
        "首页",
        "english",
        "en",
        "学院新闻",
        "学部新闻",
        "学院动态",
        "院系新闻",
    }
    if normalized.lower() in exact_noise or compact in {normalize_name(item) for item in exact_noise}:
        return True
    unit_keywords = COLLEGE_KEYWORDS + (RESEARCH_UNIT_KEYWORDS if include_research_institutes else [])
    if contains_any(normalized, unit_keywords):
        if normalized.endswith(("新闻", "通知", "公告", "招生", "就业", "下载")):
            return True
        return False
    return contains_any(normalized, NOISE_KEYWORDS)


def candidate_rank(candidate: dict[str, Any], args: argparse.Namespace) -> float:
    name = clean_text(candidate.get("college_name", ""))
    if is_rejected_unit_name(name, args.include_research_institutes):
        return -10.0
    score = float_or_zero(candidate.get("confidence")) or 0.5
    if candidate.get("raw", {}).get("rule_based"):
        score -= 0.18
    source_type = clean_text(candidate.get("source_page_type", ""))
    if source_type == "college_index":
        score += 0.12
    elif source_type in {"organization_index", "academic_unit_index"}:
        score += 0.05
    if contains_any(name, COLLEGE_KEYWORDS):
        score += 0.1
    if len(name) > 28:
        score -= 0.05
    return score


def enqueue(
    heap: list[QueueItem],
    counter: dict[str, int],
    url: str,
    depth: int,
    score: float,
    path: list[str],
    reason: str,
) -> None:
    counter["value"] += 1
    heapq.heappush(
        heap,
        QueueItem(
            priority=-score,
            order=counter["value"],
            url=url,
            depth=depth,
            path=path,
            reason=reason,
        ),
    )


def add_rule_based_next_links(
    page: dict[str, Any],
    analysis_next_ids: set[int],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    scored = []
    for candidate in page["candidates"]:
        if candidate["candidate_id"] in analysis_next_ids:
            continue
        score = float(candidate.get("rule_score", 0))
        if score >= 0.18 and candidate.get("url"):
            scored.append((score, candidate))
    scored.sort(key=lambda row: row[0], reverse=True)
    rows = []
    for score, candidate in scored[: args.top_next_links]:
        rows.append(
            {
                "page_name": candidate.get("text", ""),
                "url": candidate.get("url", ""),
                "candidate_id": candidate.get("candidate_id"),
                "target_type": "rule_based_candidate",
                "priority": min(0.85, score),
                "reason": "规则关键词命中，作为 LLM 漏选兜底",
            }
        )
    return rows


def add_rule_based_college_candidates(
    rows: list[dict[str, Any]],
    page: dict[str, Any],
    analysis: dict[str, Any],
    path: list[str],
    args: argparse.Namespace,
) -> None:
    page_type = clean_text(analysis.get("page_type", ""))
    is_relevant_page = page_type in {"college_index", "organization_index", "academic_unit_index"} or bool(
        analysis.get("is_college_list_page")
    )
    if not is_relevant_page:
        return
    for candidate in page["candidates"]:
        text = clean_text(candidate.get("text", ""))
        url = candidate.get("url", "")
        if not text or not url:
            continue
        if canonical_url_key(url) == canonical_url_key(page["final_url"]):
            continue
        if len(text) > 42 or is_noisy_college_name(text, args.include_research_institutes):
            continue
        keywords = COLLEGE_KEYWORDS + (RESEARCH_UNIT_KEYWORDS if args.include_research_institutes else [])
        if not contains_any(text, keywords):
            continue
        if is_rejected_unit_name(text, args.include_research_institutes):
            continue
        merge_college_candidate(
            rows,
            {
                "college_name": text,
                "url": url,
                "candidate_id": candidate.get("candidate_id"),
                "source_page_url": page["final_url"],
                "source_page_title": page["title"],
                "source_path": path + [page["final_url"]],
                "confidence": 0.52,
                "evidence": "规则兜底：当前页被判为学院/机构列表，链接文本包含学院/学部/研究院等关键词",
                "raw": {"rule_based": True},
                "source_page_type": page_type or "rule_based",
            },
        )


def extract_unlinked_college_names(page: dict[str, Any], analysis: dict[str, Any], args: argparse.Namespace) -> list[dict[str, Any]]:
    page_type = clean_text(analysis.get("page_type", ""))
    is_relevant_page = page_type in {"college_index", "organization_index", "academic_unit_index"} or bool(
        analysis.get("is_college_list_page")
    )
    if not is_relevant_page:
        return []
    rows = []
    seen = set()
    keywords = COLLEGE_KEYWORDS + (RESEARCH_UNIT_KEYWORDS if args.include_research_institutes else [])
    for candidate in page["candidates"]:
        text = clean_text(candidate.get("text", ""))
        if not text or candidate.get("url"):
            continue
        if len(text) > 42 or is_noisy_college_name(text, args.include_research_institutes):
            continue
        if not contains_any(text, keywords):
            continue
        if is_rejected_unit_name(text, args.include_research_institutes):
            continue
        key = normalize_name(text)
        if key in seen:
            continue
        seen.add(key)
        rows.append(
            {
                "college_name": text,
                "source_page_url": page["final_url"],
                "source_page_title": page["title"],
                "candidate_id": candidate.get("candidate_id"),
                "reason": "页面包含学院名称文本，但该候选没有可访问 URL",
            }
        )
    return rows


def discover_for_school(
    llm: ChatOpenAI,
    browser: Any,
    school: dict[str, str],
    args: argparse.Namespace,
) -> dict[str, Any]:
    school_name = school["school_name"]
    school_url = school["school_url"]
    started_at = datetime.now().isoformat(timespec="seconds")
    heap: list[QueueItem] = []
    counter = {"value": 0}
    enqueue(heap, counter, school_url, 0, 1.0, [], "seed school homepage")
    visited: set[str] = set()
    visited_keys: set[str] = set()
    page_records: list[dict[str, Any]] = []
    college_candidates: list[dict[str, Any]] = []
    unlinked_college_names: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    useful_source_pages: list[str] = []

    while heap and len(visited) < args.max_pages_per_school:
        item = heapq.heappop(heap)
        url = normalize_url(school_url, item.url)
        url_key = canonical_url_key(url)
        if not url or url_key in visited_keys or item.depth > args.max_depth:
            continue
        if is_static_url(url) or not same_school_domain(school_url, url):
            continue
        print(f"  [page {len(visited) + 1}/{args.max_pages_per_school}] depth={item.depth} {url}", flush=True)
        try:
            page = collect_page(browser, url, args, school_url)
            visited.add(url)
            visited_keys.add(url_key)
        except Exception as exc:
            visited.add(url)
            visited_keys.add(url_key)
            errors.append({"stage": "collect_page", "url": url, "error": clean_text(exc)})
            continue
        try:
            analysis = analyze_page(llm, school_name, school_url, item, page, args)
        except Exception as exc:
            errors.append({"stage": "analyze_page", "url": url, "error": clean_text(exc)})
            analysis = fallback_page_analysis(page, args, exc)

        by_id = {candidate["candidate_id"]: candidate for candidate in page["candidates"]}
        page_record = {
            "url": url,
            "final_url": page["final_url"],
            "title": page["title"],
            "depth": item.depth,
            "reason": item.reason,
            "path": item.path + [url],
            "page_type": analysis.get("page_type", ""),
            "is_college_list_page": analysis.get("is_college_list_page", ""),
            "coverage": analysis.get("coverage", ""),
            "coverage_confidence": analysis.get("coverage_confidence", ""),
            "analysis_mode": analysis.get("_analysis_mode", "llm"),
            "college_count_on_page": len(analysis.get("college_homepages", [])),
            "next_count": len(analysis.get("next_links", [])),
            "llm_next_links": analysis.get("next_links", [])[:10],
            "candidate_sample": sorted(
                page["candidates"],
                key=lambda candidate: float_or_zero(candidate.get("rule_score")),
                reverse=True,
            )[:25],
            "notes": analysis.get("notes", []),
            "navigation_error": page.get("navigation_error", ""),
            "collection_mode": page.get("collection_mode", ""),
        }
        page_records.append(page_record)
        if analysis.get("college_homepages") or analysis.get("is_college_list_page"):
            useful_source_pages.append(page["final_url"])

        for raw in analysis.get("college_homepages", []):
            candidate = candidate_from_llm_item(raw, by_id, "college_name", page, item.path)
            if not candidate:
                continue
            name = clean_text(candidate.get("college_name", ""))
            keywords = COLLEGE_KEYWORDS + (RESEARCH_UNIT_KEYWORDS if args.include_research_institutes else [])
            if (
                not contains_any(name, keywords)
                or is_noisy_college_name(name, args.include_research_institutes)
                or is_rejected_unit_name(name, args.include_research_institutes)
                or canonical_url_key(candidate.get("url", "")) == canonical_url_key(page["final_url"])
            ):
                continue
            candidate["confidence"] = raw.get("confidence", "")
            candidate["source_page_type"] = analysis.get("page_type", "")
            merge_college_candidate(college_candidates, candidate)
        add_rule_based_college_candidates(college_candidates, page, analysis, item.path, args)
        for unlinked in extract_unlinked_college_names(page, analysis, args):
            if normalize_name(unlinked["college_name"]) not in {
                normalize_name(item["college_name"]) for item in unlinked_college_names
            }:
                unlinked_college_names.append(unlinked)

        next_ids = {raw.get("candidate_id") for raw in analysis.get("next_links", []) if raw.get("candidate_id")}
        next_links = list(analysis.get("next_links", [])) + add_rule_based_next_links(page, next_ids, args)
        next_links = sorted(
            next_links,
            key=lambda raw: float_or_zero(raw.get("priority")) + rule_link_score(raw.get("page_name", ""), raw.get("url", ""), raw.get("reason", "")),
            reverse=True,
        )[: args.top_next_links]
        for raw in next_links:
            link = candidate_from_llm_item(raw, by_id, "page_name", page, item.path)
            if not link:
                continue
            next_url = link["url"]
            if canonical_url_key(next_url) in visited_keys:
                continue
            llm_score = float_or_zero(raw.get("priority"))
            rule_score = rule_link_score(link.get("page_name", ""), next_url, clean_text(raw.get("reason", "")))
            depth_penalty = item.depth * 0.05
            score = max(llm_score, 0.0) * 0.72 + max(rule_score, 0.0) * 0.28 - depth_penalty
            if analysis.get("page_type") == "college_index" and not analysis.get("college_homepages"):
                score += 0.18
            if score < args.min_next_score:
                continue
            enqueue(
                heap,
                counter,
                next_url,
                item.depth + 1,
                score,
                item.path + [page["final_url"]],
                clean_text(raw.get("reason", "")),
            )

    scrapegraph_results = []
    if args.use_scrapegraph_final:
        scrapegraph_results = run_scrapegraph_final(
            llm,
            school_name,
            school_url,
            useful_source_pages,
            args,
        )
        for sg_candidate in normalize_scrapegraph_colleges(scrapegraph_results):
            merge_college_candidate(college_candidates, sg_candidate)

    verified_colleges = []
    if args.skip_verify:
        verified_colleges = [
            {
                **candidate,
                "verified": False,
                "verification": {"skipped": True},
            }
            for candidate in college_candidates
        ]
    else:
        verification_candidates = sorted(
            college_candidates,
            key=lambda item: candidate_rank(item, args),
            reverse=True,
        )
        for index, candidate in enumerate(verification_candidates[: args.max_verify], start=1):
            if is_rejected_unit_name(candidate.get("college_name", ""), args.include_research_institutes):
                candidate["rejected_verification"] = {
                    "is_college_homepage": False,
                    "confidence": 1.0,
                    "reject_reason": "名称属于入口/科研管理/中心/医院等默认排除类型",
                }
                continue
            print(
                f"  [verify {index}/{min(len(verification_candidates), args.max_verify)}] "
                f"{candidate.get('college_name')} {candidate.get('url')}",
                flush=True,
            )
            verify_page = None
            try:
                verify_page = collect_page(browser, candidate["url"], args, school_url)
                verification = verify_college_homepage(llm, school_name, school_url, candidate, verify_page, args)
                accepted = (
                    bool(verification.get("is_college_homepage"))
                    and float_or_zero(verification.get("confidence")) >= args.min_college_confidence
                    and not is_rejected_unit_name(
                        clean_text(verification.get("college_name", "")) or candidate.get("college_name", ""),
                        args.include_research_institutes,
                    )
                )
                if accepted:
                    verified_colleges.append(
                        {
                            **candidate,
                            "verified": True,
                            "college_name": clean_text(verification.get("college_name", "")) or candidate.get("college_name", ""),
                            "unit_type": clean_text(verification.get("unit_type", "")),
                            "verification_confidence": verification.get("confidence", ""),
                            "verification_evidence": verification.get("evidence", []),
                            "final_url": verify_page["final_url"],
                        }
                    )
                else:
                    candidate["rejected_verification"] = verification
            except Exception as exc:
                errors.append({"stage": "verify_college", "url": candidate.get("url", ""), "error": clean_text(exc)})
                if verify_page is None:
                    continue
                verification = fallback_verify_college_homepage(school_url, candidate, verify_page, args, exc)
                accepted = (
                    bool(verification.get("is_college_homepage"))
                    and float_or_zero(verification.get("confidence")) >= args.min_college_confidence
                )
                if accepted:
                    verified_colleges.append(
                        {
                            **candidate,
                            "verified": True,
                            "college_name": clean_text(verification.get("college_name", "")) or candidate.get("college_name", ""),
                            "unit_type": clean_text(verification.get("unit_type", "")),
                            "verification_confidence": verification.get("confidence", ""),
                            "verification_evidence": verification.get("evidence", []),
                            "final_url": verify_page["final_url"],
                            "verification_mode": "rule_fallback",
                        }
                    )
                else:
                    candidate["rejected_verification"] = verification

    return {
        "school_name": school_name,
        "school_url": school_url,
        "started_at": started_at,
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "visited_page_count": len(visited),
        "candidate_college_count": len(college_candidates),
        "verified_college_count": len(verified_colleges),
        "visited_pages": page_records,
        "college_candidates": college_candidates,
        "unlinked_college_names": unlinked_college_names,
        "verified_colleges": dedupe_verified_colleges(verified_colleges),
        "scrapegraph_results": scrapegraph_results,
        "errors": errors,
    }


def run_scrapegraph_final(
    llm: ChatOpenAI,
    school_name: str,
    school_url: str,
    source_pages: list[str],
    args: argparse.Namespace,
) -> list[dict[str, Any]]:
    results = []
    seen = set()
    worker = Path(__file__).with_name("scrapegraph_worker.py")
    for url in source_pages[: args.max_scrapegraph_pages]:
        if url in seen:
            continue
        seen.add(url)
        tmp_path = None
        try:
            with NamedTemporaryFile("w", suffix=".json", delete=False) as tmp:
                tmp_path = Path(tmp.name)
            completed = subprocess.run(
                [
                    sys.executable,
                    str(worker),
                    "--source-url",
                    url,
                    "--school-name",
                    school_name,
                    "--school-url",
                    school_url,
                    "--output",
                    str(tmp_path),
                ],
                text=True,
                capture_output=True,
                timeout=int(os.environ.get("SCRAPEGRAPH_TIMEOUT", "480")) + 30,
            )
            if tmp_path.exists() and tmp_path.stat().st_size:
                payload = json.loads(tmp_path.read_text(encoding="utf-8"))
            else:
                payload = {"source_url": url}
            if completed.returncode != 0:
                payload["error"] = payload.get("error") or clean_text(completed.stderr or completed.stdout)
            results.append(payload)
        except Exception as exc:
            results.append({"source_url": url, "error": clean_text(exc)})
        finally:
            if tmp_path and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
    return results


def normalize_scrapegraph_colleges(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for payload in results:
        source_url = payload.get("source_url", "")
        result = payload.get("result")
        for node in walk_values(result):
            if not isinstance(node, dict):
                continue
            name = clean_text(node.get("college_name") or node.get("name") or node.get("学院") or "")
            url = clean_text(node.get("url") or node.get("homepage_url") or node.get("官网") or "")
            if not name or not url:
                continue
            rows.append(
                {
                    "college_name": name,
                    "url": normalize_url(source_url, url),
                    "source_page_url": source_url,
                    "source_page_title": "",
                    "source_path": [source_url],
                    "confidence": node.get("confidence", ""),
                    "evidence": clean_text(node.get("evidence", "")),
                    "source_page_type": "scrapegraph_final",
                }
            )
    return rows


def walk_values(value: Any) -> list[Any]:
    values = [value]
    if isinstance(value, dict):
        for child in value.values():
            values.extend(walk_values(child))
    elif isinstance(value, list):
        for child in value:
            values.extend(walk_values(child))
    return values


def dedupe_verified_colleges(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    deduped = []
    seen_urls: set[str] = set()
    seen_names: set[str] = set()
    for row in sorted(rows, key=lambda item: float_or_zero(item.get("verification_confidence")), reverse=True):
        url = row.get("final_url") or row.get("url", "")
        url_key = canonical_url_key(url)
        name_key = normalize_name(row.get("college_name", ""))
        if url_key in seen_urls or name_key in seen_names:
            continue
        seen_urls.add(url_key)
        seen_names.add(name_key)
        row = dict(row)
        row["index"] = len(deduped) + 1
        deduped.append(row)
    return deduped


def load_schools(args: argparse.Namespace) -> list[dict[str, str]]:
    if args.school_name and args.school_url:
        return [{"school_name": args.school_name, "school_url": args.school_url}]
    path = Path(args.schools_file)
    schools = json.loads(path.read_text(encoding="utf-8"))
    if args.start_index:
        schools = schools[args.start_index :]
    if args.limit_schools:
        schools = schools[: args.limit_schools]
    return schools


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    schools = load_schools(args)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    llm = make_llm()
    all_results = []

    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            headless=not args.show_browser,
            args=["--disable-blink-features=AutomationControlled"],
        )
        try:
            for index, school in enumerate(schools, start=1):
                print(f"[school {index}/{len(schools)}] {school['school_name']} {school['school_url']}", flush=True)
                result = discover_for_school(llm, browser, school, args)
                all_results.append(result)
                slug = re.sub(r"[^A-Za-z0-9_\-\u4e00-\u9fa5]+", "_", school["school_name"]).strip("_")
                write_json(output_dir / f"{slug}_college_discovery.json", result)
        finally:
            browser.close()

    summary = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "school_count": len(all_results),
        "schools": [
            {
                "school_name": item["school_name"],
                "school_url": item["school_url"],
                "visited_page_count": item["visited_page_count"],
                "candidate_college_count": item["candidate_college_count"],
                "verified_college_count": item["verified_college_count"],
                "unlinked_college_name_count": len(item.get("unlinked_college_names", [])),
                "error_count": len(item["errors"]),
            }
            for item in all_results
        ],
    }
    write_json(output_dir / "summary.json", summary)
    print(f"Wrote outputs to: {output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
