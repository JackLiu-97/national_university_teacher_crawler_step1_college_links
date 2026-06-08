from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.table import Table, TableStyleInfo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export per-school college JSON files to one Excel workbook.")
    parser.add_argument(
        "--output-dir",
        default="college_discovery_agent/scrapegraph_multiround_experiment/outputs_985_211",
        help="Directory containing per-school JSON files plus run_summary.json.",
    )
    parser.add_argument(
        "--schools-file",
        default="college_discovery_agent/schools_985_211.json",
        help="School catalog JSON with province and 985/211 metadata.",
    )
    parser.add_argument(
        "--excel-file",
        default="college_discovery_agent/scrapegraph_multiround_experiment/outputs_excel/985_211高校二级学院网址汇总.xlsx",
        help="Output .xlsx path.",
    )
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def bool_text(value: Any) -> str:
    return "是" if value else "否"


def status_text(value: str) -> str:
    return "通过" if value == "pass" else "失败"


def resolve_path(path_text: str, root: Path) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else root / path


def style_header(ws: Any) -> None:
    fill = PatternFill("solid", fgColor="1F4E78")
    font = Font(bold=True, color="FFFFFF")
    for cell in ws[1]:
        cell.fill = fill
        cell.font = font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)


def add_table(ws: Any, name: str) -> None:
    if ws.max_row < 2 or ws.max_column < 1:
        return
    ref = f"A1:{ws.cell(row=ws.max_row, column=ws.max_column).coordinate}"
    table = Table(displayName=name, ref=ref)
    table.tableStyleInfo = TableStyleInfo(
        name="TableStyleMedium2",
        showFirstColumn=False,
        showLastColumn=False,
        showRowStripes=True,
        showColumnStripes=False,
    )
    ws.add_table(table)


def set_widths(ws: Any, widths: list[float]) -> None:
    for index, width in enumerate(widths, start=1):
        ws.column_dimensions[ws.cell(row=1, column=index).column_letter].width = width


def main() -> int:
    args = parse_args()
    root = Path.cwd()
    output_dir = resolve_path(args.output_dir, root)
    schools_file = resolve_path(args.schools_file, root)
    excel_file = resolve_path(args.excel_file, root)

    summary = read_json(output_dir / "run_summary.json")
    schools = read_json(schools_file)
    school_meta = {item["school_name"]: item for item in schools}

    wb = Workbook()
    ws_detail = wb.active
    ws_detail.title = "学院明细"
    ws_summary = wb.create_sheet("学校汇总")
    ws_notes = wb.create_sheet("失败与备注")

    detail_headers = [
        "序号",
        "目录序号",
        "学校名",
        "省份",
        "985",
        "211",
        "学校状态",
        "学校链接数",
        "学院名",
        "学院URL",
        "学校官网",
        "来源JSON",
    ]
    ws_detail.append(detail_headers)
    detail_count = 0
    for item in summary.get("schools", []):
        meta = school_meta.get(item["school_name"], {})
        output_file = resolve_path(item["output_file"], root)
        try:
            links = read_json(output_file)
        except Exception:
            links = []
        for link in links:
            detail_count += 1
            ws_detail.append(
                [
                    detail_count,
                    item.get("catalog_index", ""),
                    item.get("school_name", ""),
                    meta.get("province", ""),
                    bool_text(meta.get("project_985")),
                    bool_text(meta.get("project_211")),
                    status_text(item.get("status", "")),
                    item.get("college_link_count", 0),
                    link.get("college_name", ""),
                    link.get("url", ""),
                    item.get("school_url", ""),
                    output_file.name,
                ]
            )

    summary_headers = [
        "目录序号",
        "学校名",
        "省份",
        "985",
        "211",
        "链接数",
        "状态",
        "轮数",
        "终止原因",
        "学校官网",
        "输出JSON",
    ]
    ws_summary.append(summary_headers)
    for item in summary.get("schools", []):
        meta = school_meta.get(item["school_name"], {})
        ws_summary.append(
            [
                item.get("catalog_index", ""),
                item.get("school_name", ""),
                meta.get("province", ""),
                bool_text(meta.get("project_985")),
                bool_text(meta.get("project_211")),
                item.get("college_link_count", 0),
                status_text(item.get("status", "")),
                item.get("rounds", 0),
                item.get("stop_reason", ""),
                item.get("school_url", ""),
                Path(item.get("output_file", "")).name,
            ]
        )

    failures = [item for item in summary.get("schools", []) if item.get("status") != "pass"]
    low_counts = [
        item
        for item in summary.get("schools", [])
        if item.get("status") == "pass" and int(item.get("college_link_count") or 0) <= 8
    ]
    notes = [
        ["项目", "值", "说明"],
        ["学校总数", summary.get("school_count", 0), "来自学校清单"],
        ["通过学校", summary.get("pass_count", 0), "链接数达到阈值并通过清洗"],
        ["失败学校", summary.get("fail_count", 0), "未找到足够二级学院网址"],
        ["学院链接总数", detail_count, "学院明细表总行数"],
        ["生成时间", summary.get("generated_at", ""), "run_summary.json 记录时间"],
        [],
        ["失败学校", "", ""],
        ["目录序号", "学校名", "说明"],
    ]
    for item in failures:
        notes.append(
            [
                item.get("catalog_index", ""),
                item.get("school_name", ""),
                f"{item.get('stop_reason', '')}; 当前输出 {item.get('college_link_count', 0)} 条",
            ]
        )
    notes.extend([[], ["低计数通过学校", "", ""], ["目录序号", "学校名", "说明"]])
    for item in low_counts:
        notes.append(
            [
                item.get("catalog_index", ""),
                item.get("school_name", ""),
                f"当前输出 {item.get('college_link_count', 0)} 条; {item.get('stop_reason', '')}",
            ]
        )
    for row in notes:
        ws_notes.append(row)

    for ws, widths, table_name in [
        (ws_detail, [8, 10, 22, 10, 8, 8, 10, 12, 38, 58, 38, 26], "CollegeLinksTable"),
        (ws_summary, [10, 24, 10, 8, 8, 10, 10, 8, 52, 38, 26], "SchoolSummaryTable"),
        (ws_notes, [18, 24, 78], "NotesTable"),
    ]:
        style_header(ws)
        set_widths(ws, widths)
        ws.freeze_panes = "A2"
        for row in ws.iter_rows():
            for cell in row:
                cell.alignment = Alignment(vertical="top", wrap_text=True)
        add_table(ws, table_name)

    excel_file.parent.mkdir(parents=True, exist_ok=True)
    wb.save(excel_file)
    print(f"Saved {excel_file} with {detail_count} detail rows.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
