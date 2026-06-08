# 全国高校教师信息爬虫：第一步，学校到学院

这个仓库是“全国高校老师信息爬取”项目的第一阶段：给定高校官网，自动寻找该校二级学院、学部、系、书院等教学单位的网址。

后续完整链路可以继续扩展为：

```text
学校官网 -> 二级学院/学部/系网址 -> 教师列表页 -> 教师个人主页 -> 教师信息结构化
```

当前仓库只负责第一步：`学校官网 -> 二级学院网址`。

## 当前结果

本仓库已包含一次 985/211 高校批量运行结果：

- 学校数：115
- 通过：114
- 失败：1
- 学院/院系链接明细：3018 条
- 唯一失败项：海军军医大学。其 `https://www.smmu.edu.cn/` 当前采集到的是招生信息网，页面里没有稳定的二级学院/院系入口，因此没有伪造结果。

结果文件：

- `college_discovery_agent/scrapegraph_multiround_experiment/outputs_985_211/`：每个学校一个 JSON。
- `college_discovery_agent/scrapegraph_multiround_experiment/outputs_985_211/run_summary.json`：批量运行汇总。
- `college_discovery_agent/scrapegraph_multiround_experiment/outputs_985_211/failures.json`：失败学校说明。
- `college_discovery_agent/scrapegraph_multiround_experiment/outputs_excel/985_211高校二级学院网址汇总.xlsx`：Excel 汇总。

每个学校 JSON 的格式如下：

```json
[
  {
    "college_name": "计算机学院",
    "url": "https://example.edu.cn/"
  }
]
```

## 核心思路

脚本采用多轮导航，而不是只在学校首页做一次抽取。

每一轮会做三件事：

1. 采集当前页面中的文本和链接候选。
2. 使用 ScrapeGraphAI/LLM 判断当前页面是否已经包含可信的二级学院列表。
3. 如果不够可信，就从候选链接中选择最值得继续点击的入口，例如“机构设置、院系设置、教学科研单位、学院部门”等。

达到终止条件后，只输出二级学院、学部、系、书院等教学单位链接。新闻、通知、招生、行政处室、图书馆、医院、实验室、中心、专题页等会被过滤。

## 目录结构

```text
.
├── README.md
├── pyproject.toml
├── uv.lock
├── .env.example
├── scripts/
│   └── export_json_to_excel.py
└── college_discovery_agent/
    ├── discover_colleges.py
    ├── schools_985_211.json
    └── scrapegraph_multiround_experiment/
        ├── run_multiround_college_discovery.py
        ├── collect_page_worker.py
        ├── scrapegraph_page_worker.py
        ├── llm_json_worker.py
        ├── sample_schools.json
        ├── outputs_985_211/
        └── outputs_excel/
```

## 环境准备

建议使用 `uv`：

```bash
uv sync
uv run playwright install chromium
```

复制环境变量模板：

```bash
cp .env.example .env
```

然后填写 `.env`：

```bash
LLM_BASE_URL=http://127.0.0.1:3000/v1
LLM_API_KEY=sk-your_key
LLM_MODEL=qwen-turbo
LLM_MODEL_TOKENS=8192
LLM_TEMPERATURE=0
LLM_TIMEOUT=120
```

注意：不要把真实 `.env` 上传到 GitHub。

## 运行示例

小样本测试：

```bash
uv run --env-file .env python college_discovery_agent/scrapegraph_multiround_experiment/run_multiround_college_discovery.py
```

跑完整 985/211 清单：

```bash
uv run --env-file .env python college_discovery_agent/scrapegraph_multiround_experiment/run_multiround_college_discovery.py \
  --schools-file college_discovery_agent/schools_985_211.json \
  --output-dir college_discovery_agent/scrapegraph_multiround_experiment/outputs_985_211 \
  --max-rounds 5 \
  --top-next-pages 10 \
  --min-colleges-to-stop 5 \
  --scrapegraph-timeout 8 \
  --collect-timeout 70 \
  --llm-call-timeout 35 \
  --max-candidates 420
```

如果结果目录里已经有通过学校，想跳过它们：

```bash
uv run --env-file .env python college_discovery_agent/scrapegraph_multiround_experiment/run_multiround_college_discovery.py \
  --schools-file college_discovery_agent/schools_985_211.json \
  --output-dir college_discovery_agent/scrapegraph_multiround_experiment/outputs_985_211 \
  --max-rounds 5 \
  --top-next-pages 10 \
  --min-colleges-to-stop 5 \
  --scrapegraph-timeout 8 \
  --collect-timeout 70 \
  --llm-call-timeout 35 \
  --skip-existing-pass \
  --max-candidates 420
```

## 重新生成 Excel

仓库里已经包含生成好的 Excel。需要重新生成时运行：

```bash
uv run python scripts/export_json_to_excel.py \
  --output-dir college_discovery_agent/scrapegraph_multiround_experiment/outputs_985_211 \
  --schools-file college_discovery_agent/schools_985_211.json \
  --excel-file college_discovery_agent/scrapegraph_multiround_experiment/outputs_excel/985_211高校二级学院网址汇总.xlsx
```

## 重要参数

- `--schools-file`：学校清单 JSON。
- `--output-dir`：输出目录，每个学校一个 JSON。
- `--max-rounds`：每个学校最多点击/分析多少轮。
- `--top-next-pages`：每轮保留多少个下一跳候选。
- `--min-colleges-to-stop`：至少找到多少个学院链接才允许终止。
- `--scrapegraph-timeout`：ScrapeGraphAI 单页超时。
- `--collect-timeout`：Playwright 页面采集超时。
- `--llm-call-timeout`：单次 LLM 调用超时。
- `--skip-existing-pass`：跳过已有且通过的学校。
- `--overwrite`：强制重跑并覆盖结果。
- `--no-scrapegraph`：禁用 ScrapeGraphAI，只使用本地采集和 LLM 兜底。

## 说明

这一步的目标不是最终教师信息，而是为下一步“学院 -> 教师列表/教师主页”提供入口。全国高校官网结构差异很大，建议后续扩展时继续保留这种多轮导航和失败记录机制。
