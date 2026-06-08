# ScrapeGraphAI Multi-Round College Discovery

实验目标：给定学校官网，让 ScrapeGraphAI 在多轮导航中寻找该校二级学院、学部、系、书院等院系单位官网链接。

每轮做三件事：

1. 对当前 URL 运行 ScrapeGraphAI，抽取当前页上的学院官网链接和下一步候选入口页。
2. 用 LangChain LLM 判断当前结果是否已经像一个可信的二级学院列表。
3. 如果不够可信，就选择最值得点击的下一页，直到达到 `--max-rounds`。

流程控制使用 LangGraph。最终每所学校只输出一个 JSON 文件，内容是二级学院链接列表：

```json
[
  {
    "college_name": "计算机学院",
    "url": "https://example.edu.cn/"
  }
]
```

运行 5 所学校测试：

```bash
uv run --env-file .env python college_discovery_agent/scrapegraph_multiround_experiment/run_multiround_college_discovery.py
```

常用参数：

```bash
uv run --env-file .env python college_discovery_agent/scrapegraph_multiround_experiment/run_multiround_college_discovery.py \
  --schools-file college_discovery_agent/scrapegraph_multiround_experiment/sample_schools.json \
  --output-dir college_discovery_agent/scrapegraph_multiround_experiment/outputs \
  --max-rounds 5 \
  --min-colleges-to-stop 5 \
  --scrapegraph-timeout 90
```
