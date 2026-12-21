# 15 SLM 任务解析批量缓存（`scripts/parse_tasks.py`）

> 状态：**已实现并完成 2 条 CPU 冒烟**（2026-12-18）；未做全量解析，不是 E1 准确率结论。
> 相关：[docs/08](08_SLM任务解析冒烟记录.md)（v0 失败模式）、[docs/04](04_实验设计与评测方案.md) §4（E5 SLM vs oracle）、[configs/slm_task_extraction_prompt.md](../configs/slm_task_extraction_prompt.md)（提示词/契约）。

## 1. 作用

`slm_parse_demo.py` 只做少量演示；`scripts/parse_tasks.py` 是它的批量、可续跑版本：

1. 读取 QA JSONL（默认 `datasets/derived/clevr_capability/qa_val_dev.jsonl`；只读，不改数据）；
2. 用本地 Qwen2.5-Instruct 生成 v0 JSON（`required_capabilities` / `steps` / `answer_type`）；
3. 每条结果带 `raw`、`parsed`、`json_parsed`、`contract_valid`、`pred_caps`、oracle `R`；
4. 与 CLEVR 程序 oracle 的 `R` 对比，输出：
   - `json_parse_rate`：成功抽出 JSON 对象的比例；
   - `contract_valid_rate`：JSON 对象 + v0 schema 校验通过的比例；
   - `capability_exact_match`（保守：要求 schema 合法且能力集合完全相同）；
   - 能力 micro P/R/F1 与逐能力 P/R/F1；
5. 按 `id` 续跑（默认 `--resume` 开），可随时中断；输出 JSONL + `metrics.json`。

## 2. 命令

```bash
cd ADTL
# CPU 小样本（本次实际跑的命令）
.venv/bin/python scripts/parse_tasks.py \
  --input datasets/derived/clevr_capability/qa_val_dev.jsonl \
  --limit 2 --batch-size 2 --max-new-tokens 96 --device cpu --dtype float32 \
  --out results/slm-parse/smoke-2/parse.jsonl \
  --metrics-out results/slm-parse/smoke-2/metrics.json

# 云 GPU 上的批量示例（未在 GPU 验证；1.5B 主模型 / 0.5B 轻量）
.venv-train/bin/python scripts/parse_tasks.py \
  --input datasets/derived/clevr_capability/qa_val_dev.jsonl \
  --model-dir models/slm/Qwen2.5-1.5B-Instruct \
  --device cuda --dtype auto --batch-size 16 \
  --out results/slm-parse/qwen1.5b-val-dev/parse.jsonl
```

- `--limit` / `--start` 取子集；`--no-resume` 重新跑；`--max-rows` 对超大文件做安全上限。
- 全量 697,304 条 QA 不建议在本地 CPU 跑；先在小样本上做 E1 SLM 对照，再决定是否上 GPU 批量解析/微调。

## 3. 本地冒烟结果（2026-12-18，Qwen2.5-0.5B，CPU）

- 输入：`qa_val_dev.jsonl` 前 2 条（`val:0`、`val:1`）；`max_new_tokens=96`；耗时各约 23 s。
- 结果：`json_parse_rate=1.0`，`contract_valid_rate=0.0`，`capability_exact_match=0.0`，`capability_micro_f1=0.75`。
- 具体：
  - `val:0` oracle `R=['shape','count']`，SLM 输出 `['shape']`（steps 里出现了 count 但 `required_capabilities` 漏报）；
  - `val:1` oracle `R=['color','shape','count']`，SLM 输出 `['color','shape']`（同样漏 count），且 `answer_type="exists"` 不在 v0 允许值 `existence` 内、steps 里 `capability="exists"` 也不合法。
- 这再次验证 [docs/08](08_SLM任务解析冒烟记录.md) 的结论：**0.5B + few-shot 的 JSON 可解析，但契约与语义都不可靠；不能把它当成可靠 R(t) 解析器**。E1/E5 必须报告 JSON 解析率、契约合法率、R exact/F1，并与 oracle/规则/1.5B/LoRA 对比。
- 日志/产物：`logs/slm-parse-smoke.log`、`results/slm-parse/smoke-2/parse.jsonl`、`results/slm-parse/smoke-2/metrics.json`。

## 4. 与 E1/E5 的关系

- **E5**：默认用 CLEVR 程序 oracle 作为计划/R 输入；`parse_tasks.py` 用于 `--r-source slm` 的对照实验（只解析问题，不替代程序执行器）。
- **E1**：SLM 准确率不是 E1 原生专家成绩；SLM 解析指标单独报告，不混入 per-expert accuracy。
- 提示词/契约若修改，需要同步 `configs/slm_task_extraction_prompt.md`、`scripts/slm_parse_demo.py` 与本脚本；本脚本直接复用 demo 的 `SYSTEM_PROMPT`/`extract_json`/`validate`，避免两份真相。
- 未完成：全量 QA 解析；1.5B 对比；LoRA/规则 baseline；把 SLM steps 编译为可执行程序（当前只做能力集合对照）。

## 5. 限制

- 本脚本只比较 `required_capabilities`，不评估 `steps` 的正确性/可执行性。
- `contract_valid` 是逐条 schema 校验，不保证计划可执行；`capability_exact_match` 采用保守口径（schema 不合法即不通过）。
- 本地冒烟只覆盖 2 条，不能代表总体；任何准确率数字都必须用指定 `--limit`/split 与固定 prompt 复跑。
- 未在 GPU 上实测 `--batch-size 16`/1.5B 路径；CUDA 生成显存与速度需云上校准。
