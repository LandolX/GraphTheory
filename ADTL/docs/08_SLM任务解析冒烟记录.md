# 08 SLM 任务语义提取冒烟记录（v0，本地 CPU）

> 目的：验证下载的 SLM（`Qwen/Qwen2.5-0.5B-Instruct`）能按 [configs/slm_task_extraction_prompt.md](../configs/slm_task_extraction_prompt.md) 的 v0 输出契约给出**语法合法**的 JSON，并如实记录其**语义错误**。
> 性质：**2 条示例级冒烟**，不是 E1 的准确率评测（没有 oracle 对照、样本极少）。E1 必须按 [docs/04](04_实验设计与评测方案.md) 对 CLEVR 程序 oracle $R^*(t)$ 做 exact-match/F1/计划执行评测，并比较 0.5B vs 1.5B、zero-shot vs LoRA、SLM vs 规则。

## 1. 设置

- 模型：`models/slm/Qwen2.5-0.5B-Instruct`（本地，fp32 CPU，greedy，`max_new_tokens=180`）。
- 环境：`.venv`（torch 2.2.2 / transformers 4.49.0）；`HF_HUB_OFFLINE=1`。
- 脚本：`scripts/slm_parse_demo.py`；提示词：`configs/slm_task_extraction_prompt.md`（system 中带 2 个 few-shot 示例）。
- 加载耗时 5.7 s；每条任务生成约 12–18 s（CPU）。
- 原始输出：`logs/slm_parse_demo.out`、`logs/slm_parse_demo_novel.out`、`logs/slm_parse_demo.json`、`logs/slm_parse_demo_novel.json`。

## 2. 结果 A：与 few-shot 示例相同的两条任务（**不作泛化证据**）

任务与提示词中的两个示例**完全相同**。模型逐字复现了示例 JSON（合法；`required_capabilities` 分别为 `[color,shape,spatial,count]` 与 `[color,spatial,shape]`）。
→ 这只说明"给示例能照抄"，**不能**说明它学会了语义提取。

## 3. 结果 B：两条未出现在提示词中的任务（真实冒烟）

### 任务 1

输入：`How many green spheres are behind the red cylinder?`

期望（按任务语义）：能力 `[color, shape, spatial, count]`；计划含 filter_color(green)、filter_shape(sphere)、relate(behind, red cylinder)、count()；answer_type=count。

模型输出（合法 JSON，节选）：

```json
{"required_capabilities":["color","shape","spatial"],
 "steps":[{"capability":"color","op":"filter_color","args":["green"]},
          {"capability":"shape","op":"filter_shape","args":["sphere"]},
          {"capability":"spatial","op":"relate","args":["behind","red cylinder"]},
          {"capability":"count","op":"count","args":[]}],
 "answer_type":"count"}
```

问题：**`required_capabilities` 漏了 `count`**，但 `steps` 里有 `count()`、`answer_type` 也是 `count`——能力集合与计划/Z 内部不一致。

### 任务 2

输入：`What color is the blue sphere to the left of the red cube?`

期望：能力 `[color, shape, spatial]`；计划含 filter_color(blue)、filter_shape(sphere)、relate(left_of, red cube)、query_color()；answer_type=color。

模型输出（合法 JSON，节选）：

```json
{"required_capabilities":["color","spatial"],
 "steps":[{"capability":"color","op":"filter_color","args":["blue"]},
          {"capability":"spatial","op":"relate","args":["left_of","the red cube"]},
          {"capability":"color","op":"filter_color","args":["red"]},
          {"capability":"spatial","op":"relate","args":["left_of","the blue sphere"]},
          {"capability":"count","op":"count","args":[]}],
 "answer_type":"color"}
```

问题：**漏了 `shape`**；`steps` 出现与查询无关的追加步骤（再过滤 red、再 relate left_of blue sphere、最后 count），执行语义错误。

## 4. 结论（必须写进实验记录与论文）

1. **0.5B + few-shot 提示**能产出**合法 JSON**，但在 2 条未见任务上出现**语义错误**（漏能力、计划与能力不一致、计划冗余/错误），不能当作可靠的 $R(t)$ 解析器直接用于控制器条件化。
2. 这印证了 `docs/04` 的设计要求：必须用 **CLEVR 程序 oracle $R^*(t)$** 对照，报告 JSON 合法率、能力集合 exact-match/F1、计划执行成功率；并做 **规则/关键词 baseline、0.5B vs 1.5B、zero-shot vs few-shot vs LoRA** 的对比。若 SLM 相对规则/oracle 无增益，按 `docs/03` 的纪律不能把 SLM 当贡献。
3. 可能的改进（**均未在本轮验证**）：
   - 使用 1.5B（已下载但未在本任务上测）；
   - LoRA 微调（用 CLEVR 程序映射自动生成 $R(t)$/计划监督，见 `docs/04`）；
   - 结构化约束/JSON schema 约束解码、输出校验与重试（用程序/规则回退）；
   - 让 SLM 只输出 $R(t)$（更稳），计划由规则/程序生成（`docs/02` 的 P1 选项）。
4. 下一轮（GPU/E1）必须把该冒烟扩展成正式评测；本文件只记录"现在能跑 + 现在会错"，不给出准确率数字。
