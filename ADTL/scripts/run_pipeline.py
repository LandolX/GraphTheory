#!/usr/bin/env python3
"""按 YAML 顺序执行 GPU 阶段命令（可续跑 / 可 dry-run / 日志与状态留痕）。

这是 Lead 用来把“环境验证 → E1 → E2 → E3 → E4 → E5”串起来的**薄编排器**：
不实现训练/评测，只负责按序调用各阶段脚本，并把每条命令的退出码、耗时、
日志路径写入状态文件。具体命令/参数以各脚本 `--help` 为准；配置文件在
`configs/pipeline/`。

配置格式（schema_version=1）::

    schema_version: 1
    name: adtl-mvp-gpu
    python: .venv-train/bin/python          # 可用 {python} 占位；相对 ADTL 根
    log_dir: logs/pipeline/adtl-mvp-gpu
    stop_on_error: true
    jobs:
      - id: verify_env
        command: "{python} scripts/env/verify_train_env.py --load-models"
        outputs:
          - logs/env-train-cloud-probe.log
      - id: e3
        for_each:
          method: [path, star, chain, cycle, random, complete]
        id_template: "e3-{method}-s0"
        command: "{python} scripts/train_distill.py --method {method} --seed 0 ..."
        outputs:
          - results/e3/seed0/{method}/metrics.json

`for_each` 的键值做笛卡尔积，值替换到 `id_template` 与 `command`；最终 job id 必须
唯一。`outputs` 只用于**完成判定**（全部存在才跳过）；没有 outputs 的 job 用
状态文件里的成功记录 + command 未变化判定。`--force` 强制重跑；`--dry-run`
只打印/写状态计划，不执行。

示例::

    .venv-train/bin/python scripts/run_pipeline.py \
        --config configs/pipeline/mvp_gpu.yaml --dry-run
    .venv-train/bin/python scripts/run_pipeline.py \
        --config configs/pipeline/mvp_gpu.yaml --from e1 --until e4
"""
from __future__ import annotations

import argparse
import itertools
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adtl.config import load_yaml  # noqa: E402


def _abs(path_str: str | Path) -> Path:
    p = Path(path_str)
    return p if p.is_absolute() else (ROOT / p)


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def expand_jobs(config: dict) -> list[dict[str, Any]]:
    raw_jobs = config.get("jobs") or []
    jobs: list[dict[str, Any]] = []
    for raw in raw_jobs:
        job = dict(raw)
        grid = job.pop("for_each", None)
        if not grid:
            jobs.append(job)
            continue
        keys = list(grid.keys())
        for combo_values in itertools.product(*(list(grid[k]) for k in keys)):
            combo = dict(zip(keys, combo_values))
            item = dict(job)
            for k, v in combo.items():
                item[k] = v
            template = item.get("id_template") or ("-".join(f"{{{k}}}" for k in keys))
            item["id"] = template.format(**combo)
            item.pop("id_template", None)
            jobs.append(item)
    seen: set[str] = set()
    for job in jobs:
        job_id = str(job.get("id") or "")
        if not job_id:
            raise ValueError(f"job 缺少 id: {job}")
        if job_id in seen:
            raise ValueError(f"job id 重复: {job_id}")
        seen.add(job_id)
        if "command" not in job:
            raise ValueError(f"job {job_id} 缺少 command")
    return jobs


def render(job: dict, python: str) -> tuple[str, list[Path]]:
    mapping = {k: v for k, v in job.items() if k not in ("outputs", "command", "id")}
    mapping["python"] = python
    try:
        command = str(job["command"]).format_map(mapping)
    except KeyError as exc:
        raise ValueError(f"job {job.get('id')}: command 中未知占位符 {exc}") from exc
    outputs = []
    for out in job.get("outputs") or []:
        try:
            outputs.append(_abs(str(out).format_map(mapping)))
        except KeyError as exc:
            raise ValueError(f"job {job.get('id')}: outputs 中未知占位符 {exc}") from exc
    return command, outputs


def _load_state(path: Path) -> dict:
    if path.is_file():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {"jobs": {}}
    return {"jobs": {}}


def _save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _complete(entry: dict | None, command: str, outputs: Iterable[Path]) -> bool:
    if not entry or entry.get("status") != "ok" or entry.get("command") != command:
        return False
    outs = list(outputs)
    if outs:
        return all(p.exists() for p in outs)
    return True


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="ADTL GPU 阶段命令编排器（顺序执行/可续跑）")
    ap.add_argument("--config", required=True)
    ap.add_argument("--dry-run", action="store_true", help="只列出将要执行的命令，不执行")
    ap.add_argument("--force", action="store_true", help="忽略已有成功记录/输出，全部重跑")
    ap.add_argument("--only", default=None, help="逗号分隔的 job id（精确匹配）")
    ap.add_argument("--from", dest="start", default=None, help="从某个 job id 开始")
    ap.add_argument("--until", dest="end", default=None, help="到某个 job id 结束（含）")
    ap.add_argument("--continue-on-error", action="store_true")
    ap.add_argument("--max-jobs", type=int, default=0, help="本次最多执行 N 个未完成 job；0=不限")
    ap.add_argument("--list", action="store_true", help="列出 job 后退出")
    ap.add_argument("--state", default=None, help="状态文件（默认 results/pipeline/<name>/state.json）")
    ap.add_argument("--log-dir", default=None, help="覆盖配置中的 log_dir")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    config_path = _abs(args.config)
    config = load_yaml(config_path)
    name = str(config.get("name") or config_path.stem)
    python = str(config.get("python") or sys.executable)
    if not Path(python).is_absolute():
        python = str(_abs(python))
    log_dir = _abs(args.log_dir or config.get("log_dir") or f"logs/pipeline/{name}")
    state_path = _abs(args.state or f"results/pipeline/{name}/state.json")
    state = _load_state(state_path)
    jobs = expand_jobs(config)
    ids = [j["id"] for j in jobs]
    if args.list:
        for j in jobs:
            print(j["id"] + "\t" + str(j.get("description") or ""))
        return 0

    # 过滤：only > from/until
    selected = jobs
    if args.only:
        wanted = [x.strip() for x in args.only.split(",") if x.strip()]
        unknown = [x for x in wanted if x not in ids]
        if unknown:
            print(f"ERROR: --only 未知 job: {unknown}", file=sys.stderr)
            return 2
        selected = [j for j in jobs if j["id"] in wanted]
    else:
        if args.start:
            if args.start not in ids:
                print(f"ERROR: --from 未知 job: {args.start}", file=sys.stderr)
                return 2
            selected = [j for j in selected if ids.index(j["id"]) >= ids.index(args.start)]
        if args.end:
            if args.end not in ids:
                print(f"ERROR: --until 未知 job: {args.end}", file=sys.stderr)
                return 2
            selected = [j for j in selected if ids.index(j["id"]) <= ids.index(args.end)]

    log_dir.mkdir(parents=True, exist_ok=True)
    executed = 0
    failed = 0
    print(f"[pipeline] name={name} config={config_path} jobs={len(selected)}/{len(jobs)} dry_run={args.dry_run}")
    for job in selected:
        job_id = job["id"]
        command, outputs = render(job, python)
        entry = state["jobs"].get(job_id)
        if not args.force and _complete(entry, command, outputs):
            print(f"[skip] {job_id} (已完成；--force 重跑)")
            continue
        if args.dry_run:
            print(f"[dry-run] {job_id}: {command}")
            if outputs:
                print("          outputs: " + ", ".join(str(p) for p in outputs))
            continue
        if args.max_jobs and executed >= args.max_jobs:
            print(f"[stop] 达到 --max-jobs={args.max_jobs}，剩余 job 留待下次")
            break
        log_path = log_dir / f"{job_id}.log"
        started = time.time()
        print(f"[run] {job_id} -> {log_path}")
        with open(log_path, "w", encoding="utf-8") as handle:
            proc = subprocess.run(command, shell=True, cwd=str(ROOT), stdout=handle, stderr=subprocess.STDOUT)
        elapsed = round(time.time() - started, 2)
        status = "ok" if proc.returncode == 0 else "failed"
        state["jobs"][job_id] = {
            "status": status,
            "returncode": proc.returncode,
            "command": command,
            "log": str(log_path),
            "started_at": started,
            "elapsed_seconds": elapsed,
            "finished_at": now_iso(),
        }
        _save_state(state_path, state)
        executed += 1
        print(f"[{status}] {job_id} rc={proc.returncode} elapsed={elapsed}s")
        if status != "ok":
            failed += 1
            if not (args.continue_on_error or not config.get("stop_on_error", True)):
                break
    state["updated_at"] = now_iso()
    state["config"] = str(config_path)
    if not args.dry_run:
        _save_state(state_path, state)
    print(f"[pipeline] executed={executed} failed={failed} state={state_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
