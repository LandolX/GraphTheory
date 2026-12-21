"""E6 ablation matrix + run manifest builder (default dry-run).

The matrix is derived from the real CLIs in this repository.  Every executable
entry is validated against the script's actual ``--help`` output before a
command is emitted; entries whose CLI/flags have not landed are kept in the
manifest as ``blocked``/``pending`` with ``command: null`` (never a fabricated
command).  The nine pre-registered E3/E4/E5 ablations and the pending ones are
listed in ``docs/18_E6统计与消融.md``.

Status semantics
----------------
ready
    Script exists, all flags in the command are present in ``script --help``,
    and no required implementation file is missing.  Prerequisite artifacts
    may still be missing now (recorded in ``prerequisites_missing`` and checked
    again before execution).
blocked
    Script or required implementation file is missing, or a flag failed the
    --help audit.  ``command`` is null when the script/flags are unavailable;
    it is kept (with ``blocked_reason``) when only an implementation dependency
    such as the E3 topology env is missing.
pending
    The dimension has no executable CLI yet (e.g. one-to-one relaxation,
    directed edges, detector front-end, OOD split).  No command.
final_only
    Final val-test entry (not for tuning).  Run once after decisions are locked.

Usage (from ADTL root):
    .venv/bin/python scripts/run_ablations.py            # dry-run -> results/e6-smoke/ablation_manifest.json
    .venv/bin/python scripts/run_ablations.py --execute  # serial, resumable (state JSON)
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

ADTL_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_SEEDS = (0, 1, 2)  # 主 runbook: E3/E4/E5 seeds 0,1,2; override with --seeds 0,1,2,3,4 when budget allows
MEDIUM_NODES = ("A-color-medium", "B-shape-medium", "C-spatial-medium", "D-count-medium")
CAPS = ("color", "shape", "spatial", "count")
REPRESENTATIVES = ",".join(f"{c}={n}" for c, n in zip(CAPS, MEDIUM_NODES))
DEFAULT_RESULTS_ROOT = "results"
E1_POOL = "checkpoints/expert_pool/e1-seed0/manifest.json"
E1_CKPT_ROOT = "checkpoints/e1/seed0"
E5_MAIN_POOL = "checkpoints/expert_pool/e5-main-seed{seed}/manifest.json"
E5_NONE_POOL = E1_POOL  # no-distillation baseline pool (E1 seed0 only)

# Profiles: "main" is the GPU formal-run profile; "smoke" preserves the local
# smoke defaults (small probe/state/eval/episode budgets).  Every command in the
# matrix spells the profile flags out explicitly; nothing relies on script
# defaults.
PROFILE_NAMES = ("main", "smoke")
PROFILES: dict[str, dict[str, Any]] = {
    "main": {
        "name": "main",
        "description": "GPU formal-run profile: shared E3/E4 env + E2 capacity probe; exhaustive is a separate reduced-env optional group.",
        "E3": {
            "support_k": 4, "probe_limit": 256, "state_limit": 128, "kd_steps": 100,
            "batch_size": 16, "eval_limit": 512, "episode_seed": "seed",
            "budget": 4, "rounds": 4, "scope": "head", "kd_weight": 1.0,
        },
        "E4": {
            "support_k": 4, "probe_limit": 256, "state_limit": 128, "kd_steps": 100,
            "final_limit": 64, "episodes": 32, "eval_episodes": 4, "hidden": 32,
            "search_plans": 16, "bc_episodes": 16, "bc_epochs": 20,
            "budget": 4, "rounds": 4, "kd_weight": 1.0,
        },
        "E2_capacity": {
            "probe_limit": 256, "kd_steps": 100, "batch_size": 16, "eval_limit": 512,
            "support_k": 0, "kd_weight": 1.0, "support_weight": 1.0,
        },
        "E4_exhaustive_reduced": {
            "support_k": 4, "probe_limit": 32, "state_limit": 32, "kd_steps": 8,
            "final_limit": 32, "episodes": 1, "eval_episodes": 1, "hidden": 32,
            "max_exhaustive_plans": 200, "budget": 4, "rounds": 4, "kd_weight": 1.0,
        },
        "notes": [
            "Unified E3/E4 env: --support-k 4 --probe-limit 256 --state-limit 128 --kd-steps 100 --batch-size 16 (E4 has no --batch-size; its equivalent flags are listed under E4).",
            "E3: --episode-seed <S> (same as --seed) and --eval-limit 512; budget=4, rounds=4, scope=head.",
            "E4: --final-limit 64 --episodes 32 --eval-episodes 4 --hidden 32; suggested --search-plans 16 --bc-episodes 16 --bc-epochs 20.",
            "E4 episodes=32 is a main-profile starting point; GPU pilot should calibrate it (may raise for RL).",
            "E2 capacity probe: --probe-limit 256 --kd-steps 100 --batch-size 16 --eval-limit 512 (+ explicit support-k 0, kd-weight 1.0, support-weight 1.0).",
            "E4 exhaustive is tier=optional with reduced env (probe 32/kd 8/state 32/eval-episodes 1/max-exhaustive 200; final-limit 32); NOT directly comparable with main. full 500/2000-plan enumeration is never in core.",
        ],
    },
    "smoke": {
        "name": "smoke",
        "description": "Local smoke profile (script-default-sized budgets; NOT for GPU formal runs).",
        "E3": {
            "support_k": 4, "probe_limit": 8, "state_limit": 8, "kd_steps": 1,
            "batch_size": 4, "eval_limit": 16, "episode_seed": 0,
            "budget": 4, "rounds": 4, "scope": "head", "kd_weight": 1.0,
        },
        "E4": {
            "support_k": 4, "probe_limit": 8, "state_limit": 16, "kd_steps": 1,
            "final_limit": 16, "episodes": 8, "eval_episodes": 4, "hidden": 32,
            "search_plans": 16, "bc_episodes": 8, "bc_epochs": 20,
            "budget": 4, "rounds": 4, "kd_weight": 1.0,
        },
        "E2_capacity": {
            "probe_limit": 8, "kd_steps": 1, "batch_size": 4, "eval_limit": 16,
            "support_k": 0, "kd_weight": 1.0, "support_weight": 1.0,
        },
        "E4_exhaustive_reduced": {
            "support_k": 4, "probe_limit": 8, "state_limit": 16, "kd_steps": 1,
            "final_limit": 16, "episodes": 4, "eval_episodes": 4, "hidden": 32,
            "max_exhaustive_plans": 200, "budget": 4, "rounds": 4, "kd_weight": 1.0,
        },
        "notes": ["Smoke profile reproduces pre-main-profile budgets; use only for local pipeline smoke/tests."],
    },
}


def get_profile(name: str) -> dict[str, Any]:
    if name not in PROFILES:
        raise ValueError(f"unknown profile {name!r}; choices: {', '.join(PROFILE_NAMES)}")
    return PROFILES[name]

__all__ = [
    "PROFILES",
    "PROFILE_NAMES",
    "get_profile",
    "parse_help_flags",
    "audit_script",
    "validate_args",
    "build_matrix",
    "write_manifest",
    "execute_entries",
    "load_state",
    "save_state",
]


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# CLI auditing
# ---------------------------------------------------------------------------


def parse_help_flags(help_text: str) -> list[str]:
    """Extract ``--flag`` tokens from argparse help output (sorted)."""
    flags = set(re.findall(r"--[A-Za-z][A-Za-z0-9_-]*", help_text or ""))
    return sorted(flags)


def audit_script(
    root: Path, script: str, *, python: str = sys.executable, timeout: float = 180.0
) -> dict[str, Any]:
    """Run ``script --help`` and record its flags (cached by caller)."""
    path = root / script
    out: dict[str, Any] = {
        "script": script,
        "exists": path.is_file(),
        "flags": [],
        "help_exit_code": None,
        "error": None,
    }
    if not out["exists"]:
        return out
    try:
        proc = subprocess.run(
            [python, str(path), "--help"],
            cwd=str(root),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        out["help_exit_code"] = int(proc.returncode)
        txt = (proc.stdout or "") + "\n" + (proc.stderr or "")
        out["flags"] = parse_help_flags(txt)
        if proc.returncode != 0 and not out["flags"]:
            out["error"] = f"help exited {proc.returncode}: {(proc.stderr or '')[:200]}"
    except subprocess.TimeoutExpired:
        out["error"] = f"help timed out after {timeout}s"
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


def validate_args(args: Sequence[str], flags: Iterable[str]) -> dict[str, Any]:
    """Check every ``--flag`` in ``args`` exists in the audited flag set.

    Values are skipped; ``--flag=value`` is supported.  Positional tokens are
    not validated (commands here only use flags).  Returns
    ``{"ok": bool, "unknown_flags": [...], "n_flags": int}``.
    """
    known = set(flags)
    unknown: list[str] = []
    n = 0
    for tok in args:
        if not isinstance(tok, str) or not tok.startswith("--") or tok == "--":
            continue
        n += 1
        name = tok.split("=", 1)[0]
        if name not in known:
            unknown.append(name)
    return {"ok": not unknown, "unknown_flags": sorted(set(unknown)), "n_flags": n}


# ---------------------------------------------------------------------------
# Entry construction helpers
# ---------------------------------------------------------------------------


class _Builder:
    def __init__(self, root: Path, results_root: str, seeds: Sequence[int]):
        self.root = root
        self.results_root = results_root.rstrip("/")
        self.seeds = list(seeds)
        self.entries: list[dict[str, Any]] = []
        self._ids: set[str] = set()

    def rpath(self, *parts: str) -> str:
        return "/".join([self.results_root, *[p.strip("/") for p in parts]])

    def add(
        self,
        entry_id: str,
        *,
        dimension: str,
        description: str,
        script: str | None,
        args: Sequence[str] | None,
        seed: int | None,
        outputs: Sequence[str] = (),
        depends_on: Sequence[str] = (),
        prerequisites: Sequence[str] = (),
        requires_scripts: Sequence[str] = (),
        notes: str = "",
        family: str = "",
        final_only: bool = False,
        mock_only: bool = False,
        manual_status: str | None = None,
        manual_reason: str | None = None,
        pending_notes: str = "",
        optional: bool = False,
    ) -> str:
        if entry_id in self._ids:
            raise ValueError(f"duplicate ablation entry id: {entry_id}")
        self._ids.add(entry_id)
        self.entries.append(
            {
                "id": entry_id,
                "dimension": dimension,
                "family": family or dimension,
                "description": description,
                "script": script,
                "args": list(args) if args is not None else None,
                "seed": seed,
                "outputs": list(outputs),
                "depends_on": list(depends_on),
                "prerequisites": list(prerequisites),
                "requires_scripts": list(requires_scripts),
                "notes": notes,
                "final_only": bool(final_only),
                "mock_only": bool(mock_only),
                "manual_status": manual_status,
                "manual_reason": manual_reason,
                "pending_notes": pending_notes,
                "seeds": [] if seed is None else [seed],
                "optional": bool(optional),
            }
        )
        return entry_id

    def add_per_seed(
        self,
        base_id: str,
        *,
        dimension: str,
        description: str,
        script: str | None,
        args_fn: Callable[[int], Sequence[str]] | None,
        outputs_fn: Callable[[int], Sequence[str]] | None = None,
        depends_fn: Callable[[int], Sequence[str]] | None = None,
        prerequisites_fn: Callable[[int], Sequence[str]] | None = None,
        requires_scripts: Sequence[str] = (),
        notes: str = "",
        family: str = "",
        final_only: bool = False,
        mock_only: bool = False,
        manual_status: str | None = None,
        manual_reason: str | None = None,
        pending_notes: str = "",
        seeds: Sequence[int] | None = None,
        optional: bool = False,
    ) -> list[str]:
        ids = []
        for s in self.seeds if seeds is None else seeds:
            ids.append(
                self.add(
                    f"{base_id}-s{s}",
                    dimension=dimension,
                    description=description,
                    script=script,
                    args=args_fn(s) if args_fn is not None else None,
                    seed=s,
                    outputs=outputs_fn(s) if outputs_fn else (),
                    depends_on=depends_fn(s) if depends_fn else (),
                    prerequisites=prerequisites_fn(s) if prerequisites_fn else (),
                    requires_scripts=requires_scripts,
                    notes=notes,
                    family=family,
                    final_only=final_only,
                    mock_only=mock_only,
                    manual_status=manual_status,
                    manual_reason=manual_reason,
                    pending_notes=pending_notes,
                    optional=optional,
                )
            )
        return ids


# ---------------------------------------------------------------------------
# Matrix definition
# ---------------------------------------------------------------------------


def _e1_ckpt(root: Path, node: str, seed: int = 0) -> str:
    # Main runbook: E1 is trained once with seed 0 (12-node pool); downstream
    # seeds vary support/episode/probe/controller/RL sampling, not E1 training.
    return f"{E1_CKPT_ROOT}/{node}/model.pt"


def _build_entries(
    b: _Builder, root: Path, *, include_final: bool = True, profile: str = "main", seeds: Sequence[int] = DEFAULT_SEEDS
) -> None:
    S = list(seeds)
    P = get_profile(profile)
    E3P = P["E3"]
    E4P = P["E4"]
    E2CAP = P["E2_capacity"]
    # ----- E2: K-shot / capacity / KD mechanism (E1/E2 CLIs are landed) -----
    src_ckpt = lambda s: _e1_ckpt(root, "A-color-small", 0)
    tgt_ckpt = lambda s: _e1_ckpt(root, "B-shape-small", 0)

    for K in (1, 2, 4, 8, 16):
        b.add_per_seed(
            f"E2-K{K}",
            dimension="K_shot_probe",
            family="E2_adapt",
            description=f"K-shot K={K}: A-color-small → shape capability (head scope, 5 seeds)",
            script="scripts/train_adapt.py",
            args_fn=lambda s, K=K: [
                "--checkpoint", src_ckpt(s),
                "--capability", "shape",
                "--K", str(K),
                "--episode-seed", str(s),
                "--train-seed", str(s),
                "--train-scope", "head",
                "--device", "cuda",
                "--out-dir", f"checkpoints/e2/kshot/A2shape-K{K}-s{s}",
                "--metrics-dir", b.rpath("e2", "kshot", f"A2shape-K{K}-s{s}"),
            ],
            outputs_fn=lambda s, K=K: [b.rpath("e2", "kshot", f"A2shape-K{K}-s{s}") + "/metrics.json"],
            prerequisites_fn=lambda s: [src_ckpt(s), E1_POOL],
            notes="E2: checkpoint fixed at E1 seed0; --episode-seed S + --train-seed S vary the support episode/optimization seed.",
        )
    for scope in ("adapter", "full"):
        b.add_per_seed(
            f"E2-scope-{scope}",
            dimension="K_shot_probe",
            family="E2_adapt",
            description=f"Trainable scope {scope} at K=4, target shape (head covered by E2-K4)",
            script="scripts/train_adapt.py",
            args_fn=lambda s, scope=scope: [
                "--checkpoint", src_ckpt(s),
                "--capability", "shape",
                "--K", "4",
                "--episode-seed", str(s),
                "--train-seed", str(s),
                "--train-scope", scope,
                "--device", "cuda",
                "--out-dir", f"checkpoints/e2/kshot/A2shape-K4-scope-{scope}-s{s}",
                "--metrics-dir", b.rpath("e2", "kshot", f"A2shape-K4-scope-{scope}-s{s}"),
            ],
            outputs_fn=lambda s, scope=scope: [b.rpath("e2", "kshot", f"A2shape-K4-scope-{scope}-s{s}") + "/metrics.json"],
            prerequisites_fn=lambda s: [src_ckpt(s), E1_POOL],
        )
    b.add_per_seed(
        "E2-kd",
        dimension="distillation_mechanism",
        family="E2_adapt",
        description="E2 target-KD mechanism: A-color-small (student) ← B-shape-small (teacher) at K=4 (--kd-teacher/--kd-weight)",
        script="scripts/train_adapt.py",
        args_fn=lambda s: [
            "--checkpoint", src_ckpt(s),
            "--capability", "shape",
            "--K", "4",
            "--episode-seed", str(s),
            "--train-seed", str(s),
            "--train-scope", "head",
            "--kd-teacher", tgt_ckpt(s),
            "--kd-weight", "0.5",
            "--device", "cuda",
            "--out-dir", f"checkpoints/e2/kshot/A2shape-K4-kd-s{s}",
            "--metrics-dir", b.rpath("e2", "kshot", f"A2shape-K4-kd-s{s}"),
        ],
        outputs_fn=lambda s: [b.rpath("e2", "kshot", f"A2shape-K4-kd-s{s}") + "/metrics.json"],
        prerequisites_fn=lambda s: [src_ckpt(s), tgt_ckpt(s), E1_POOL],
        notes="Teacher checkpoint is a real capability teacher (B-shape-small E1 checkpoint).",
    )

    # E2 capacity probe (same-domain teacher→student; 3 scopes; E1 seed0 pool)
    for scope in ("head", "adapter", "full"):
        b.add_per_seed(
            f"E2-capacity-{scope}",
            dimension="K_shot_probe",
            family="E2_capacity",
            description=f"E2 capacity probe: A-color-large → A-color-small ({scope}) from e1-seed0 pool",
            script="scripts/capacity_probe.py",
            args_fn=lambda s, scope=scope: [
                "--expert-pool", E1_POOL,
                "--teacher-node", "A-color-large",
                "--student-node", "A-color-small",
                "--student-scope", scope,
                "--probe-limit", str(E2CAP["probe_limit"]),
                "--kd-steps", str(E2CAP["kd_steps"]),
                "--batch-size", str(E2CAP["batch_size"]),
                "--eval-limit", str(E2CAP["eval_limit"]),
                "--support-k", str(E2CAP["support_k"]),
                "--kd-weight", str(E2CAP["kd_weight"]),
                "--support-weight", str(E2CAP["support_weight"]),
                "--seed", str(s),
                "--device", "cuda",
                "--output-dir", b.rpath("e2", "capacity", f"seed-{s}", scope),
            ],
            outputs_fn=lambda s, scope=scope: [b.rpath("e2", "capacity", f"seed-{s}", scope) + "/metrics.json"],
            prerequisites_fn=lambda s: [E1_POOL],
            notes=f"Capacity probe profile flags explicit: probe={E2CAP['probe_limit']}, kd_steps={E2CAP['kd_steps']}, batch={E2CAP['batch_size']}, eval_limit={E2CAP['eval_limit']}, support-k={E2CAP['support_k']} (pure probe KD).",
        )

    # ----- E4: controller algorithms + constraints (train_controller.py + E3 topology env landed) -----
    e3_dep = ("scripts/train_distill.py", "src/adtl/topology/env.py")
    pool = lambda s: E1_POOL
    e4_out = lambda s, *parts: b.rpath("e4", f"seed{s}", *parts)

    def e4_args(
        s: int,
        algo: str,
        out_dir: str,
        *,
        env_profile: Mapping[str, Any],
        variant: str | None = None,
        B: int | None = None,
        T: int | None = None,
        episodes: int | None = None,
        eval_episodes: int | None = None,
        hidden: int | None = None,
        state_limit: int | None = None,
        final_limit: int | None = None,
        probe_limit: int | None = None,
        kd_steps: int | None = None,
        support_k: int | None = None,
        kd_weight: float | None = None,
        search_plans: int | None = None,
        bc_episodes: int | None = None,
        bc_epochs: int | None = None,
        connectivity: str | None = None,
        reuse: str | None = None,
        max_exhaustive_plans: int | None = None,
        export_plan: bool = True,
        export_plan_path: str | None = None,
    ) -> list[str]:
        p = env_profile

        def pick(v: Any, key: str, default: Any = None) -> Any:
            return v if v is not None else p.get(key, default)

        a = [
            "--env", "topology",
            "--expert-pool", pool(s),
            "--algo", algo,
            "--budget", str(pick(B, "budget", 4)),
            "--rounds", str(pick(T, "rounds", 4)),
            "--required", "all4",
            "--episodes", str(pick(episodes, "episodes", 8)),
            "--eval-episodes", str(pick(eval_episodes, "eval_episodes", 4)),
            "--hidden", str(pick(hidden, "hidden", 32)),
            "--seed", str(s),
            "--device", "cuda",
            "--state-limit", str(pick(state_limit, "state_limit", 16)),
            "--final-limit", str(pick(final_limit, "final_limit", 16)),
            "--probe-limit", str(pick(probe_limit, "probe_limit", 8)),
            "--kd-steps", str(pick(kd_steps, "kd_steps", 1)),
            "--support-k", str(pick(support_k, "support_k", 4)),
            "--kd-weight", str(pick(kd_weight, "kd_weight", 1.0)),
        ]
        sp = pick(search_plans, "search_plans", None)
        if sp is not None:
            a += ["--search-plans", str(sp)]
        bce = pick(bc_episodes, "bc_episodes", None)
        if bce is not None:
            a += ["--bc-episodes", str(bce)]
        bce2 = pick(bc_epochs, "bc_epochs", None)
        if bce2 is not None:
            a += ["--bc-epochs", str(bce2)]
        me = pick(max_exhaustive_plans, "max_exhaustive_plans", None)
        if me is not None:
            a += ["--max-exhaustive-plans", str(me)]
        if connectivity:
            a += ["--connectivity", connectivity]
        if reuse:
            a += ["--reuse", reuse]
        if variant:
            a += ["--variant", variant]
        if export_plan:
            # train_controller writes plan.json to --export-plan verbatim (single
            # --algo); --output-dir gets an automatic <algo> subdirectory.
            a += ["--export-plan", export_plan_path or f"{out_dir}/plan.json"]
        a += ["--output-dir", out_dir]
        return a

    def e4_outputs(algo: str, out_root: str, plan_path: str | None = None) -> list[str]:
        """Actual E4 files: <output-dir>/<algo>/metrics.json + plan path.

        ``out_root`` is the value passed to --output-dir (seed dir for main;
        ablation label dir for ablations); train_controller always appends
        ``<algo>`` for metrics/episodes/plan_best, while --export-plan is
        written verbatim to ``plan_path`` (defaults to ``out_root/plan.json``).
        """
        return [f"{out_root}/{algo}/metrics.json", plan_path or f"{out_root}/plan.json"]

    # Main controller/baseline algorithms (core). PPO is the pre-registered
    # "ours"; every entry exports plan.json for E3 --plan-file final distillation.
    algo_e4 = ("random", "greedy", "search", "bc", "mlp-greedy", "gnn-greedy", "reinforce", "ppo")
    for algo in algo_e4:
        b.add_per_seed(
            f"E4-{algo}",
            dimension="controller_algorithm",
            family="E4_controller",
            description=f"E4 controller/baseline algo={algo} (topology env, main profile, B=4, T=4, required=all4, seeds 0,1,2)",
            script="scripts/train_controller.py",
            args_fn=lambda s, algo=algo: e4_args(
                s, algo, e4_out(s), env_profile=E4P, export_plan=True,
                export_plan_path=e4_out(s, algo, "plan.json"),
            ),
            outputs_fn=lambda s, algo=algo: e4_outputs(algo, e4_out(s), e4_out(s, algo, "plan.json")),
            prerequisites_fn=lambda s: [pool(s)],
            requires_scripts=e3_dep,
            notes="Main E4 comparison; baseline = greedy (Analyze-E4). PPO plan.json is used by E3 --plan-file final distillation. episodes=32 main-profile starting point (GPU pilot may raise).",
        )
    # connectivity / reuse
    for label, dim, kv in (
        ("connectivity-none", "connectivity", {"connectivity": "none"}),
        ("reuse-forbid", "edge_reuse", {"reuse": "forbid"}),
    ):
        b.add_per_seed(
            f"E4-ppo-{label}",
            dimension=dim,
            family="E4_ablation",
            description=f"E4 ppo with {label} (main profile, B=4, T=4, seeds 0,1,2)",
            script="scripts/train_controller.py",
            args_fn=lambda s, label=label, kv=kv: e4_args(
                s, "ppo", e4_out(s, "ablate", label), env_profile=E4P, variant=f"ppo-{label}", **kv
            ),
            outputs_fn=lambda s, label=label: e4_outputs("ppo", e4_out(s, "ablate", label)),
            prerequisites_fn=lambda s: [pool(s)],
            requires_scripts=e3_dep,
        )
    # B/T sweep (ppo)
    for B, T in ((3, 4), (4, 2), (4, 6), (6, 4)):
        b.add_per_seed(
            f"E4-ppo-B{B}-T{T}",
            dimension="B_T_budget_rounds",
            family="E4_ablation",
            description=f"E4 ppo budget B={B}, rounds T={T} (main profile, seeds 0,1,2)",
            script="scripts/train_controller.py",
            args_fn=lambda s, B=B, T=T: e4_args(
                s, "ppo", e4_out(s, "ablate", f"B{B}-T{T}"), env_profile=E4P, B=B, T=T, variant=f"ppo-B{B}-T{T}"
            ),
            outputs_fn=lambda s, B=B, T=T: e4_outputs("ppo", e4_out(s, "ablate", f"B{B}-T{T}")),
            prerequisites_fn=lambda s: [pool(s)],
            requires_scripts=e3_dep,
        )
    # K / probe (E4 passthrough to E3)
    for K in (1, 4, 16):
        b.add_per_seed(
            f"E4-ppo-supportk-{K}",
            dimension="K_shot_probe",
            family="E4_ablation",
            description=f"E4 ppo with E3 --support-k {K} (main profile, seeds 0,1,2)",
            script="scripts/train_controller.py",
            args_fn=lambda s, K=K: e4_args(
                s, "ppo", e4_out(s, "ablate", f"supportk-{K}"), env_profile=E4P,
                support_k=K, variant=f"ppo-supportk-{K}",
            ),
            outputs_fn=lambda s, K=K: e4_outputs("ppo", e4_out(s, "ablate", f"supportk-{K}")),
            prerequisites_fn=lambda s: [pool(s)],
            requires_scripts=e3_dep,
        )
    for n in (32, 128):
        b.add_per_seed(
            f"E4-ppo-probe-{n}",
            dimension="K_shot_probe",
            family="E4_ablation",
            description=f"E4 ppo with E3 --probe-limit {n} (main profile, seeds 0,1,2)",
            script="scripts/train_controller.py",
            args_fn=lambda s, n=n: e4_args(
                s, "ppo", e4_out(s, "ablate", f"probe-{n}"), env_profile=E4P,
                probe_limit=n, variant=f"ppo-probe-{n}",
            ),
            outputs_fn=lambda s, n=n: e4_outputs("ppo", e4_out(s, "ablate", f"probe-{n}")),
            prerequisites_fn=lambda s: [pool(s)],
            requires_scripts=e3_dep,
        )
    # KD weight (E4 passthrough to E3)
    for w in (0.0, 0.5, 1.0):
        b.add_per_seed(
            f"E4-ppo-kd-{w:g}",
            dimension="distillation_mechanism",
            family="E4_ablation",
            description=f"E4 ppo with E3 --kd-weight {w:g} (main profile, seeds 0,1,2)",
            script="scripts/train_controller.py",
            args_fn=lambda s, w=w: e4_args(
                s, "ppo", e4_out(s, "ablate", f"kd-{w:g}"), env_profile=E4P,
                kd_weight=w, variant=f"ppo-kd-{w:g}",
            ),
            outputs_fn=lambda s, w=w: e4_outputs("ppo", e4_out(s, "ablate", f"kd-{w:g}")),
            prerequisites_fn=lambda s: [pool(s)],
            requires_scripts=e3_dep,
        )
    # exhaustive: optional reduced env (never in core; full 500/2000-plan enumeration is too expensive)
    b.add_per_seed(
        "E4-exhaustive-reduced",
        dimension="controller_algorithm",
        family="E4_ablation",
        description="E4 exhaustive (optional, reduced env: probe 32/kd 8/state 32/eval-episodes 1/max-exhaustive 200; NOT comparable with main)",
        script="scripts/train_controller.py",
        args_fn=lambda s: e4_args(
            s, "exhaustive", e4_out(s, "ablate", "exhaustive-reduced"),
            env_profile=P["E4_exhaustive_reduced"], variant="exhaustive-reduced", export_plan=True,
        ),
        outputs_fn=lambda s: e4_outputs("exhaustive", e4_out(s, "ablate", "exhaustive-reduced")),
        prerequisites_fn=lambda s: [pool(s)],
        requires_scripts=e3_dep,
        optional=True,
        notes="tier=optional; reduced env, cannot be directly compared with main-profile numbers; full exhaustive plan enumeration is not in core.",
    )

    # ----- E3: static topology / constraints / K / probe / scope / nodes (train_distill.py landed) -----
    e3_pool = lambda s: E1_POOL
    nodes_arg = lambda scale: {
        "small": "A-color-small,B-shape-small,C-spatial-small,D-count-small",
        "medium": "A-color-medium,B-shape-medium,C-spatial-medium,D-count-medium",
        "large": "A-color-large,B-shape-large,C-spatial-large,D-count-large",
    }[scale]
    e3_out = lambda s, *parts: b.rpath("e3", f"seed{s}", *parts)

    def e3_args(
        s: int,
        method: str,
        out_dir: str,
        *,
        env_profile: Mapping[str, Any],
        B: int | None = None,
        T: int | None = None,
        variant: str | None = None,
        scale: str = "medium",
        support_k: int | None = None,
        probe_limit: int | None = None,
        kd_steps: int | None = None,
        scope: str | None = None,
        kd_weight: float | None = None,
        connectivity: str | None = None,
        reuse: str | None = None,
    ) -> list[str]:
        p = env_profile

        def pick(v: Any, key: str, default: Any = None) -> Any:
            return v if v is not None else p.get(key, default)

        ep_seed = p.get("episode_seed", "seed")
        ep_seed = s if ep_seed == "seed" else int(ep_seed)
        a = [
            "--method", method,
            "--expert-pool", e3_pool(s),
            "--nodes", nodes_arg(scale),
            "--budget", str(pick(B, "budget", 4)),
            "--rounds", str(pick(T, "rounds", 4)),
            "--required-capabilities", "color,shape,spatial,count",
            "--connectivity", connectivity or "required",
            "--reuse", reuse or "allow",
            "--support-k", str(pick(support_k, "support_k", 4)),
            "--scope", str(scope or p.get("scope", "head")),
            "--probe-limit", str(pick(probe_limit, "probe_limit", 8)),
            "--state-limit", str(pick(None, "state_limit", 8)),
            "--kd-steps", str(pick(kd_steps, "kd_steps", 1)),
            "--batch-size", str(pick(None, "batch_size", 4)),
            "--eval-limit", str(pick(None, "eval_limit", 16)),
            "--episode-seed", str(ep_seed),
            "--kd-weight", str(pick(kd_weight, "kd_weight", 1.0)),
            "--seed", str(s),
            "--device", "cuda",
            "--output-dir", out_dir,
        ]
        if variant:
            a += ["--variant", variant]
        return a

    for method in ("none", "path", "star", "chain", "cycle", "random", "complete"):
        b.add_per_seed(
            f"E3-{method}",
            dimension="controller_algorithm",
            family="E3_static",
            description=f"E3 static topology method={method} (main profile, B=4, T=4, medium reps, seeds 0,1,2)"
            + (" — complete is unbounded (ignores B)" if method == "complete" else "")
            + (" — none = no-distillation baseline" if method == "none" else ""),
            script="scripts/train_distill.py",
            args_fn=lambda s, method=method: e3_args(s, method, e3_out(s, method), env_profile=E3P),
            outputs_fn=lambda s, method=method: [e3_out(s, method) + "/metrics.json"],
            prerequisites_fn=lambda s: [e3_pool(s)],
            notes="Output also includes plan.json + checkpoints/expert pool (default --save-checkpoints).",
        )
    for B, T in ((3, 4), (4, 2), (4, 6), (6, 4)):
        b.add_per_seed(
            f"E3-path-B{B}-T{T}",
            dimension="B_T_budget_rounds",
            family="E3_ablation",
            description=f"E3 path with budget B={B}, rounds T={T} (main profile, seeds 0,1,2)",
            script="scripts/train_distill.py",
            args_fn=lambda s, B=B, T=T: e3_args(
                s, "path", e3_out(s, "ablate", f"B{B}-T{T}"), env_profile=E3P, B=B, T=T, variant=f"path-B{B}-T{T}"
            ),
            outputs_fn=lambda s, B=B, T=T: [e3_out(s, "ablate", f"B{B}-T{T}") + "/metrics.json"],
            prerequisites_fn=lambda s: [e3_pool(s)],
        )
    for label, dim, kv in (
        ("connectivity-none", "connectivity", {"connectivity": "none"}),
        ("reuse-forbid", "edge_reuse", {"reuse": "forbid"}),
    ):
        b.add_per_seed(
            f"E3-path-{label}",
            dimension=dim,
            family="E3_ablation",
            description=f"E3 path with {label} (main profile, seeds 0,1,2)",
            script="scripts/train_distill.py",
            args_fn=lambda s, label=label, kv=kv: e3_args(
                s, "path", e3_out(s, "ablate", label), env_profile=E3P, variant=f"path-{label}", **kv
            ),
            outputs_fn=lambda s, label=label: [e3_out(s, "ablate", label) + "/metrics.json"],
            prerequisites_fn=lambda s: [e3_pool(s)],
        )
    for w in (0.0, 0.5, 1.0):
        b.add_per_seed(
            f"E3-path-kd-{w:g}",
            dimension="distillation_mechanism",
            family="E3_ablation",
            description=f"E3 path with --kd-weight {w:g} (main profile, seeds 0,1,2)",
            script="scripts/train_distill.py",
            args_fn=lambda s, w=w: e3_args(
                s, "path", e3_out(s, "ablate", f"kd-{w:g}"), env_profile=E3P,
                kd_weight=w, variant=f"path-kd-{w:g}",
            ),
            outputs_fn=lambda s, w=w: [e3_out(s, "ablate", f"kd-{w:g}") + "/metrics.json"],
            prerequisites_fn=lambda s: [e3_pool(s)],
        )
    for K in (1, 2, 8, 16):
        b.add_per_seed(
            f"E3-path-supportk-{K}",
            dimension="K_shot_probe",
            family="E3_ablation",
            description=f"E3 path with --support-k {K} (K=4 is the main run; main profile, seeds 0,1,2)",
            script="scripts/train_distill.py",
            args_fn=lambda s, K=K: e3_args(
                s, "path", e3_out(s, "ablate", f"supportk-{K}"), env_profile=E3P,
                support_k=K, variant=f"path-supportk-{K}",
            ),
            outputs_fn=lambda s, K=K: [e3_out(s, "ablate", f"supportk-{K}") + "/metrics.json"],
            prerequisites_fn=lambda s: [e3_pool(s)],
        )
    for n in (32, 128):
        b.add_per_seed(
            f"E3-path-probe-{n}",
            dimension="K_shot_probe",
            family="E3_ablation",
            description=f"E3 path with --probe-limit {n} (main profile, seeds 0,1,2)",
            script="scripts/train_distill.py",
            args_fn=lambda s, n=n: e3_args(
                s, "path", e3_out(s, "ablate", f"probe-{n}"), env_profile=E3P,
                probe_limit=n, variant=f"path-probe-{n}",
            ),
            outputs_fn=lambda s, n=n: [e3_out(s, "ablate", f"probe-{n}") + "/metrics.json"],
            prerequisites_fn=lambda s: [e3_pool(s)],
        )
    for scope in ("adapter", "full"):
        b.add_per_seed(
            f"E3-path-scope-{scope}",
            dimension="distillation_mechanism",
            family="E3_ablation",
            description=f"E3 path with --scope {scope} (head is the main run; main profile, seeds 0,1,2)",
            script="scripts/train_distill.py",
            args_fn=lambda s, scope=scope: e3_args(
                s, "path", e3_out(s, "ablate", f"scope-{scope}"), env_profile=E3P,
                scope=scope, variant=f"path-scope-{scope}",
            ),
            outputs_fn=lambda s, scope=scope: [e3_out(s, "ablate", f"scope-{scope}") + "/metrics.json"],
            prerequisites_fn=lambda s: [e3_pool(s)],
        )
    for scale in ("small", "large"):
        b.add_per_seed(
            f"E3-path-nodes-{scale}",
            dimension="heterogeneity",
            family="E3_ablation",
            description=f"E3 path with representative scale = {scale} (medium is the main run; main profile, seeds 0,1,2)",
            script="scripts/train_distill.py",
            args_fn=lambda s, scale=scale: e3_args(
                s, "path", e3_out(s, "ablate", f"nodes-{scale}"), env_profile=E3P,
                variant=f"path-nodes-{scale}", scale=scale,
            ),
            outputs_fn=lambda s, scale=scale: [e3_out(s, "ablate", f"nodes-{scale}") + "/metrics.json"],
            prerequisites_fn=lambda s: [e3_pool(s)],
            notes="Pool must contain small/large nodes (build all 12 in expert pool).",
        )

    # ----- pending dimensions (no CLI yet) -----
    pending_dims = [
        ("pending-one-to-one-matching", "one_to_one_matching",
         "Relax strict one-edge-per-node-per-round (multi-edge / in-out≤1); no E3/E4 CLI flag yet"),
        ("pending-edge-direction", "edge_direction",
         "Directed teacher→student edges; E3 does not support; E4 --direction exists but is PENDING/rejected"),
        ("pending-heterogeneity", "heterogeneity",
         "Homogeneous (copied backbone) vs heterogeneous pools; needs E3 --nodes + alternative expert pools"),
        ("pending-perception-frontend", "perception_front_end",
         "GT/derived boxes vs fixed detector / other front-ends; E5 has no detector provider"),
        ("pending-data-ood", "data_split_ood",
         "OOD split (CLEVR-CoGenT / CLOSURE / Super-CLEVR); E5 CLI currently accepts val-dev/val-test only"),
    ]
    for eid, dim, desc in pending_dims:
        b.add(
            eid,
            dimension=dim,
            family="pending",
            description=desc,
            script=None,
            args=None,
            seed=None,
            manual_status="pending",
            manual_reason="no executable CLI flag yet",
            pending_notes=desc,
            notes="PENDING; no command emitted.",
        )
        b.entries[-1]["seeds"] = list(S)

    # ----- E5: prediction dumps + PA/PB + ablations -----
    def dump_args(node: str, pool_path: str, out_dir: str, split: str = "val-dev", final: bool = False) -> list[str]:
        a = [
            "--expert-pool", pool_path,
            "--expert", node,
            "--split", split,
            "--device", "cuda",
            "--output-dir", out_dir,
        ]
        if split == "val-test" or final:
            a += ["--final"]
        return a

    def e5_args(
        s: int,
        pool_name: str,
        out_dir: str,
        *,
        run_label: str,
        count_source: str = "head",
        r_source: str = "oracle",
        slm_parse: str | None = None,
        final: bool = False,
        qa_file: str | None = None,
    ) -> list[str]:
        # final val-test entries MUST read the val-test prediction dumps
        # (results/e5/predictions-valtest/<pool>/<node>), never the val-dev dumps.
        if final:
            pred_dirs = [b.rpath("e5", "predictions-valtest", pool_name, n) for n in MEDIUM_NODES]
        else:
            pred_dirs = [b.rpath("e5", "predictions", pool_name, f"seed-{s}", n) for n in MEDIUM_NODES]
        a = [
            "--provider", "expert",
            "--predictions-dir",
            *pred_dirs,
            "--representatives", REPRESENTATIVES,
            "--cluster-map", REPRESENTATIVES,
            "--count-source", count_source,
            "--r-source", r_source,
        ]
        if r_source == "slm" and slm_parse:
            a += ["--slm-parse", slm_parse]
        a += ["--seed", str(s), "--dump-per-question", "--run-label", run_label, "--output-dir", out_dir]
        if final:
            a += ["--final"]
        if qa_file:
            a += ["--qa-file", qa_file]
        return a

    # E5 main pool = distilled expert pool assembled by the runbook for seed s
    # (checkpoints/expert_pool/e5-main-seed<s>/manifest.json); no-distill
    # baseline = E1 seed0 pool (checkpoints/expert_pool/e1-seed0/manifest.json).
    pool_main = lambda s: E5_MAIN_POOL.format(seed=s)
    pool_none = lambda s: E5_NONE_POOL

    def dump_id(pool_name: str, node: str, s: int) -> str:
        return f"Dump-{pool_name}-{node}-s{s}"

    for pool_name, pool_fn in (("main", pool_main), ("none", pool_none)):
        for node in MEDIUM_NODES:
            b.add_per_seed(
                f"Dump-{pool_name}-{node}",
                dimension="E5_prediction_dump",
                family="E5_prepare",
                description=f"E5 dump predictions ({pool_name} pool, {node}, val-dev) — prerequisite for E5 PA/PB",
                script="scripts/dump_e5_predictions.py",
                args_fn=lambda s, node=node, pool_fn=pool_fn, pool_name=pool_name: dump_args(
                    node, pool_fn(s), b.rpath("e5", "predictions", pool_name, f"seed-{s}", node)
                ),
                outputs_fn=lambda s, node=node, pool_name=pool_name: [
                    b.rpath("e5", "predictions", pool_name, f"seed-{s}", node) + "/image_predictions.jsonl",
                    b.rpath("e5", "predictions", pool_name, f"seed-{s}", node) + "/query_predictions.jsonl",
                ],
                prerequisites_fn=lambda s, pool_fn=pool_fn: [pool_fn(s)],
                notes="Predictions strictly from checkpoints; derived boxes + size/material are allowed oracle context.",
            )
    # main PA/PB and none baseline
    for pool_name, label, dim in (("main", "main", "E5_protocol"), ("none", "none", "E5_baseline")):
        b.add_per_seed(
            f"E5-{label}-pa-pb",
            dimension=dim,
            family="E5_main",
            description=f"E5 P-A/P-B suite ({label} expert pool, val-dev, oracle R, 5 seeds)",
            script="scripts/eval_composite.py",
            args_fn=lambda s, pool_name=pool_name, label=label: e5_args(
                s, pool_name, b.rpath("e5", label, f"seed-{s}"), run_label=label
            ),
            outputs_fn=lambda s, label=label: [
                b.rpath("e5", label, f"seed-{s}") + "/metrics.json",
                b.rpath("e5", label, f"seed-{s}") + "/per_question.jsonl",
                b.rpath("e5", label, f"seed-{s}") + "/per_question_pa.jsonl",
            ],
            depends_fn=lambda s, pool_name=pool_name: [dump_id(pool_name, n, s) for n in MEDIUM_NODES],
            prerequisites_fn=lambda s, pool_name=pool_name: [
                f"{b.rpath('e5', 'predictions', pool_name, f'seed-{s}', n)}/image_predictions.jsonl" for n in MEDIUM_NODES
            ],
            notes="val-dev only (no val-test); --r-source oracle; --count-source head.",
        )
    # count-source set ablation
    b.add_per_seed(
        "E5-main-countset",
        dimension="distillation_mechanism",
        family="E5_ablation",
        description="E5 count-source=set (symbolic counting from predicted sets) vs head (D head queries)",
        script="scripts/eval_composite.py",
        args_fn=lambda s: e5_args(
            s, "main", b.rpath("e5", "main-countset", f"seed-{s}"), run_label="main-countset", count_source="set"
        ),
        outputs_fn=lambda s: [b.rpath("e5", "main-countset", f"seed-{s}") + "/metrics.json"],
        depends_fn=lambda s: [dump_id("main", n, s) for n in MEDIUM_NODES],
        prerequisites_fn=lambda s: [f"{b.rpath('e5', 'predictions', 'main', f'seed-{s}', n)}/image_predictions.jsonl" for n in MEDIUM_NODES],
    )
    # SLM: cache + R-source=slm ablation
    b.add(
        "SLM-parse-valdev",
        dimension="SLM_task_parse",
        family="E5_prepare",
        description="Parse val-dev QA with Qwen2.5-1.5B-Instruct (resumable JSONL cache + metrics)",
        script="scripts/parse_tasks.py",
        args=[
            "--input", "datasets/derived/clevr_capability/qa_val_dev.jsonl",
            "--out", "results/slm-parse/e6/parse_val_dev.jsonl",
            "--metrics-out", "results/slm-parse/e6/metrics_val_dev.json",
            "--model-dir", "models/slm/Qwen2.5-1.5B-Instruct",
            "--limit", "0",
            "--device", "cuda",
        ],
        seed=0,
        outputs=["results/slm-parse/e6/parse_val_dev.jsonl", "results/slm-parse/e6/metrics_val_dev.json"],
        prerequisites=["datasets/derived/clevr_capability/qa_val_dev.jsonl", "models/slm/Qwen2.5-1.5B-Instruct"],
        notes="SLM parsing quality (JSON validity, capability F1) must be reported; compare with rules/0.5B/LoRA; do not assume correctness.",
    )
    b.add_per_seed(
        "E5-main-slm",
        dimension="SLM_task_parse",
        family="E5_ablation",
        description="E5 with --r-source slm (SLM-parsed R) vs --r-source oracle",
        script="scripts/eval_composite.py",
        args_fn=lambda s: e5_args(
            s, "main", b.rpath("e5", "main-slm", f"seed-{s}"), run_label="main-slm",
            r_source="slm", slm_parse="results/slm-parse/e6/parse_val_dev.jsonl",
        ),
        outputs_fn=lambda s: [b.rpath("e5", "main-slm", f"seed-{s}") + "/metrics.json"],
        depends_fn=lambda s: [dump_id("main", n, s) for n in MEDIUM_NODES] + ["SLM-parse-valdev"],
        prerequisites_fn=lambda s: [f"{b.rpath('e5', 'predictions', 'main', f'seed-{s}', n)}/image_predictions.jsonl" for n in MEDIUM_NODES] + ["results/slm-parse/e6/parse_val_dev.jsonl"],
        notes="No silent fallback to oracle: missing/invalid SLM parses are counted by E5 r_source_stats.",
    )

    # final val-test (separate; final_only): main + no-distill pools, seed 0
    if include_final:
        for pool_name, pool_fn in (("main", pool_main), ("none", pool_none)):
            for node in MEDIUM_NODES:
                b.add(
                    f"Dump-valtest-{pool_name}-{node}",
                    dimension="final_val_test",
                    family="E5_final",
                    description=f"E5 final val-test dump ({node}, {pool_name} pool, seed0) — FINAL ONLY",
                    script="scripts/dump_e5_predictions.py",
                    args=dump_args(node, pool_fn(0), b.rpath("e5", "predictions-valtest", pool_name, node), split="val-test", final=True),
                    seed=0,
                    outputs=[b.rpath("e5", "predictions-valtest", pool_name, node) + "/image_predictions.jsonl"],
                    prerequisites=[pool_fn(0), "datasets/derived/clevr_capability/qa_val_test.jsonl"],
                    notes="FINAL ONLY: run after all development decisions are locked; do not tune on val-test.",
                    final_only=True,
                )
            b.add(
                f"E5-final-{pool_name}",
                dimension="final_val_test",
                family="E5_final",
                description=f"E5 final val-test P-A/P-B suite ({pool_name} pool, --final; one-shot, not for tuning)",
                script="scripts/eval_composite.py",
                args=e5_args(
                    0, pool_name, b.rpath("e5", "final", pool_name), run_label=f"{pool_name}-valtest",
                    final=True, qa_file="datasets/derived/clevr_capability/qa_val_test.jsonl",
                ),
                seed=0,
                outputs=[b.rpath("e5", "final", pool_name) + "/metrics.json"],
                depends_on=[f"Dump-valtest-{pool_name}-{n}" for n in MEDIUM_NODES],
                prerequisites=[
                    "datasets/derived/clevr_capability/qa_val_test.jsonl",
                    *[f"{b.rpath('e5', 'predictions-valtest', pool_name, n)}/image_predictions.jsonl" for n in MEDIUM_NODES],
                ],
                notes="FINAL ONLY; --final + qa_val_test.jsonl. Do NOT use for model selection/tuning.",
                final_only=True,
            )
        b.add(
            "Analyze-E5-final-PA",
            dimension="statistics",
            family="analysis",
            description="FINAL val-test P-A summary (separate from val-dev; final-mode=only)",
            script="scripts/analyze_results.py",
            args=[
                "--results-dir", b.rpath("e5"),
                "--final-mode", "only",
                "--protocol", "PA",
                "--baseline", "none-valtest::PA",
                "--out-dir", b.rpath("e6", "analysis", "e5-final-pa"),
                "--seed", "0",
                "--n-bootstrap", "10000",
                "--n-permutations", "10000",
            ],
            seed=0,
            outputs=[b.rpath("e6", "analysis", "e5-final-pa") + "/summary.json"],
            prerequisites=[b.rpath("e5", "final")],
            notes="FINAL ONLY; separate from val-dev analysis.",
            final_only=True,
        )
        b.add(
            "Analyze-E5-final-PB",
            dimension="statistics",
            family="analysis",
            description="FINAL val-test P-B summary (separate from val-dev; final-mode=only)",
            script="scripts/analyze_results.py",
            args=[
                "--results-dir", b.rpath("e5"),
                "--final-mode", "only",
                "--protocol", "PB",
                "--baseline", "none-valtest::PB",
                "--out-dir", b.rpath("e6", "analysis", "e5-final-pb"),
                "--seed", "0",
                "--n-bootstrap", "10000",
                "--n-permutations", "10000",
            ],
            seed=0,
            outputs=[b.rpath("e6", "analysis", "e5-final-pb") + "/summary.json"],
            prerequisites=[b.rpath("e5", "final")],
            notes="FINAL ONLY; separate from val-dev analysis.",
            final_only=True,
        )

    # ----- E6 analysis steps (analyze_results.py flags verified) -----
    b.add(
        "Analyze-E4",
        dimension="statistics",
        family="analysis",
        description="Aggregate E4 controller/baseline runs (5 seeds; paired tests vs greedy, Holm, Pareto)",
        script="scripts/analyze_results.py",
        args=[
            "--results-dir", b.rpath("e4"),
            "--baseline", "greedy",
            "--out-dir", b.rpath("e6", "analysis", "e4"),
            "--seed", "0",
            "--n-bootstrap", "10000",
            "--n-permutations", "10000",
        ],
        seed=0,
        outputs=[b.rpath("e6", "analysis", "e4") + "/summary.json"],
        prerequisites=[b.rpath("e4")],
        notes="E4 ablation variants use distinct method keys; analyse them by --rename/--baseline after main runs.",
    )
    b.add(
        "Analyze-E5-PA",
        dimension="statistics",
        family="analysis",
        description="Aggregate E5 P-A (per-expert composite) vs no-distill baseline (val-dev)",
        script="scripts/analyze_results.py",
        args=[
            "--results-dir", b.rpath("e5"),
            "--protocol", "PA",
            "--baseline", "none::PA",
            "--out-dir", b.rpath("e6", "analysis", "e5-pa"),
            "--seed", "0",
            "--n-bootstrap", "10000",
            "--n-permutations", "10000",
        ],
        seed=0,
        outputs=[b.rpath("e6", "analysis", "e5-pa") + "/summary.json"],
        prerequisites=[b.rpath("e5")],
    )
    b.add(
        "Analyze-E5-PB",
        dimension="statistics",
        family="analysis",
        description="Aggregate E5 P-B (cluster aggregation) vs no-distill baseline (val-dev)",
        script="scripts/analyze_results.py",
        args=[
            "--results-dir", b.rpath("e5"),
            "--protocol", "PB",
            "--baseline", "none::PB",
            "--out-dir", b.rpath("e6", "analysis", "e5-pb"),
            "--seed", "0",
            "--n-bootstrap", "10000",
            "--n-permutations", "10000",
        ],
        seed=0,
        outputs=[b.rpath("e6", "analysis", "e5-pb") + "/summary.json"],
        prerequisites=[b.rpath("e5")],
    )
    b.add(
        "Analyze-E3",
        dimension="statistics",
        family="analysis",
        description="Aggregate E3 static topology baselines (seeds 0,1,2; paired tests vs none, Holm, Pareto)",
        script="scripts/analyze_results.py",
        args=[
            "--results-dir", b.rpath("e3"),
            "--baseline", "none",
            "--out-dir", b.rpath("e6", "analysis", "e3"),
            "--seed", "0",
            "--n-bootstrap", "10000",
            "--n-permutations", "10000",
        ],
        seed=0,
        outputs=[b.rpath("e6", "analysis", "e3") + "/summary.json"],
        prerequisites=[b.rpath("e3")],
        notes="E3 auxiliary ablations have distinct method keys; analyse them with --rename/--baseline as needed.",
    )
    # Optional (not part of default prerequisites): E1 seed-robustness group
    b.add(
        "Optional-E1-seed-robustness",
        dimension="seed_robustness",
        family="optional",
        description="Optional E1 seed-robustness group (retrain E1 pool with seeds 1,2); not required by the default runbook",
        script="scripts/run_e1_pool.py",
        args=["--seeds", "1,2", "--device", "cuda"],
        seed=None,
        outputs=[
            "checkpoints/expert_pool/e1-seed1/manifest.json",
            "checkpoints/expert_pool/e1-seed2/manifest.json",
        ],
        prerequisites=[],
        notes="Optional/deferred: only if budget allows; E1 seed0 is the single default E1 pool. Do not put this into default prerequisites.",
        optional=True,
    )
    b.entries[-1]["seeds"] = [1, 2]


# ---------------------------------------------------------------------------
# Manifest assembly
# ---------------------------------------------------------------------------


def _finalise_entry(
    e: dict[str, Any],
    *,
    root: Path,
    python: str,
    audit: Mapping[str, Any],
) -> dict[str, Any]:
    out = {
        "id": e["id"],
        "dimension": e["dimension"],
        "family": e["family"],
        "description": e["description"],
        "script": e["script"],
        "args": e["args"],
        "seed": e["seed"],
        "seeds": list(e.get("seeds") or ([] if e["seed"] is None else [e["seed"]])),
        "outputs": e["outputs"],
        "depends_on": e["depends_on"],
        "prerequisites": e["prerequisites"],
        "requires_scripts": e["requires_scripts"],
        "notes": e["notes"],
        "final_only": e["final_only"],
        "mock_only": e["mock_only"],
        "optional": bool(e.get("optional", False)),
        "tier": "pending" if e.get("manual_status") == "pending" else ("optional" if e.get("optional") else "core"),
        "status": "pending",
        "blocked_reason": None,
        "pending_notes": e.get("pending_notes", ""),
        "flags_verified": False,
        "unknown_flags": [],
        "command": None,
        "command_str": None,
        "prerequisites_missing": [p for p in e["prerequisites"] if not (root / p).exists()],
    }
    if e.get("manual_status"):
        out["status"] = e["manual_status"]
        out["blocked_reason"] = e.get("manual_reason")
        return out
    script = e["script"]
    args = e["args"] or []
    rec = audit.get(script) if script else None
    if rec is None or not rec.get("exists"):
        out["status"] = "blocked"
        out["blocked_reason"] = f"script_missing: {script}"
        return out
    if rec.get("error"):
        out["status"] = "blocked"
        out["blocked_reason"] = f"help_audit_failed: {rec.get('error')}"
        return out
    val = validate_args(args, rec.get("flags", []))
    out["flags_verified"] = bool(val["ok"])
    out["unknown_flags"] = val["unknown_flags"]
    if not val["ok"]:
        out["status"] = "blocked"
        out["blocked_reason"] = f"unknown_flags: {', '.join(val['unknown_flags'])}"
        return out
    cmd = [python, script, *args]
    out["command"] = cmd
    out["command_str"] = shlex.join(cmd)
    missing = [
        s
        for s in e["requires_scripts"]
        if not (root / s).is_file()
    ]
    if missing:
        out["status"] = "blocked"
        out["blocked_reason"] = "requires_missing: " + ", ".join(missing)
        return out
    out["status"] = "ready"
    return out


def write_manifest(manifest: Mapping[str, Any], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return p


def build_matrix(
    root: str | Path | None = None,
    *,
    python: str | None = None,
    results_root: str = DEFAULT_RESULTS_ROOT,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    include_final: bool = True,
    profile: str = "main",
    audit: Mapping[str, Any] | None = None,
    scripts_to_audit: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Build the E6 ablation manifest (does not execute anything).

    ``audit`` may be passed by tests to avoid running ``--help`` subprocesses;
    it must map ``script`` -> ``{"exists": bool, "flags": [...], ...}``.
    """
    rootp = Path(root) if root is not None else ADTL_ROOT
    py = python or sys.executable
    get_profile(profile)  # validate
    if audit is None:
        scripts = scripts_to_audit or [
            "scripts/train_experts.py",
            "scripts/train_adapt.py",
            "scripts/capacity_probe.py",
            "scripts/run_e1_pool.py",
            "scripts/train_distill.py",
            "scripts/train_controller.py",
            "scripts/dump_e5_predictions.py",
            "scripts/eval_composite.py",
            "scripts/parse_tasks.py",
            "scripts/analyze_results.py",
        ]
        audit = {}
        for s in scripts:
            audit[s] = audit_script(rootp, s, python=py)
    b = _Builder(rootp, results_root, seeds=seeds)
    _build_entries(b, rootp, include_final=include_final, profile=profile, seeds=seeds)
    entries = [_finalise_entry(e, root=rootp, python=py, audit=audit) for e in b.entries]
    for e in entries:
        e["profile"] = profile
    counts = {"total": len(entries), "ready": 0, "blocked": 0, "pending": 0}
    for e in entries:
        counts[e["status"]] = counts.get(e["status"], 0) + 1
    by_dim: dict[str, dict[str, int]] = {}
    for e in entries:
        d = by_dim.setdefault(e["dimension"], {"total": 0, "ready": 0, "blocked": 0, "pending": 0})
        d["total"] += 1
        d[e["status"]] = d.get(e["status"], 0) + 1
    by_tier: dict[str, dict[str, int]] = {}
    for e in entries:
        tier = e.get("tier", "core")
        d = by_tier.setdefault(tier, {"total": 0, "ready": 0, "blocked": 0, "pending": 0})
        d["total"] += 1
        d[e["status"]] = d.get(e["status"], 0) + 1
    by_tier_total = {k: v["total"] for k, v in by_tier.items()}
    manifest = {
        "schema_version": 1,
        "tool": "E6 run_ablations",
        "generated_at": _now(),
        "dry_run": True,
        "root": str(rootp),
        "python": py,
        "results_root": results_root,
        "seeds": list(seeds),
        "profile": profile,
        "main_profile": PROFILES["main"],
        "smoke_profile": PROFILES["smoke"],
        "profile_params": PROFILES[profile],
        "matrix_version": "e6-v1",
        "cli_audit": {
            s: {"exists": bool(r.get("exists")), "help_exit_code": r.get("help_exit_code"),
                "n_flags": len(r.get("flags", [])), "flags": r.get("flags", []), "error": r.get("error")}
            for s, r in sorted(audit.items())
        },
        "summary": counts,
        "summary_by_tier": by_tier,
        "tier_totals": by_tier_total,
        "summary_by_dimension": by_dim,
        "entries": entries,
        "notes": [
            "Commands are validated against each script's actual --help flags at manifest generation.",
            "profile=main is the GPU formal-run profile; profile=smoke preserves smoke-sized budgets for local tests only. E3/E4/E2-capacity commands spell profile flags out explicitly (no reliance on script defaults).",
            "blocked/pending entries have command=null; never fabricated flags.",
            "E3 train_distill.py landed (2026-12-18) -> E3 entries executable; E4 topology entries require scripts/train_distill.py + src/adtl/topology/env.py (checked at manifest generation).",
            "Runbook alignment: E1 trained once at seed0 -> checkpoints/expert_pool/e1-seed0/manifest.json (base pool for E2/E3/E4 and E5 no-distill baseline); E3/E4/E5 default seeds 0,1,2 (override --seeds 0,1,2,3,4).",
            "E5 main pool = checkpoints/expert_pool/e5-main-seed<s>/manifest.json assembled by the runbook from the selected distilled experts; E5 outputs under results/e5/.",
            "tier=core is the default executable set; tier=optional (E1 seed robustness + E4 exhaustive reduced env) is skipped by --execute unless --include-optional or explicit --only; tier=pending has no CLI yet.",
            "E5 entries need expert pools/prediction dumps; missing prerequisites are listed and re-checked before --execute.",
            "val-test is final_only; do not use it for tuning. Dev (val-dev) and final (val-test) are analysed separately (--final-mode separate|only).",
        ],
    }
    return manifest


# ---------------------------------------------------------------------------
# Execution (serial, resumable)
# ---------------------------------------------------------------------------


def load_state(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    if not p.is_file():
        return {"schema_version": 1, "entries": {}}
    try:
        st = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(st, dict) or "entries" not in st:
            raise ValueError("bad state schema")
        return st
    except Exception:  # noqa: BLE001
        return {"schema_version": 1, "entries": {}, "warning": "state file unreadable; starting fresh"}


def save_state(state: Mapping[str, Any], path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, p)
    return p


def _entry_prereqs_missing(entry: Mapping[str, Any], root: Path) -> list[str]:
    return [p for p in entry.get("prerequisites", []) if not (root / p).exists()]


def execute_entries(
    entries: Sequence[Mapping[str, Any]],
    *,
    root: str | Path | None = None,
    state_path: str | Path,
    log_dir: str | Path,
    only: Sequence[str] | None = None,
    force: bool = False,
    timeout: float | None = None,
    max_entries: int | None = None,
) -> dict[str, Any]:
    """Execute ready entries serially with resume + per-entry state/logs.

    Only entries with ``status == "ready"`` and an actual ``command`` are run.
    Done entries are skipped unless ``force``.  Entries with missing
    prerequisites are marked ``skipped_prereq`` (no command run).
    """
    rootp = Path(root) if root is not None else ADTL_ROOT
    logd = Path(log_dir)
    logd.mkdir(parents=True, exist_ok=True)
    state = load_state(state_path)
    st_entries: dict[str, Any] = state.setdefault("entries", {})
    selected = list(entries)
    if only:
        only_set = set(only)
        known = {e["id"] for e in selected}
        missing = only_set - known
        if missing:
            raise ValueError(f"--only ids not in manifest: {sorted(missing)}")
        selected = [e for e in selected if e["id"] in only_set]
    ran = 0
    for e in selected:
        eid = e["id"]
        if max_entries is not None and ran >= int(max_entries):
            break
        if e.get("status") != "ready" or not e.get("command"):
            st_entries[eid] = {
                "status": e.get("status"),
                "reason": e.get("blocked_reason") or e.get("pending_notes") or "not ready/pending",
                "updated_at": _now(),
            }
            continue
        prev = st_entries.get(eid) or {}
        if not force and prev.get("status") == "done":
            continue
        miss = _entry_prereqs_missing(e, rootp)
        if miss:
            st_entries[eid] = {
                "status": "skipped_prereq",
                "reason": "missing prerequisites: " + ", ".join(miss[:8]) + (" ..." if len(miss) > 8 else ""),
                "prerequisites_missing": miss,
                "updated_at": _now(),
            }
            save_state(state, state_path)
            continue
        log_path = logd / f"{eid}.log"
        cmd = list(e["command"])
        started = time.time()
        st_entries[eid] = {
            "status": "running",
            "command": cmd,
            "log": str(log_path),
            "started_at": _now(),
            "attempts": int(prev.get("attempts", 0)) + 1,
        }
        save_state(state, state_path)
        try:
            with log_path.open("a", encoding="utf-8") as lf:
                lf.write(f"# {_now()} cwd={rootp}\n# $ {shlex.join(cmd)}\n")
                lf.flush()
                proc = subprocess.run(cmd, cwd=str(rootp), stdout=lf, stderr=subprocess.STDOUT, timeout=timeout)
            rc = int(proc.returncode)
            dur = time.time() - started
            st_entries[eid].update(
                {
                    "status": "done" if rc == 0 else "failed",
                    "returncode": rc,
                    "finished_at": _now(),
                    "duration_seconds": round(dur, 3),
                }
            )
        except subprocess.TimeoutExpired:
            st_entries[eid].update(
                {
                    "status": "failed",
                    "reason": f"timeout after {timeout}s",
                    "finished_at": _now(),
                    "duration_seconds": round(time.time() - started, 3),
                }
            )
        except Exception as exc:  # noqa: BLE001
            st_entries[eid].update(
                {
                    "status": "failed",
                    "reason": f"{type(exc).__name__}: {exc}",
                    "finished_at": _now(),
                    "duration_seconds": round(time.time() - started, 3),
                }
            )
        save_state(state, state_path)
        ran += 1
    state["updated_at"] = _now()
    save_state(state, state_path)
    return state
