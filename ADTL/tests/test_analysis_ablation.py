"""Ablation manifest schema / CLI validation / resume tests (fast, no torch)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from adtl.analysis import ablation as AB


# Flags used by the matrix commands; the audit is synthetic so tests do not
# spawn heavy --help subprocesses (the real root is audited by run_ablations.py).
AUDIT_FLAGS = {
    "scripts/train_adapt.py": [
        "--checkpoint", "--capability", "--K", "--episode-seed", "--train-scope",
        "--kd-teacher", "--kd-weight", "--device", "--out-dir", "--metrics-dir", "--train-seed",
    ],
    "scripts/train_controller.py": [
        "--env", "--expert-pool", "--algo", "--budget", "--rounds", "--required",
        "--episodes", "--eval-episodes", "--seed", "--device", "--state-limit",
        "--final-limit", "--output-dir", "--variant", "--connectivity", "--reuse",
        "--support-k", "--probe-limit", "--kd-weight", "--direction",
        "--hidden", "--search-plans", "--bc-episodes", "--bc-epochs",
        "--max-exhaustive-plans", "--export-plan", "--kd-steps",
    ],
    "scripts/train_distill.py": [
        "--method", "--expert-pool", "--nodes", "--budget", "--rounds",
        "--required-capabilities", "--connectivity", "--reuse", "--support-k",
        "--scope", "--seed", "--device", "--output-dir", "--variant",
        "--kd-weight", "--probe-limit", "--kd-steps", "--eval-limit",
        "--batch-size", "--episode-seed", "--state-limit",
    ],
    "scripts/dump_e5_predictions.py": [
        "--expert-pool", "--expert", "--split", "--device", "--output-dir", "--final",
    ],
    "scripts/eval_composite.py": [
        "--provider", "--predictions-dir", "--representatives", "--cluster-map",
        "--count-source", "--r-source", "--slm-parse", "--seed", "--dump-per-question",
        "--run-label", "--output-dir", "--final", "--qa-file",
    ],
    "scripts/parse_tasks.py": [
        "--input", "--out", "--metrics-out", "--model-dir", "--limit", "--device",
    ],
    "scripts/analyze_results.py": [
        "--results-dir", "--protocol", "--baseline", "--out-dir", "--seed",
        "--n-bootstrap", "--n-permutations", "--final-mode",
    ],
    "scripts/capacity_probe.py": [
        "--expert-pool", "--teacher-node", "--student-node", "--student-scope",
        "--seed", "--device", "--output-dir", "--probe-limit", "--kd-steps",
        "--batch-size", "--eval-limit", "--support-k", "--kd-weight", "--support-weight",
    ],
    "scripts/run_e1_pool.py": ["--seeds", "--device"],
}


def _audit(**overrides) -> dict:
    scripts = {}
    for script, flags in AUDIT_FLAGS.items():
        scripts[script] = {
            "script": script,
            "exists": True,
            "flags": list(flags),
            "help_exit_code": 0,
            "error": None,
        }
    for k, v in overrides.items():
        scripts[k] = v
    return scripts


def _fake_root(tmp_path: Path, *, with_e3: bool = True) -> Path:
    root = tmp_path / "ADTL"
    (root / "scripts").mkdir(parents=True)
    (root / "src" / "adtl" / "topology").mkdir(parents=True)
    for s in ("train_adapt.py", "train_controller.py", "dump_e5_predictions.py",
              "eval_composite.py", "parse_tasks.py", "analyze_results.py"):
        (root / "scripts" / s).write_text("# stub\n", encoding="utf-8")
    if with_e3:
        (root / "scripts" / "train_distill.py").write_text("# stub\n", encoding="utf-8")
        (root / "src" / "adtl" / "topology" / "env.py").write_text("# stub\n", encoding="utf-8")
    return root


# ---------------------------------------------------------------------------
# CLI audit helpers
# ---------------------------------------------------------------------------


def test_parse_help_flags():
    help_text = """
    usage: x.py [-h] [--foo FOO] [--bar-baz=BAZ] [--flag]
    --foo FOO      help mentions --not-a-flag-in-usage
    --bar-baz BAZ  more --text
    """
    flags = AB.parse_help_flags(help_text)
    assert "--foo" in flags and "--bar-baz" in flags and "--flag" in flags
    assert "--text" in flags  # regex intentionally includes flags mentioned in descriptions
    assert flags == sorted(flags)


def test_validate_args_known_unknown_and_equals():
    flags = ["--a", "--b", "--long-flag"]
    assert AB.validate_args(["--a", "1", "--b=2", "positional"], flags)["ok"]
    r = AB.validate_args(["--a", "1", "--nope", "x"], flags)
    assert not r["ok"] and r["unknown_flags"] == ["--nope"]
    assert r["n_flags"] == 2
    assert AB.validate_args([], flags) == {"ok": True, "unknown_flags": [], "n_flags": 0}


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------


def test_build_matrix_schema_and_command_validation(tmp_path):
    root = _fake_root(tmp_path)
    audit = _audit()
    m = AB.build_matrix(root, python="python", audit=audit)
    assert m["schema_version"] == 1 and m["matrix_version"] == "e6-v1"
    assert m["seeds"] == [0, 1, 2]
    assert m["summary"]["total"] == len(m["entries"])
    assert m["summary"]["blocked"] == 0 and m["summary"]["pending"] >= 5
    ids = [e["id"] for e in m["entries"]]
    assert len(ids) == len(set(ids)), "entry ids must be unique"

    # Required dimensions are represented
    dims = {e["dimension"] for e in m["entries"]}
    for d in (
        "controller_algorithm", "B_T_budget_rounds", "connectivity",
        "one_to_one_matching", "edge_direction", "edge_reuse",
        "distillation_mechanism", "heterogeneity", "K_shot_probe",
        "perception_front_end", "data_split_ood", "SLM_task_parse", "statistics",
    ):
        assert d in dims, f"missing dimension {d}"

    # Every command mentions only flags present in the audited --help
    for e in m["entries"]:
        assert "id" in e and "seed" in e and "depends_on" in e and "prerequisites" in e
        if e["status"] == "ready":
            assert e["command"] and isinstance(e["command"], list)
            assert e["command"][0] == "python" and e["command"][1] == e["script"]
            assert e["flags_verified"] is True
            unknown = AB.validate_args(e["args"], AUDIT_FLAGS[e["script"]])["unknown_flags"]
            assert unknown == []
            assert e["command_str"].startswith("python ")
        else:
            assert e["command"] is None, f"{e['id']}: non-ready entry must not carry a command"

    # Per-seed entries carry one seed; batch pending entries carry seeds list
    per_seed = [e for e in m["entries"] if e["id"].endswith("-s0") or "-s0" in e["id"]]
    assert per_seed and all(e["seed"] == 0 for e in per_seed)
    for e in m["entries"]:
        if e["status"] == "pending":
            assert e["seed"] is None and e["seeds"] == [0, 1, 2]

    # E5 final entries are marked final_only; E5 ablation depends on dumps
    final_ids = {e["id"] for e in m["entries"] if e["final_only"]}
    assert {"E5-final-main", "E5-final-none", "Analyze-E5-final-PA", "Analyze-E5-final-PB"} <= final_ids
    assert all(e["final_only"] for e in m["entries"] if e["dimension"] == "final_val_test")
    e5 = next(e for e in m["entries"] if e["id"] == "E5-main-pa-pb-s0")
    assert len(e5["depends_on"]) == 4 and all(d.startswith("Dump-main-") for d in e5["depends_on"])
    assert e5["seed"] == 0 and e5["status"] == "ready"
    e5none = next(e for e in m["entries"] if e["id"] == "E5-none-pa-pb-s0")
    assert all(d.startswith("Dump-none-") for d in e5none["depends_on"])
    assert next(e for e in m["entries"] if e["id"] == "E5-main-slm-s0")["depends_on"][-1] == "SLM-parse-valdev"
    # runbook alignment: E1 seed0 pool paths, seeds 0..2, optional tier
    assert next(e for e in m["entries"] if e["id"] == "E3-path-s0")["prerequisites"] == ["checkpoints/expert_pool/e1-seed0/manifest.json"]
    assert next(e for e in m["entries"] if e["id"] == "E4-ppo-s0")["args"][3] == "checkpoints/expert_pool/e1-seed0/manifest.json"
    opt = next(e for e in m["entries"] if e["id"] == "Optional-E1-seed-robustness")
    assert opt["tier"] == "optional" and opt["optional"] is True
    assert "E1-seed-robustness" not in "".join(next(e for e in m["entries"] if e["id"] == "E3-path-s0")["prerequisites"])
    # E4/E3 main commands: real flags, no direction flag (pending dimension only)
    e4p = next(e for e in m["entries"] if e["id"] == "E4-ppo-s0")
    assert "--direction" not in e4p["args"]
    assert "--env" in e4p["args"] and "topology" in e4p["args"]
    e3p = next(e for e in m["entries"] if e["id"] == "E3-path-s0")
    assert "--method" in e3p["args"] and "path" in e3p["args"]
    assert "--connectivity" in e3p["args"] and "--reuse" in e3p["args"]
    # E5 commands use val-dev (never val-test) except final_only entries
    for e in m["entries"]:
        if e["script"] == "scripts/eval_composite.py" and e["command"]:
            if not e["final_only"]:
                assert "--final" not in e["args"] and "--qa-file" not in e["args"]

    # profile is written at the top level (main + smoke profiles preserved)
    assert m["profile"] == "main"
    assert m["main_profile"]["E3"]["probe_limit"] == 256
    assert m["main_profile"]["E4"]["episodes"] == 32
    assert m["smoke_profile"]["E3"]["probe_limit"] == 8
    assert all(e["profile"] == "main" for e in m["entries"])

    # main-profile flags are explicit on every E3 / E4 / E2-capacity command
    e3 = next(e for e in m["entries"] if e["id"] == "E3-path-s0")
    a3 = e3["args"]
    for flag, val in (
        ("--support-k", "4"), ("--probe-limit", "256"), ("--state-limit", "128"),
        ("--kd-steps", "100"), ("--batch-size", "16"), ("--eval-limit", "512"),
        ("--episode-seed", "0"), ("--budget", "4"), ("--rounds", "4"), ("--scope", "head"),
    ):
        assert flag in a3 and a3[a3.index(flag) + 1] == val, (flag, val)
    # E3 ablations keep main env but override the ablated value
    e3k = next(e for e in m["entries"] if e["id"] == "E3-path-supportk-1-s0")
    assert e3k["args"][e3k["args"].index("--support-k") + 1] == "1"
    assert e3k["args"][e3k["args"].index("--probe-limit") + 1] == "256"
    e4 = next(e for e in m["entries"] if e["id"] == "E4-ppo-s0")
    a4 = e4["args"]
    for flag, val in (
        ("--episodes", "32"), ("--eval-episodes", "4"), ("--hidden", "32"),
        ("--state-limit", "128"), ("--final-limit", "64"), ("--probe-limit", "256"),
        ("--kd-steps", "100"), ("--support-k", "4"), ("--search-plans", "16"),
        ("--bc-episodes", "16"), ("--bc-epochs", "20"), ("--env", "topology"),
    ):
        assert flag in a4 and a4[a4.index(flag) + 1] == val, (flag, val)
    # every E4 controller entry exports plan.json and lists the real files as outputs.
    # train_controller always appends <algo>/ for metrics/episodes/plan_best
    # (verified from code + Lead's local run), while --export-plan is verbatim.
    for e in m["entries"]:
        if e["script"] == "scripts/train_controller.py" and e["command"]:
            assert "--export-plan" in e["args"]
            exp = e["args"][e["args"].index("--export-plan") + 1]
            assert exp.endswith("/plan.json")
            assert exp in e["outputs"]
            out = e["args"][e["args"].index("--output-dir") + 1]
            algo = e["args"][e["args"].index("--algo") + 1]
            assert f"{out}/{algo}/metrics.json" in e["outputs"]
            assert f"{out}/{algo}/metrics.json" not in [p for p in e["outputs"] if p == f"{out}/metrics.json"]
            if e["family"] == "E4_controller":
                # main: --output-dir is the seed dir; --export-plan stays <seed>/<algo>/plan.json
                assert out == f"results/e4/seed{e['seed']}"
                assert exp == f"{out}/{algo}/plan.json"
            else:
                # ablation: --output-dir is .../ablate/<label>; --export-plan stays <label>/plan.json
                assert out.startswith(f"results/e4/seed{e['seed']}/ablate/")
                assert exp == f"{out}/plan.json"
    ecc = next(e for e in m["entries"] if e["id"] == "E2-capacity-head-s0")
    ac = ecc["args"]
    for flag, val in (
        ("--probe-limit", "256"), ("--kd-steps", "100"), ("--batch-size", "16"),
        ("--eval-limit", "512"), ("--support-k", "0"),
    ):
        assert flag in ac and ac[ac.index(flag) + 1] == val, (flag, val)
    # exhaustive is optional with reduced env, not in core; full plan enumeration never appears
    ex = next(e for e in m["entries"] if e["id"] == "E4-exhaustive-reduced-s0")
    assert ex["tier"] == "optional" and ex["optional"] is True
    assert "--max-exhaustive-plans" in ex["args"] and ex["args"][ex["args"].index("--max-exhaustive-plans") + 1] == "200"
    assert ex["args"][ex["args"].index("--probe-limit") + 1] == "32"
    assert ex["args"][ex["args"].index("--kd-steps") + 1] == "8"
    assert ex["args"][ex["args"].index("--state-limit") + 1] == "32"
    assert ex["args"][ex["args"].index("--eval-episodes") + 1] == "1"
    assert ex["args"][ex["args"].index("--output-dir") + 1] == "results/e4/seed0/ablate/exhaustive-reduced"
    assert ex["outputs"] == [
        "results/e4/seed0/ablate/exhaustive-reduced/exhaustive/metrics.json",
        "results/e4/seed0/ablate/exhaustive-reduced/plan.json",
    ]
    assert all(not (e["script"] == "scripts/train_controller.py" and e["id"].startswith("E4-exhaustive")
                    and e["tier"] == "core") for e in m["entries"])

    # E5 final MUST read the val-test dumps (not val-dev), with --final, --seed 0, qa_val_test
    fin = next(e for e in m["entries"] if e["id"] == "E5-final-main")
    af = fin["args"]
    i_pd = af.index("--predictions-dir")
    pd = af[i_pd + 1:i_pd + 5]
    assert len(pd) == 4
    assert all(p.startswith("results/e5/predictions-valtest/main/") for p in pd)
    assert all("predictions-valtest" in p for p in pd)
    assert "--final" in af and "--qa-file" in af
    assert af[af.index("--seed") + 1] == "0"
    assert af[af.index("--run-label") + 1] == "main-valtest"
    assert fin["depends_on"] == [
        "Dump-valtest-main-A-color-medium", "Dump-valtest-main-B-shape-medium",
        "Dump-valtest-main-C-spatial-medium", "Dump-valtest-main-D-count-medium",
    ]
    finn = next(e for e in m["entries"] if e["id"] == "E5-final-none")
    i_pdn = finn["args"].index("--predictions-dir")
    pdn = finn["args"][i_pdn + 1:i_pdn + 5]
    assert all(p.startswith("results/e5/predictions-valtest/none/") for p in pdn)
    # final entries are final_only and distinct from dev (`--final` never on dev E5)
    dev_e5 = next(e for e in m["entries"] if e["id"] == "E5-main-pa-pb-s0")
    assert "--final" not in dev_e5["args"]
    assert all("predictions-valtest" not in tok for tok in dev_e5["args"])


def test_build_matrix_blocks_when_e3_missing(tmp_path):
    root = _fake_root(tmp_path, with_e3=False)
    audit = _audit(
        **{
            "scripts/train_distill.py": {
                "script": "scripts/train_distill.py", "exists": False, "flags": [],
                "help_exit_code": None, "error": None,
            }
        }
    )
    m = AB.build_matrix(root, python="python", audit=audit)
    e3 = next(e for e in m["entries"] if e["id"] == "E3-path-s0")
    assert e3["status"] == "blocked" and e3["command"] is None
    assert "script_missing" in (e3["blocked_reason"] or "")
    e4 = next(e for e in m["entries"] if e["id"] == "E4-ppo-s0")
    # flags are real, but the E3 topology dependency is missing -> blocked, command kept for audit
    assert e4["status"] == "blocked" and e4["command"] is not None
    assert "requires_missing" in (e4["blocked_reason"] or "")
    assert next(e for e in m["entries"] if e["id"] == "E3-path-s0")["status"] == "blocked"


def test_build_matrix_blocks_unknown_flag(tmp_path):
    root = _fake_root(tmp_path)
    audit = _audit()
    audit["scripts/train_adapt.py"]["flags"] = [
        f for f in audit["scripts/train_adapt.py"]["flags"] if f != "--kd-teacher"
    ]
    m = AB.build_matrix(root, python="python", audit=audit)
    kd = next(e for e in m["entries"] if e["id"] == "E2-kd-s0")
    assert kd["status"] == "blocked" and kd["command"] is None
    assert "unknown_flags" in (kd["blocked_reason"] or "")
    assert "--kd-teacher" in (kd["blocked_reason"] or "")
    # other entries remain ready
    assert next(e for e in m["entries"] if e["id"] == "E2-K4-s0")["status"] == "ready"


def test_build_matrix_no_final(tmp_path):
    root = _fake_root(tmp_path)
    m = AB.build_matrix(root, python="python", audit=_audit(), include_final=False)
    assert not any(e["dimension"] == "final_val_test" for e in m["entries"])
    assert not any(e["final_only"] for e in m["entries"])


# ---------------------------------------------------------------------------
# Execute / resume
# ---------------------------------------------------------------------------


def test_execute_entries_resume_and_prereq(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    (root / "exists.txt").write_text("ok", encoding="utf-8")
    entries = [
        {
            "id": "ok-entry",
            "status": "ready",
            "command": [sys.executable, "-c", "print('hello')"],
            "prerequisites": ["exists.txt"],
        },
        {
            "id": "missing-prereq",
            "status": "ready",
            "command": [sys.executable, "-c", "raise SystemExit(9)"],
            "prerequisites": ["does-not-exist.txt"],
        },
        {
            "id": "failing",
            "status": "ready",
            "command": [sys.executable, "-c", "raise SystemExit(3)"],
            "prerequisites": [],
        },
        {
            "id": "blocked-entry",
            "status": "blocked",
            "command": None,
            "blocked_reason": "script_missing",
            "prerequisites": [],
        },
    ]
    state_path = tmp_path / "state.json"
    log_dir = tmp_path / "logs"
    st = AB.execute_entries(entries, root=root, state_path=state_path, log_dir=log_dir)
    assert st["entries"]["ok-entry"]["status"] == "done"
    assert st["entries"]["ok-entry"]["returncode"] == 0
    assert st["entries"]["missing-prereq"]["status"] == "skipped_prereq"
    assert st["entries"]["failing"]["status"] == "failed"
    assert st["entries"]["failing"]["returncode"] == 3
    assert st["entries"]["blocked-entry"]["status"] == "blocked"
    assert (log_dir / "ok-entry.log").is_file()
    assert "hello" in (log_dir / "ok-entry.log").read_text(encoding="utf-8")
    # resume: done entry is skipped; failed/skipped are retried (attempts increments)
    st2 = AB.execute_entries(entries, root=root, state_path=state_path, log_dir=log_dir)
    assert st2["entries"]["ok-entry"]["attempts"] == 1
    assert st2["entries"]["failing"]["attempts"] == 2
    assert st2["entries"]["missing-prereq"]["status"] == "skipped_prereq"
    # --force re-runs done
    st3 = AB.execute_entries(entries, root=root, state_path=state_path, log_dir=log_dir, force=True)
    assert st3["entries"]["ok-entry"]["attempts"] == 2
    # --only unknown id raises
    with pytest.raises(ValueError, match="not in manifest"):
        AB.execute_entries(entries, root=root, state_path=state_path, log_dir=log_dir, only=["nope"])
    # --only restricts
    st4 = AB.execute_entries(entries, root=root, state_path=state_path, log_dir=log_dir, only=["ok-entry"], force=True)
    assert st4["entries"]["ok-entry"]["status"] == "done"


def test_load_state_tolerates_missing_and_bad_file(tmp_path):
    p = tmp_path / "state.json"
    assert AB.load_state(p)["entries"] == {}
    p.write_text("not json", encoding="utf-8")
    assert AB.load_state(p)["entries"] == {}
    AB.save_state({"schema_version": 1, "entries": {"x": {"status": "done"}}}, p)
    assert AB.load_state(p)["entries"]["x"]["status"] == "done"


def test_smoke_profile_preserves_small_budgets(tmp_path):
    root = _fake_root(tmp_path)
    m = AB.build_matrix(root, python="python", audit=_audit(), profile="smoke")
    assert m["profile"] == "smoke"
    assert m["profile_params"]["E3"]["probe_limit"] == 8
    e3 = next(e for e in m["entries"] if e["id"] == "E3-path-s0")
    a = e3["args"]
    assert a[a.index("--probe-limit") + 1] == "8"
    assert a[a.index("--state-limit") + 1] == "8"
    assert a[a.index("--kd-steps") + 1] == "1"
    assert a[a.index("--batch-size") + 1] == "4"
    assert a[a.index("--eval-limit") + 1] == "16"
    assert a[a.index("--episode-seed") + 1] == "0"
    e4 = next(e for e in m["entries"] if e["id"] == "E4-ppo-s0")
    b = e4["args"]
    assert b[b.index("--episodes") + 1] == "8"
    assert b[b.index("--eval-episodes") + 1] == "4"
    assert b[b.index("--probe-limit") + 1] == "8"
    assert b[b.index("--state-limit") + 1] == "16"
    assert b[b.index("--final-limit") + 1] == "16"
    assert all(e["profile"] == "smoke" for e in m["entries"])
    with pytest.raises(ValueError, match="unknown profile"):
        AB.build_matrix(root, python="python", audit=_audit(), profile="nope")


def test_e4_output_paths_match_controller_layout(tmp_path):
    """Regression: train_controller writes <output-dir>/<algo>/metrics.json and
    plan_best.json; --export-plan is written verbatim (single --algo)."""
    root = _fake_root(tmp_path)
    m = AB.build_matrix(root, python="python", audit=_audit())
    e4 = next(e for e in m["entries"] if e["id"] == "E4-ppo-s0")
    a = e4["args"]
    assert a[a.index("--output-dir") + 1] == "results/e4/seed0"
    assert a[a.index("--export-plan") + 1] == "results/e4/seed0/ppo/plan.json"
    assert e4["outputs"] == [
        "results/e4/seed0/ppo/metrics.json",
        "results/e4/seed0/ppo/plan.json",
    ]
    # ablation: command keeps .../ablate/<label>; actual files add <algo>/; plan path unchanged
    abl = next(e for e in m["entries"] if e["id"] == "E4-ppo-B3-T4-s0")
    b = abl["args"]
    assert b[b.index("--output-dir") + 1] == "results/e4/seed0/ablate/B3-T4"
    assert b[b.index("--export-plan") + 1] == "results/e4/seed0/ablate/B3-T4/plan.json"
    assert abl["outputs"] == [
        "results/e4/seed0/ablate/B3-T4/ppo/metrics.json",
        "results/e4/seed0/ablate/B3-T4/plan.json",
    ]
    # each main E4 algo uses --output-dir results/e4/seed<S>, export-plan <seed>/<algo>/plan.json
    for e in m["entries"]:
        if e["family"] == "E4_controller":
            aa = e["args"]
            assert aa[aa.index("--output-dir") + 1] == f"results/e4/seed{e['seed']}"
            assert aa[aa.index("--export-plan") + 1] == f"results/e4/seed{e['seed']}/{aa[aa.index('--algo') + 1]}/plan.json"
