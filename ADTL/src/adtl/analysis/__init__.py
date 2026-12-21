"""ADTL E6 statistical analysis and ablation orchestration package.

Submodules
----------
stats
    Paired bootstrap / permutation / Wilcoxon tests, Holm correction, effect
    sizes (numpy required; scipy optional).
aggregate
    Normalise E3/E4/E5 ``metrics.json`` (+ E5 per-question JSONL) into one
    summary (mean±std, paired tests, Holm, groups, Pareto).
ablation
    Declarative ablation matrix + run manifest for E6 (default dry-run).
"""

from . import aggregate, stats  # noqa: F401

__all__ = ["stats", "aggregate"]
