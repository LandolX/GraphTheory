"""Paired statistical tests for ADTL E6.

This module is deliberately dependency-light: numpy is required, scipy is
optional (used for the Wilcoxon signed-rank test when available).  The
functions are deterministic given a ``seed`` and return JSON-serialisable
dictionaries so that E6 aggregation can record them verbatim.

Design notes
------------
* Inputs are *paired* observations (per-question correctness, or per-seed
  metrics).  Two shapes are accepted:
    - two mappings ``id -> number`` (or ``id -> {"correct": ...}``),
    - two sequences of records with ``id`` + ``correct`` keys,
    - two equal-length numeric arrays (positions are the pairing).
  For record/mapping inputs, alignment is by id.  Missing ids are an error by
  default; ``on_missing="drop"`` keeps the intersection and records how many
  ids were dropped on each side.
* Zero differences are handled explicitly:
    - bootstrap: CI collapses to the observed constant difference;
    - permutation: zeros are removed from the sign-flip space (they carry no
      information); if every difference is zero, p = 1.0;
    - Wilcoxon: zeros are dropped (``zero_method="wilcox"``); if none remain,
      statistic = 0, p = 1.0;
    - effect size: Cohen's d_z is 0.0 when all differences are zero and
      +/-inf when the difference is constant but non-zero (n >= 2).
* Pairwise tests are two-sided by default.  Permutation tests enumerate all
  sign patterns exactly when the number of non-zero differences is <= 12
  (4096 patterns), otherwise they use Monte-Carlo sign flips with the
  ``(count + 1) / (n_permutations + 1)`` correction.
* This module performs no multiple-comparison adjustment implicitly; use
  :func:`holm_bonferroni` on the collected p-values (E6 does this in
  ``aggregate.py``).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

try:  # scipy is optional at runtime (the local .venv has scipy 1.15.3)
    from scipy import stats as _scipy_stats  # type: ignore

    _HAVE_SCIPY = True
except Exception:  # pragma: no cover - exercised on machines without scipy
    _scipy_stats = None
    _HAVE_SCIPY = False

__all__ = [
    "AnalysisError",
    "AlignmentError",
    "PairedSample",
    "scipy_available",
    "read_correctness_jsonl",
    "rows_to_correctness",
    "align_paired",
    "paired_bootstrap_ci",
    "paired_permutation_test",
    "wilcoxon_signed_rank",
    "holm_bonferroni",
    "summarize",
    "mean_std_string",
    "paired_effect_size",
    "paired_summary",
    "bootstrap_mean_ci",
]

ID_KEYS = ("id", "qa_id", "question_id", "question_index")
CORRECT_KEYS = ("correct", "is_correct", "exact_match", "pa_score")
FAILED_KEYS = ("execution_failed", "execution_failure", "failed")


class AnalysisError(ValueError):
    """Base error for analysis helpers."""


class AlignmentError(AnalysisError):
    """Raised when two paired inputs cannot be aligned."""


# ---------------------------------------------------------------------------
# Input normalisation
# ---------------------------------------------------------------------------


def _first_key(d: Mapping[str, Any], keys: Sequence[str]) -> str | None:
    for k in keys:
        if k in d:
            return k
    return None


def _as_number(value: Any, *, where: str = "value") -> float:
    if isinstance(value, (bool, int, float, np.bool_, np.integer, np.floating)):
        f = float(value)
    elif isinstance(value, Mapping):
        k = _first_key(value, CORRECT_KEYS)
        if k is None:
            raise AnalysisError(f"{where}: mapping has no correctness key ({CORRECT_KEYS})")
        return _as_number(value[k], where=where)
    else:
        raise AnalysisError(f"{where}: expected a number/bool, got {type(value).__name__}")
    if not math.isfinite(f):
        raise AnalysisError(f"{where}: non-finite correctness value {f!r}")
    return f


def _value_to_correct(value: Any, *, where: str) -> float:
    """Convert one observation to a number, honouring execution_failed.

    ``correct`` may be bool/0-1 (per-question) or a float in [0, 1] (E5 P-A
    ``per_question_pa.jsonl`` rows average over S(t)).  If ``correct`` is
    absent but ``execution_failed`` is true, the observation counts as 0.0.
    """
    if isinstance(value, Mapping):
        k = _first_key(value, CORRECT_KEYS)
        if k is not None:
            return _as_number(value[k], where=where)
        fk = _first_key(value, FAILED_KEYS)
        if fk is not None:
            return 0.0 if bool(value[fk]) else _raise_missing_correct(where)
        raise AnalysisError(f"{where}: mapping has neither correctness nor execution_failed key")
    return _as_number(value, where=where)


def _raise_missing_correct(where: str) -> float:
    raise AnalysisError(
        f"{where}: has execution_failed=false but no correctness key ({CORRECT_KEYS})"
    )


def rows_to_correctness(
    rows: Iterable[Mapping[str, Any]],
    *,
    id_keys: Sequence[str] = ID_KEYS,
) -> dict[str, float]:
    """Convert per-question records into an ordered ``id -> correctness`` map.

    Duplicate ids are an error (they would make alignment ambiguous).
    Missing/None ids and missing correctness are errors.
    """
    out: dict[str, float] = {}
    duplicates: list[str] = []
    for i, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise AnalysisError(f"row {i}: expected mapping, got {type(row).__name__}")
        ik = _first_key(row, id_keys)
        if ik is None:
            raise AnalysisError(f"row {i}: no id key among {tuple(id_keys)}")
        raw_id = row[ik]
        if raw_id is None or (isinstance(raw_id, str) and raw_id == ""):
            raise AnalysisError(f"row {i}: empty id")
        key = str(raw_id)
        if key in out:
            duplicates.append(key)
            continue
        out[key] = _value_to_correct(row, where=f"row {i} (id={key})")
    if duplicates:
        raise AnalysisError(
            f"duplicate ids in per-question rows ({len(duplicates)}): {duplicates[:5]}"
        )
    return out


def read_correctness_jsonl(
    path: str | Path,
    *,
    id_keys: Sequence[str] = ID_KEYS,
) -> dict[str, float]:
    """Read a per-question JSONL file into an ``id -> correctness`` mapping."""
    p = Path(path)
    rows: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise AnalysisError(f"{p}:{lineno}: invalid JSON: {exc}") from exc
    return rows_to_correctness(rows, id_keys=id_keys)


@dataclass
class PairedSample:
    """Aligned paired observations (``a`` vs ``b``)."""

    ids: list[str] | None
    a: np.ndarray
    b: np.ndarray
    n_dropped_a: int = 0
    n_dropped_b: int = 0
    n_union: int = 0
    notes: list[str] = field(default_factory=list)

    @property
    def n(self) -> int:
        return int(self.a.size)

    @property
    def diff(self) -> np.ndarray:
        return self.a - self.b

    @property
    def mean_a(self) -> float:
        return float(np.mean(self.a)) if self.n else float("nan")

    @property
    def mean_b(self) -> float:
        return float(np.mean(self.b)) if self.n else float("nan")

    @property
    def mean_diff(self) -> float:
        return float(np.mean(self.a - self.b)) if self.n else float("nan")

    def alignment_info(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "n_dropped_a": int(self.n_dropped_a),
            "n_dropped_b": int(self.n_dropped_b),
            "n_union": int(self.n_union),
            "notes": list(self.notes),
        }


def _mapping_from_obj(
    obj: Any,
    *,
    name: str,
    id_keys: Sequence[str] = ID_KEYS,
) -> dict[str, float] | None:
    """Return an ordered id->value map if ``obj`` is mapping/records, else None."""
    if isinstance(obj, Mapping):
        # Could be id -> value, or a single row dict with id/correct.
        if _first_key(obj, CORRECT_KEYS) is not None and _first_key(obj, id_keys) is not None:
            return rows_to_correctness([obj], id_keys=id_keys)
        out: dict[str, float] = {}
        for k, v in obj.items():
            if k in ID_KEYS and _first_key(obj, CORRECT_KEYS) is not None:
                # handled above; defensive
                return rows_to_correctness([obj], id_keys=id_keys)
            out[str(k)] = _value_to_correct(v, where=f"{name}[{k!r}]")
        return out
    if isinstance(obj, (list, tuple)):
        if len(obj) == 0:
            return None
        if all(isinstance(x, Mapping) for x in obj):
            # Records (may or may not have id keys; if none, let caller treat as arrays)
            first = obj[0]
            if _first_key(first, id_keys) is not None:
                return rows_to_correctness(obj, id_keys=id_keys)
            return None
        return None
    return None


def _sample_from_arrays(a: Sequence[Any], b: Sequence[Any]) -> PairedSample:
    aa = np.asarray([_as_number(x, where="a") for x in a], dtype=float)
    bb = np.asarray([_as_number(x, where="b") for x in b], dtype=float)
    if aa.size != bb.size:
        raise AlignmentError(
            f"paired arrays have different lengths (a={aa.size}, b={bb.size}); use id mappings to align"
        )
    return PairedSample(ids=None, a=aa, b=bb, n_union=int(aa.size))


def align_paired(
    a: Any,
    b: Any,
    *,
    on_missing: str = "error",
    id_keys: Sequence[str] = ID_KEYS,
) -> PairedSample:
    """Align two paired inputs.

    Parameters
    ----------
    a, b:
        Mapping ``id -> correctness``, sequence of per-question records
        (``id`` + ``correct``), or equal-length numeric arrays.  ``a`` may be a
        :class:`PairedSample` and ``b`` must then be ``None`` (handled by
        :func:`_ensure_sample`).
    on_missing:
        ``"error"`` (default) raises :class:`AlignmentError` if the id sets
        differ; ``"drop"`` keeps the intersection and records dropped counts.
    """
    if on_missing not in ("error", "drop"):
        raise AnalysisError(f"on_missing must be 'error' or 'drop', got {on_missing!r}")
    ma = _mapping_from_obj(a, name="a", id_keys=id_keys)
    mb = _mapping_from_obj(b, name="b", id_keys=id_keys)
    if ma is not None and mb is not None:
        only_a = [k for k in ma if k not in mb]
        only_b = [k for k in mb if k not in ma]
        if (only_a or only_b) and on_missing == "error":
            raise AlignmentError(
                "paired id sets differ: "
                f"{len(only_a)} only in a, {len(only_b)} only in b; "
                f"examples a-only={only_a[:5]}, b-only={only_b[:5]} "
                "(pass on_missing='drop' to keep the intersection)"
            )
        common = [k for k in ma if k in mb]
        if not common:
            raise AlignmentError(
                f"no overlapping ids between a and b (a={len(ma)}, b={len(mb)})"
            )
        ids = [str(k) for k in common]
        aa = np.asarray([ma[k] for k in common], dtype=float)
        bb = np.asarray([mb[k] for k in common], dtype=float)
        return PairedSample(
            ids=ids,
            a=aa,
            b=bb,
            n_dropped_a=len(only_a),
            n_dropped_b=len(only_b),
            n_union=len(set(ma) | set(mb)),
        )
    if ma is not None or mb is not None:
        raise AlignmentError(
            "cannot align an id-keyed input with a positional array; "
            "pass both as mappings/records or both as equal-length arrays"
        )
    return _sample_from_arrays(a, b)


def _ensure_sample(a: Any, b: Any, *, on_missing: str = "error") -> PairedSample:
    if isinstance(a, PairedSample):
        if b is not None:
            raise AnalysisError("pass either a PairedSample or two inputs, not both")
        return a
    if b is None:
        if isinstance(a, (tuple, list)) and len(a) == 2:
            return align_paired(a[0], a[1], on_missing=on_missing)
        raise AnalysisError("b is required unless a is a PairedSample or a 2-tuple of inputs")
    return align_paired(a, b, on_missing=on_missing)


def _require_n(sample: PairedSample, minimum: int = 1) -> None:
    if sample.n < minimum:
        raise AnalysisError(f"need at least {minimum} paired observations, got {sample.n}")


# ---------------------------------------------------------------------------
# Summary statistics / effect size
# ---------------------------------------------------------------------------


def summarize(values: Sequence[float] | np.ndarray, *, ddof: int = 1) -> dict[str, Any]:
    """Mean / std / SEM / min / max for a 1-D sample.

    ``std`` is ``None`` when ``n <= ddof`` (e.g. a single seed): we do not
    pretend the standard deviation is 0.
    """
    arr = np.asarray([_as_number(v, where="values") for v in values], dtype=float)
    n = int(arr.size)
    if n == 0:
        raise AnalysisError("summarize() requires at least one value")
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=ddof)) if n > ddof else None
    sem = (std / math.sqrt(n)) if (std is not None and n > 0) else None
    return {
        "n": n,
        "ddof": int(ddof),
        "mean": mean,
        "std": std,
        "sem": sem,
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean_std": mean_std_string(mean, std),
    }


def mean_std_string(mean: float, std: float | None, *, precision: int = 4) -> str:
    if std is None:
        return f"{mean:.{precision}f} ± n/a"
    return f"{mean:.{precision}f} ± {std:.{precision}f}"


def _normal_two_sided_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def _normal_one_sided_p(z: float, alternative: str) -> float:
    if alternative == "greater":
        return 0.5 * math.erfc(z / math.sqrt(2.0))
    if alternative == "less":
        return 0.5 * math.erfc(-z / math.sqrt(2.0))
    return _normal_two_sided_p(z)


def paired_effect_size(a: Any, b: Any = None, *, on_missing: str = "error") -> dict[str, Any]:
    """Paired effect sizes: mean difference, Cohen's d_z and relative diff.

    ``cohens_dz = mean(d) / std(d, ddof=1)``.  If all differences are equal:
    d_z = 0.0 for a zero difference and +/-inf for a constant non-zero
    difference (std=0, undefined; we report it explicitly instead of NaN).
    """
    sample = _ensure_sample(a, b, on_missing=on_missing)
    _require_n(sample)
    d = sample.diff
    mean_d = float(np.mean(d))
    std_d = float(np.std(d, ddof=1)) if sample.n > 1 else None
    if std_d is None:
        dz = None
        note = "n=1: paired d_z undefined"
    elif std_d == 0.0:
        dz = 0.0 if mean_d == 0.0 else math.copysign(math.inf, mean_d)
        note = "zero variance of differences: d_z is 0 or +/-inf by convention"
    else:
        dz = mean_d / std_d
        note = ""
    mean_b = sample.mean_b
    rel = (mean_d / mean_b) if mean_b != 0.0 else None
    return {
        "n": sample.n,
        "mean_a": sample.mean_a,
        "mean_b": mean_b,
        "mean_diff": mean_d,
        "std_diff": std_d,
        "cohens_dz": dz,
        "relative_diff": rel,
        "n_dropped_a": sample.n_dropped_a,
        "n_dropped_b": sample.n_dropped_b,
        "note": note,
        "alignment": sample.alignment_info(),
    }


# ---------------------------------------------------------------------------
# Paired bootstrap CI
# ---------------------------------------------------------------------------


def _bootstrap_means(diffs: np.ndarray, n_resamples: int, rng: np.random.Generator) -> np.ndarray:
    n = int(diffs.size)
    out = np.empty(int(n_resamples), dtype=float)
    # Bound memory: ~5e6 float64 entries per chunk (~40 MB)
    chunk = max(1, min(int(n_resamples), int(5_000_000 // max(n, 1))))
    pos = 0
    while pos < n_resamples:
        m = min(chunk, n_resamples - pos)
        idx = rng.integers(0, n, size=(m, n))
        out[pos : pos + m] = diffs[idx].mean(axis=1)
        pos += m
    return out


def paired_bootstrap_ci(
    a: Any,
    b: Any = None,
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
    on_missing: str = "error",
) -> dict[str, Any]:
    """Percentile bootstrap CI for the paired mean difference ``mean(a - b)``."""
    sample = _ensure_sample(a, b, on_missing=on_missing)
    _require_n(sample)
    if n_resamples < 1:
        raise AnalysisError("n_resamples must be >= 1")
    if not (0.0 < alpha < 1.0):
        raise AnalysisError("alpha must be in (0, 1)")
    diffs = sample.diff
    rng = np.random.default_rng(int(seed))
    means = _bootstrap_means(diffs, int(n_resamples), rng)
    lo, hi = np.percentile(means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    estimate = float(np.mean(diffs))
    return {
        "test": "paired_bootstrap_ci",
        "statistic": "mean_diff",
        "estimate": estimate,
        "ci_low": float(lo),
        "ci_high": float(hi),
        "alpha": float(alpha),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "n": sample.n,
        "n_dropped_a": sample.n_dropped_a,
        "n_dropped_b": sample.n_dropped_b,
        "mean_a": sample.mean_a,
        "mean_b": sample.mean_b,
        "method": "percentile",
    }


def bootstrap_mean_ci(
    values: Sequence[float] | np.ndarray,
    *,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> dict[str, Any]:
    """Percentile bootstrap CI for the mean of one sample (e.g. seed means)."""
    arr = np.asarray([_as_number(v, where="values") for v in values], dtype=float)
    if arr.size == 0:
        raise AnalysisError("bootstrap_mean_ci() requires at least one value")
    if n_resamples < 1:
        raise AnalysisError("n_resamples must be >= 1")
    if not (0.0 < alpha < 1.0):
        raise AnalysisError("alpha must be in (0, 1)")
    rng = np.random.default_rng(int(seed))
    means = _bootstrap_means(arr, int(n_resamples), rng)
    lo, hi = np.percentile(means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {
        "test": "bootstrap_mean_ci",
        "estimate": float(np.mean(arr)),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "alpha": float(alpha),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
        "n": int(arr.size),
        "method": "percentile",
    }


# ---------------------------------------------------------------------------
# Paired permutation test (sign-flip)
# ---------------------------------------------------------------------------


def paired_permutation_test(
    a: Any,
    b: Any = None,
    *,
    n_permutations: int = 10_000,
    alternative: str = "two-sided",
    seed: int = 0,
    exact_max: int = 12,
    on_missing: str = "error",
) -> dict[str, Any]:
    """Paired sign-flip permutation test for ``mean(a - b) == 0``.

    Zero differences carry no information and are removed from the sign-flip
    space.  If at most ``exact_max`` non-zero differences remain, all
    ``2**m`` sign patterns are enumerated; otherwise Monte-Carlo flips are
    drawn with ``(count + 1) / (n_permutations + 1)``.
    """
    if alternative not in ("two-sided", "greater", "less"):
        raise AnalysisError(f"invalid alternative {alternative!r}")
    sample = _ensure_sample(a, b, on_missing=on_missing)
    _require_n(sample)
    if n_permutations < 1:
        raise AnalysisError("n_permutations must be >= 1")
    d = sample.diff
    nz = d[d != 0.0]
    m = int(nz.size)
    n_zero = int(sample.n - m)
    observed_sum = float(np.sum(nz))
    observed_mean = float(observed_sum / sample.n) if sample.n else float("nan")
    eps = 1e-12
    notes: list[str] = []
    if m == 0:
        return {
            "test": "paired_permutation",
            "statistic": "mean_diff",
            "observed": 0.0,
            "p_value": 1.0,
            "alternative": alternative,
            "exact": True,
            "n": sample.n,
            "n_nonzero": 0,
            "n_zero": n_zero,
            "n_permutations": 1,
            "seed": int(seed),
            "n_dropped_a": sample.n_dropped_a,
            "n_dropped_b": sample.n_dropped_b,
            "notes": ["all paired differences are zero; p=1.0"],
        }
    if m <= int(exact_max):
        # Explicit sign patterns: rows = all sign vectors for the m non-zero diffs.
        patterns = np.arange(1 << m, dtype=np.int64)[:, None]
        bits = (patterns >> np.arange(m, dtype=np.int64)[None, :]) & 1
        signs = 2.0 * bits - 1.0  # (2^m, m), each +/-1
        sums = signs @ nz
        if alternative == "two-sided":
            count = int(np.sum(np.abs(sums) >= abs(observed_sum) - eps))
        elif alternative == "greater":
            count = int(np.sum(sums >= observed_sum - eps))
        else:
            count = int(np.sum(sums <= observed_sum + eps))
        p = count / float(1 << m)
        used = 1 << m
        exact = True
        return {
            "test": "paired_permutation",
            "statistic": "mean_diff",
            "observed": observed_mean,
            "p_value": float(min(1.0, max(0.0, p))),
            "alternative": alternative,
            "exact": exact,
            "n": sample.n,
            "n_nonzero": m,
            "n_zero": n_zero,
            "n_permutations": int(used),
            "count": int(count),
            "seed": int(seed),
            "n_dropped_a": sample.n_dropped_a,
            "n_dropped_b": sample.n_dropped_b,
            "notes": notes,
        }
    rng = np.random.default_rng(int(seed))
    rng_shifts = int(n_permutations)
    count = 0
    done = 0
    chunk = max(1, min(rng_shifts, int(2_000_000 // max(m, 1))))
    while done < rng_shifts:
        c = min(chunk, rng_shifts - done)
        bits = rng.integers(0, 2, size=(c, m), dtype=np.int8)
        signs = 2.0 * bits - 1.0
        sums = signs @ nz
        if alternative == "two-sided":
            count += int(np.sum(np.abs(sums) >= abs(observed_sum) - eps))
        elif alternative == "greater":
            count += int(np.sum(sums >= observed_sum - eps))
        else:
            count += int(np.sum(sums <= observed_sum + eps))
        done += c
    p = (count + 1) / (rng_shifts + 1)
    return {
        "test": "paired_permutation",
        "statistic": "mean_diff",
        "observed": observed_mean,
        "p_value": float(min(1.0, max(0.0, p))),
        "alternative": alternative,
        "exact": False,
        "n": sample.n,
        "n_nonzero": m,
        "n_zero": n_zero,
        "n_permutations": int(rng_shifts),
        "count": int(count),
        "seed": int(seed),
        "n_dropped_a": sample.n_dropped_a,
        "n_dropped_b": sample.n_dropped_b,
        "notes": notes,
    }


# ---------------------------------------------------------------------------
# Wilcoxon signed-rank
# ---------------------------------------------------------------------------


def scipy_available() -> bool:
    """Whether scipy was importable (Wilcoxon uses it when available)."""
    return bool(_HAVE_SCIPY)


def _wilcoxon_fallback_normal(
    diffs: np.ndarray, *, alternative: str, zero_method: str
) -> dict[str, Any]:
    """Pure-numpy normal approximation for the Wilcoxon signed-rank test.

    Used only when scipy is missing (or ``force_fallback=True``).  Zeros are
    dropped under ``zero_method="wilcox"``; ties receive average ranks and the
    tie correction is applied to the variance.  Continuity correction ±0.5 is
    applied.  This is an approximation, not an exact small-sample test.
    """
    if zero_method != "wilcox":
        raise AnalysisError(
            f"pure-numpy Wilcoxon fallback supports zero_method='wilcox' only, got {zero_method!r}"
        )
    nz = diffs[diffs != 0.0]
    n = int(nz.size)
    if n == 0:
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "n_nonzero": 0,
            "note": "no non-zero differences; p=1.0",
        }
    absd = np.abs(nz)
    order = np.argsort(absd, kind="mergesort")
    ranks_sorted = np.empty(n, dtype=float)
    # average ranks for ties
    i = 0
    tie_groups: list[int] = []
    while i < n:
        j = i
        while j + 1 < n and absd[order[j + 1]] == absd[order[i]]:
            j += 1
        avg_rank = (i + 1 + j + 1) / 2.0
        ranks_sorted[i : j + 1] = avg_rank
        tie_groups.append(j - i + 1)
        i = j + 1
    ranks = np.empty(n, dtype=float)
    ranks[order] = ranks_sorted
    r_plus = float(np.sum(ranks[nz > 0]))
    r_minus = float(np.sum(ranks[nz < 0]))
    statistic = min(r_plus, r_minus)
    mean = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0
    tie_corr = sum(t**3 - t for t in tie_groups) / 48.0
    var = var - tie_corr
    if var <= 0.0:
        return {
            "statistic": float(statistic),
            "p_value": 1.0,
            "n_nonzero": n,
            "note": "zero variance after tie correction; p=1.0",
        }
    sd = math.sqrt(var)
    z = (r_plus - mean) / sd
    if alternative == "two-sided":
        zc = (abs(r_plus - mean) - 0.5) / sd
        if zc < 0:
            zc = 0.0
        p = _normal_two_sided_p(zc)
    elif alternative == "greater":
        zc = (r_plus - mean - 0.5) / sd
        p = 0.5 * math.erfc(zc / math.sqrt(2.0))
    elif alternative == "less":
        zc = (r_plus - mean + 0.5) / sd
        p = 0.5 * math.erfc(-zc / math.sqrt(2.0))
    else:  # pragma: no cover - guarded earlier
        raise AnalysisError(f"invalid alternative {alternative!r}")
    p = float(min(1.0, max(0.0, p)))
    return {
        "statistic": float(statistic),
        "p_value": p,
        "n_nonzero": n,
        "z": float(z),
        "note": "numpy normal approximation with tie/continuity correction",
    }


def wilcoxon_signed_rank(
    a: Any,
    b: Any = None,
    *,
    alternative: str = "two-sided",
    zero_method: str = "wilcox",
    force_fallback: bool = False,
    on_missing: str = "error",
) -> dict[str, Any]:
    """Wilcoxon signed-rank test on paired observations.

    Uses ``scipy.stats.wilcoxon`` when available; otherwise (or with
    ``force_fallback=True``) uses a documented pure-numpy normal
    approximation.  Zero differences follow ``zero_method`` (default
    ``"wilcox"`` drops them).  If no non-zero differences remain, returns
    statistic=0, p=1.0 with a note (no test is performed).
    """
    if alternative not in ("two-sided", "greater", "less"):
        raise AnalysisError(f"invalid alternative {alternative!r}")
    if zero_method not in ("wilcox", "pratt", "zsplit"):
        raise AnalysisError(f"invalid zero_method {zero_method!r}")
    sample = _ensure_sample(a, b, on_missing=on_missing)
    _require_n(sample)
    d = sample.diff
    n_zero = int(np.sum(d == 0.0))
    m = int(sample.n - n_zero)
    base = {
        "test": "wilcoxon_signed_rank",
        "alternative": alternative,
        "zero_method": zero_method,
        "n": sample.n,
        "n_nonzero": m,
        "n_zero": n_zero,
        "n_dropped_a": sample.n_dropped_a,
        "n_dropped_b": sample.n_dropped_b,
    }
    if m == 0:
        base.update(
            statistic=0.0,
            p_value=1.0,
            method="none",
            notes=["all paired differences are zero; no test performed (p=1.0)"],
        )
        return base
    use_fallback = force_fallback or not _HAVE_SCIPY
    notes: list[str] = []
    if not use_fallback:
        try:
            import warnings as _warnings

            # scipy's method="auto" falls back to the normal approximation when
            # the *input* contains zeros (even with zero_method="wilcox").
            # Drop zeros ourselves so that small, tie-free samples use the exact
            # null distribution, matching the documentation in this module.
            d_used = d[d != 0.0] if zero_method == "wilcox" else d
            with _warnings.catch_warnings():
                _warnings.simplefilter("ignore")
                res = _scipy_stats.wilcoxon(
                    d_used,
                    alternative=alternative,
                    zero_method=zero_method,
                    method="auto",
                )
            stat = float(res.statistic)
            p = float(res.pvalue)
            if not (math.isfinite(stat) and math.isfinite(p)):
                raise ValueError("scipy returned non-finite result")
            base.update(
                statistic=stat,
                p_value=float(min(1.0, max(0.0, p))),
                method="scipy",
                notes=notes,
            )
            return base
        except Exception as exc:  # fall back with a clear note
            notes.append(f"scipy wilcoxon failed ({type(exc).__name__}: {exc}); used numpy fallback")
            use_fallback = True
    if use_fallback:
        fb = _wilcoxon_fallback_normal(d, alternative=alternative, zero_method=zero_method)
        base.update(
            statistic=fb["statistic"],
            p_value=fb["p_value"],
            method="numpy_fallback_normal",
            notes=notes + [fb.get("note", "numpy fallback")],
        )
        return base
    raise AnalysisError("unreachable")  # pragma: no cover


# ---------------------------------------------------------------------------
# Holm-Bonferroni
# ---------------------------------------------------------------------------


def holm_bonferroni(
    p_values: Sequence[float] | Mapping[str, float],
    *,
    alpha: float = 0.05,
    labels: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Holm-Bonferroni step-down adjustment for a family of p-values.

    Returns adjusted p-values in the *input order*; ``reject`` is true when
    the adjusted p-value is <= alpha.  Ordering uses stable sort, so equal
    p-values are handled deterministically.
    """
    if not (0.0 < alpha < 1.0):
        raise AnalysisError("alpha must be in (0, 1)")
    if isinstance(p_values, Mapping):
        lab = list(p_values.keys())
        raw = [p_values[k] for k in lab]
    else:
        raw = list(p_values)
        lab = list(labels) if labels is not None else [str(i) for i in range(len(raw))]
    if labels is not None and isinstance(p_values, Mapping):
        raise AnalysisError("pass labels only with a sequence of p-values")
    m = len(raw)
    if len(lab) != m:
        raise AnalysisError(f"labels length {len(lab)} != number of p-values {m}")
    p = []
    for i, v in enumerate(raw):
        if isinstance(v, (bool, np.bool_)):
            raise AnalysisError(f"p_values[{i}] is bool; expected a float in [0, 1]")
        if isinstance(v, (str, bytes)):
            raise AnalysisError(f"p_values[{i}] must be numeric, got {type(v).__name__}: {v!r}")
        try:
            f = float(v)
        except (TypeError, ValueError) as exc:
            raise AnalysisError(f"p_values[{i}] is not numeric: {v!r}") from exc
        if not math.isfinite(f) or not (0.0 <= f <= 1.0):
            raise AnalysisError(f"p_values[{i}]={v!r} is not a finite probability in [0, 1]")
        p.append(f)
    if m == 0:
        return {
            "method": "holm-bonferroni",
            "alpha": float(alpha),
            "n": 0,
            "labels": [],
            "p_values": [],
            "p_adjusted": [],
            "reject": [],
            "order": [],
        }
    order = sorted(range(m), key=lambda i: (p[i], i))
    adjusted_sorted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        cand = (m - rank) * p[idx]
        running = max(running, cand)
        adjusted_sorted[rank] = min(1.0, running)
    p_adjusted = [0.0] * m
    for rank, idx in enumerate(order):
        p_adjusted[idx] = adjusted_sorted[rank]
    reject = [bool(adj <= alpha) for adj in p_adjusted]
    return {
        "method": "holm-bonferroni",
        "alpha": float(alpha),
        "n": m,
        "labels": lab,
        "p_values": p,
        "p_adjusted": p_adjusted,
        "reject": reject,
        "order": order,
    }


# ---------------------------------------------------------------------------
# One-call paired summary
# ---------------------------------------------------------------------------


def paired_summary(
    a: Any,
    b: Any = None,
    *,
    n_resamples: int = 10_000,
    n_permutations: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
    alternative: str = "two-sided",
    on_missing: str = "error",
    force_wilcoxon_fallback: bool = False,
) -> dict[str, Any]:
    """All paired analyses in one dictionary (bootstrap, permutation, Wilcoxon, effect size)."""
    sample = _ensure_sample(a, b, on_missing=on_missing)
    _require_n(sample)
    boot = paired_bootstrap_ci(sample, n_resamples=n_resamples, alpha=alpha, seed=seed)
    perm = paired_permutation_test(
        sample, n_permutations=n_permutations, alternative=alternative, seed=seed
    )
    wil = wilcoxon_signed_rank(
        sample, alternative=alternative, force_fallback=force_wilcoxon_fallback
    )
    eff = paired_effect_size(sample)
    return {
        "test": "paired_summary",
        "n": sample.n,
        "mean_a": sample.mean_a,
        "mean_b": sample.mean_b,
        "mean_diff": sample.mean_diff,
        "alpha": float(alpha),
        "seed": int(seed),
        "n_resamples": int(n_resamples),
        "n_permutations": int(n_permutations),
        "bootstrap": boot,
        "permutation": perm,
        "wilcoxon": wil,
        "effect_size": eff,
        "alignment": sample.alignment_info(),
    }
