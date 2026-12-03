# src/tilegen/evolve/meta_evolver.py
#
# The Meta-Evolver: the evolver of the evolver. It mutates the POLICY block
# of `zero.py` (the Zero evolver), validates each variant with static and
# smoke gates, scores it by running ZeroEngine campaigns against sealed
# reference tasks, archives accepted versions under the knowledge store's
# meta directory, and atomically promotes the best one back to zero.py.
# It never touches kernels and never mutates itself — only zero.py's search
# policy is on the mutation surface. Select it with
# ``./run.sh --evolve --strategy meta_evolver``.

from __future__ import annotations

import ast
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Optional

from tilegen.evolve.interface import (
    EvalResult,
    KernelCandidate,
    KernelEvaluator,
    KnowledgeStore,
    SynthesisEngine,
)
from tilegen.evolve.kb_manager import FileKnowledgeStore
from tilegen.ir.ops import VTMKernel
from tilegen.target.spec import TargetSpec

ZERO_PATH = Path(__file__).with_name("zero.py")

_ALLOWED_TOP_MODULES = {
    "__future__", "dataclasses", "json", "math", "pathlib", "random",
    "tilegen", "time", "typing",
}
_FORBIDDEN_CALLS = {"eval", "exec", "compile", "__import__"}
_DYNAMIC_ATTR_CALLS = {"getattr", "setattr"}

_POLICY_KINDS = {
    "plateau_window": "int",
    "variant_mutation_prob": "float",
    "warm_start": "bool",
    "bias_strength": "float",
    "default_generations": "int",
    "default_candidates_per_generation": "int",
}
_MUTATION_RATE = 0.5
_COMPLEXITY_WEIGHT = 0.01 # speedup penalty per 100 added characters

# Symptom -> policy-dim direction map: aggregated inner-campaign telemetry
# guides which POLICY dims the next generation mutates.
_POLICY_BIAS: dict[str, dict[str, int]] = {
    "tensorcore_idle": {"default_candidates_per_generation": +1,
                        "bias_strength": +1},
    "mbarrier_wait_stall": {"variant_mutation_prob": -1},
    "register_spill": {"default_candidates_per_generation": +1},
    "sfu_stall": {"variant_mutation_prob": -1},
    "cta_boundary_stall": {"plateau_window": -1},
}


def policy_bias(telemetry: dict[str, float]) -> dict[str, int]:
    """Map aggregated symptom telemetry to (policy dim -> direction)."""
    out: dict[str, int] = {}
    for symptom, dims in _POLICY_BIAS.items():
        if float(telemetry.get(symptom, 0.0)) > 0.0:
            for dim, direction in dims.items():
                out.setdefault(dim, direction)
    return out


def static_gate(source: str) -> list[str]:
    """Return a list of violations; empty means the source passes."""
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return [f"syntax: {exc}"]
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in _ALLOWED_TOP_MODULES:
                    violations.append(f"import {alias.name}")
        elif isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".")[0]
            if top not in _ALLOWED_TOP_MODULES:
                violations.append(f"from {node.module} import ...")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _FORBIDDEN_CALLS:
                violations.append(f"call {node.func.id}")
            elif node.func.id in _DYNAMIC_ATTR_CALLS and node.args:
                second = node.args[1] if len(node.args) > 1 else None
                if not (isinstance(second, ast.Constant)
                        and isinstance(second.value, str)):
                    violations.append(f"dynamic {node.func.id}")
    return violations


def smoke_gate(source: str, timeout: int = 60) -> Optional[str]:
    """Import the source in a subprocess and instantiate ZeroEngine.

    Returns None on success, or an error description.
    """
    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "zero_smoke.py"
        path.write_text(source, encoding="utf-8")
        script = (
            "import importlib.util\n"
            f"spec = importlib.util.spec_from_file_location('zero_smoke', {str(path)!r})\n"
            "mod = importlib.util.module_from_spec(spec)\n"
            "spec.loader.exec_module(mod)\n"
            "engine = mod.ZeroEngine(seed=0)\n"
            "assert hasattr(engine, 'run_campaign'), 'missing run_campaign'\n"
            "print('SMOKE_OK')\n"
        )
        try:
            proc = subprocess.run(
                [sys.executable, "-c", script],
                capture_output=True, text=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return "timeout"
        if proc.returncode != 0:
            detail = (proc.stderr or proc.stdout or "nonzero exit")[-400:]
            return f"import failed: {detail}"
        if "SMOKE_OK" not in proc.stdout:
            return "smoke marker missing"
    return None


def _policy_block(tree: ast.Module) -> ast.Assign:
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == "POLICY":
                    if isinstance(node.value, ast.Dict):
                        return node
    raise ValueError("zero.py has no module-level POLICY dict")


def _render_policy(policy: dict) -> str:
    lines = ["POLICY = {"]
    for key in sorted(policy):
        lines.append(f"    {key!r}: {policy[key]!r},")
    lines.append("}")
    return "\n".join(lines)


def _policy_values(source: str) -> dict[str, Any]:
    tree = ast.parse(source)
    block = _policy_block(tree)
    policy: dict[str, Any] = {}
    for key, val in zip(block.value.keys, block.value.values):
        if isinstance(key, ast.Constant) and isinstance(key.value, str) \
                and isinstance(val, ast.Constant):
            policy[key.value] = val.value
    return policy


def _set_policy(source: str, policy: dict[str, Any]) -> str:
    """Rewrite the POLICY block values, preserving the header verbatim."""
    tree = ast.parse(source)
    block = _policy_block(tree)
    current = _policy_values(source)
    merged = {**current, **{k: v for k, v in policy.items() if k in current}}
    lines = source.splitlines()
    header = "\n".join(lines[: block.lineno - 1])
    footer = "\n".join(lines[block.end_lineno:])
    return header + "\n" + _render_policy(merged) + "\n" + footer


def mutate_source(
    source: str,
    rng: random.Random,
    bias: Optional[dict[str, int]] = None,
) -> tuple[str, list[str]]:
    """Mutate zero.py's POLICY literals; returns (new_source, diff_notes).

    ``bias`` maps policy dims to a preferred direction (+1 raise, -1 lower,
    0 random); only biased dims are mutated when provided.  The file header
    and all non-POLICY code are preserved verbatim.
    """
    policy = _policy_values(source)
    notes: list[str] = []
    if bias is not None:
        targets = [k for k in bias if k in _POLICY_KINDS]
        if not targets:
            return source, notes
    else:
        targets = list(_POLICY_KINDS)
    mutated = False
    for _attempt in range(10):
        if mutated:
            break
        for key in list(policy):
            if key not in targets or rng.random() > _MUTATION_RATE:
                continue
            kind = _POLICY_KINDS[key]
            old = policy[key]
            direction = (bias or {}).get(key, 0)
            if kind == "int":
                delta = direction if direction != 0 else rng.choice([-1, 1])
                policy[key] = max(1, int(old) + delta)
            elif kind == "float":
                if direction > 0:
                    factor = rng.choice([1.2, 1.5])
                elif direction < 0:
                    factor = rng.choice([0.5, 0.8])
                else:
                    factor = rng.choice([0.5, 1.5, 2.0])
                policy[key] = min(1.0, max(0.05, round(float(old) * factor, 3)))
            elif kind == "bool":
                policy[key] = not bool(old)
            notes.append(f"{key}: {old} -> {policy[key]}")
            mutated = True
    return _set_policy(source, policy), notes


def _gradient_step_policy(source: str,
                          slopes: dict[str, float],
                          scale: float = 1.0,
                          min_slope: float = 0.0) -> tuple[str, list[str]]:
    """One directed policy step along the strongest FD slope.

    ``scale`` multiplies the step magnitude: int dims step
    ``round(scale)`` (>= 1), float dims scale by 1.2**scale (up) or
    0.8**scale (down) within [0.05, 1.0].  ``min_slope`` skips dims
    whose |slope| falls below the threshold, so noisy probes cannot
    drive steps.  Bool dims are skipped (no reliable signed direction
    from a flip probe).  Returns (new_source, notes).
    """
    policy = _policy_values(source)
    step = max(1, round(scale))
    candidates = [(abs(v), k) for k, v in slopes.items()
                  if k in _POLICY_KINDS and k in policy
                  and _POLICY_KINDS[k] != "bool"
                  and abs(v) >= min_slope]
    if not candidates:
        return source, []
    _, key = max(candidates)
    slope = slopes[key]
    old_v = policy[key]
    kind = _POLICY_KINDS[key]
    if kind == "int":
        new_v = max(1, int(old_v) + (step if slope > 0 else -step))
    else:
        factor = 1.2 ** scale if slope > 0 else 0.8 ** scale
        new_v = min(1.0, max(0.05, round(float(old_v) * factor, 3)))
    if new_v == old_v:
        return source, []
    policy[key] = new_v
    return _set_policy(source, policy), \
        [f"gradient_step: {key}: {old_v} -> {new_v}"]


def _load_source(source: str):
    """Load generated source in-process (gates must have passed)."""
    import importlib.util

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "zero_cand.py"
        path.write_text(source, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("zero_cand", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    return mod


BUILTIN_ENGINES = (
    "forgekernel",
    "evolutionary",
    "world_model",
    "goal_loop",
    "rl_rollout",
    "schedule_codesign",
)


def _task_key(kernel: VTMKernel, target: TargetSpec) -> str:
    from tilegen.runtime.hash import semantic_hash

    return semantic_hash({
        "kernel": kernel.name,
        "serialized": kernel.serialize(),
        "target": target.name,
        "sm": target.sm,
    })[:16]


def champion_baseline(
    task: tuple[VTMKernel, TargetSpec, KernelEvaluator],
    kb_root: Path,
    inner_budget: dict,
    seeds: list[int],
    recompute: bool = False,
) -> dict:
    """Best (speedup, candidate) across the built-in engines on the task.

    Cached per task under ``kb_root/meta/champion.json``.
    """
    from tilegen.evolve.strategies import ENGINES

    kernel, target, evaluator = task
    meta = _meta_dir(kb_root)
    cache_path = meta / "champion.json"
    if cache_path.exists() and not recompute:
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("task_key") == _task_key(kernel, target):
                result = dict(cached.get("result") or {})
                cand_dict = result.pop("candidate", None)
                if cand_dict:
                    from tilegen.evolve.adapter import candidate_from_dict

                    result["candidate"] = candidate_from_dict(
                        cand_dict, verify=False)
                return result
        except (json.JSONDecodeError, OSError):
            pass

    best: dict[str, Any] = {"speedup": 0.0, "engine": None}
    for name in BUILTIN_ENGINES:
        engine_cls = ENGINES.get(name)
        if engine_cls is None:
            continue
        for seed in seeds:
            kb = FileKnowledgeStore(kb_root / f"champ_{name}_seed{seed}")
            try:
                if name in ("forgekernel", "rl_rollout", "schedule_codesign"):
                    engine = engine_cls(seed=seed)
                else:
                    engine = engine_cls()
                cand = engine.run_campaign(
                    kernel, target, evaluator, kb, None, dict(inner_budget)
                )
                res = evaluator.evaluate([cand], target, None)
                speedup = float(res[0].speedup_vs_ref or 1.0) if res else 1.0
            except Exception:
                speedup = 0.0
                cand = None
            if speedup > best["speedup"]:
                best = {"speedup": speedup, "engine": name, "seed": seed,
                        "candidate": cand}
    from tilegen.evolve.adapter import candidate_to_dict

    serializable = dict(best)
    if best.get("candidate") is not None:
        serializable["candidate"] = candidate_to_dict(best["candidate"])
    cache_path.write_text(
        json.dumps({"task_key": _task_key(kernel, target),
                    "result": serializable}, indent=2),
        encoding="utf-8",
    )
    return best


def _policy_budget(inner_budget: dict) -> dict:
    """The inner budget with the effort keys stripped, so the evolved
    POLICY's default_generations / default_candidates govern the inner
    search (otherwise those POLICY dims are dead levers)."""
    return {k: v for k, v in inner_budget.items()
            if k not in ("generations", "candidates_per_generation")}


def _scoring_budget(source: str, inner_budget: dict, honor_policy: bool,
                    effort_scale: float = 1.0) -> dict:
    """The inner budget for one scoring call.

    honor_policy=True lets the evolved POLICY govern the inner search
    effort (scaled by effort_scale — incubation uses 2x for its doubled
    horizon); False keeps the caller's budget (cheap screens/bootstrap).
    """
    if not honor_policy:
        return dict(inner_budget)
    try:
        policy_vals = _policy_values(source)
    except (ValueError, SyntaxError):
        # Sources without a module-level POLICY block (test fakes):
        # the caller's budget wins.
        return dict(inner_budget)
    out = _policy_budget(inner_budget)
    out["generations"] = max(
        1, int(round(policy_vals["default_generations"] * effort_scale)))
    out["candidates_per_generation"] = max(
        1, int(round(
            policy_vals["default_candidates_per_generation"]
            * effort_scale)))
    return out


def _score_source(
    source: str,
    task,
    kb_root: Path,
    seeds: list[int],
    inner_budget: dict,
) -> Optional[dict]:
    """Score a zero.py variant on one task or a task suite.

    For a suite, each task is scored as usual (median across seeds) and the
    aggregate ``median_speedup`` is the median of the per-task medians —
    robust to outlier tasks.  Returns None if the variant fails any gate.
    """
    if static_gate(source) or smoke_gate(source):
        return None
    try:
        mod = _load_source(source)
        engine_cls = mod.ZeroEngine
    except Exception:
        return None

    # Normalize: a single task is a (kernel, target, evaluator) tuple; a
    # suite is a list of such tuples.
    if isinstance(task, tuple) and len(task) == 3 \
            and not isinstance(task[0], tuple):
        tasks = [task]
    else:
        tasks = list(task)

    task_medians: list[float] = []
    best_candidate = None
    best_median = -1.0
    telemetry_sum: dict[str, float] = {}
    for ti, (kernel, target, evaluator) in enumerate(tasks):
        seed_runs: list[tuple[float, Any]] = []
        for seed in seeds:
            kb = FileKnowledgeStore(kb_root / f"task{ti}_seed{seed}")
            collector = _CollectingEvaluator(evaluator)
            try:
                engine = engine_cls(seed=seed)
                cand = engine.run_campaign(
                    kernel, target, collector, kb, None, dict(inner_budget)
                )
                # Re-baseline the SDPA reference at the CURRENT clock
                # state: long campaigns throttle the GPU, and a stale
                # reference deflates the ratio (the Ada drift, section
                # 41 #7).
                if hasattr(evaluator, "_ref_time_us"):
                    evaluator._ref_time_us = None
                res = evaluator.evaluate([cand], target, None)
                speedup = float(res[0].speedup_vs_ref or 1.0) if res else 1.0
                for t in collector.telemetry:
                    for k, v in t.items():
                        telemetry_sum[k] = telemetry_sum.get(k, 0.0) + float(v)
            except Exception:
                speedup = 0.0
                cand = None
            seed_runs.append((speedup, cand))
        ordered = sorted(seed_runs, key=lambda rc: rc[0])
        med = ordered[len(ordered) // 2][0]
        task_medians.append(med)
        if med > best_median:
            best_median = med
            best_candidate = ordered[-1][1]
    ordered_tasks = sorted(task_medians)
    agg = ordered_tasks[len(ordered_tasks) // 2]
    return {
        "median_speedup": agg,
        "seed_scores": task_medians,
        "best_candidate": best_candidate,
        "telemetry_agg": telemetry_sum,
        "source_len": len(source),
    }


_LLM_SYSTEM = (
    "You are tuning the search policy of a kernel evolver.  Reply with ONLY "
    "a single Python dict literal for the new POLICY values, using exactly "
    "these keys: plateau_window (int), variant_mutation_prob (float 0..1), "
    "warm_start (bool), bias_strength (float 0..1), default_generations "
    "(int), default_candidates_per_generation (int).  No prose."
)


def llm_propose_policy(
    incumbent_source: str,
    context: dict,
    client,
    timeout: Optional[float] = None,
) -> Optional[tuple[str, list[str]]]:
    """Ask the LLM for a new POLICY block; return (source, notes) or None.

    The reply is parsed strictly: only known POLICY keys survive, values are
    coerced to their declared kinds, and the header is preserved verbatim.
    """
    import ast as _ast

    current = _policy_values(incumbent_source)
    user = (
        "Current POLICY:\n" + json.dumps(current, indent=2)
        + "\n\nCampaign context:\n" + json.dumps(context, indent=2, default=str)
        + "\n\nPropose one improved POLICY dict."
    )
    try:
        reply = client.complete(user, timeout=timeout)
    except Exception:
        return None
    if not reply:
        return None
    # Find the first brace-delimited dict in the reply (code fences allowed;
    # JSON booleans are tolerated).
    proposed = _parse_jsonish(reply)
    if proposed is None:
        return None
    if not isinstance(proposed, dict):
        return None
    clean: dict[str, Any] = {}
    for key, value in proposed.items():
        if key not in _POLICY_KINDS:
            continue
        kind = _POLICY_KINDS[key]
        try:
            if kind == "int":
                clean[key] = max(1, int(value))
            elif kind == "float":
                clean[key] = min(1.0, max(0.05, round(float(value), 3)))
            elif kind == "bool":
                clean[key] = bool(value)
        except (TypeError, ValueError):
            continue
    if not clean:
        return None
    notes = [f"{k}: {current[k]} -> {clean[k]}" for k in sorted(clean)]
    return _set_policy(incumbent_source, clean), notes


def _llm_client(budget: dict):
    """Resolve the LLM client: injected for tests, else lazily constructed."""
    injected = budget.get("llm_client")
    if injected is not None:
        return injected
    try:
        from tilegen.llm import LLMClient

        return LLMClient()
    except Exception:
        return None


def _confirm_promotion(
    src: str,
    task,
    kb_root: Path,
    inner_budget: dict,
    incumbent_scores: list[float],
    seeds: list[int],
    budget: dict,
) -> bool:
    """Meta-level confirmation: re-score the winning variant on fresh
    seeds and require the latency LCB to beat the noise floor before the
    promotion record is finalized.  Speedups are converted to normalized
    times first (lc_bound is direction-correct for latency, lower-is-better).
    """
    from tilegen.evolve.noise import DEFAULT_MIN_FLOOR, lc_bound, robust_stats

    runs = int(budget.get("meta_confirm_runs", 5))
    if runs <= 0:
        return True # confirmation disabled by budget
    base = max(seeds) if seeds else 0
    confirm_seeds = [base + i + 1 for i in range(runs)]
    fit = _score_source(src, task, kb_root / "meta_work", confirm_seeds,
                        _scoring_budget(src, inner_budget, True, 1.0))
    if fit is None:
        return False

    def _times(scores: list[float]) -> list[float]:
        return [1.0 / s for s in scores if s and s > 0]

    cand_times = _times(fit.get("seed_scores", []))
    inc_times = _times(list(incumbent_scores) or [1.0])
    if not cand_times or not inc_times:
        return False
    m_c, _, s_c = robust_stats(cand_times)
    m_r, _, s_r = robust_stats(inc_times)
    floor = max(DEFAULT_MIN_FLOOR, 2.0 * s_r / m_r) if m_r > 0 else DEFAULT_MIN_FLOOR
    lcb = lc_bound(m_c, s_c, m_r, s_r, k_c=1.0, k_r=2.0)
    return lcb is not None and lcb >= 1.0 + floor


def _fd_variants(
    source: str, rng: random.Random, both: bool = False
) -> list[tuple[str, list[str]]]:
    """Finite-difference probes of the POLICY dims.

    With ``both=False`` (default), one directional probe per dim (away
    from the cap) — the historical exploration.  With ``both=True``
    (`budget.fd_both_directions`), non-bool dims get a +1 and a -1 probe
    so the loop can compute the SIGNED fitness slope per dimension (the
    gradient-ascent mutator's direction signal); bool dims get a single
    flip probe.
    """
    values = _policy_values(source)
    out: list[tuple[str, list[str]]] = []
    for dim in sorted(_POLICY_KINDS):
        kind = _POLICY_KINDS[dim]
        cur = values.get(dim)
        if cur is None:
            continue
        if kind == "bool":
            directions = (0,)
        elif not both:
            directions = (-1,) if int(cur) > 1 else (1,)
        elif kind == "int" and int(cur) <= 1:
            directions = (1,)
        else:
            directions = (-1, 1)
        if kind == "float" and both:
            # Only the directions that can actually move the value: a
            # forced +1 on a 1.0-valued float can never mutate.
            up = float(cur) < 1.0
            down = float(cur) > 0.05
            directions = tuple(
                d for d, ok in ((1, up), (-1, down)) if ok)
        for direction in directions:
            new, notes = mutate_source(source, rng, bias={dim: direction})
            if new != source and notes and (new, notes) not in out:
                out.append((new, notes))
    return out


class _CollectingEvaluator:
    """Evaluator proxy that records candidate telemetry (inner campaigns)."""

    def __init__(self, inner: KernelEvaluator):
        self.inner = inner
        self.telemetry: list[dict] = []

    def profile_reference(self, sealed_ref_id: str, target: TargetSpec):
        return self.inner.profile_reference(sealed_ref_id, target)

    def evaluate(
        self, candidates, target: TargetSpec, sealed_ref_id: Optional[str] = None
    ):
        results = self.inner.evaluate(candidates, target, sealed_ref_id)
        for r in results:
            if getattr(r, "telemetry", None):
                self.telemetry.append(r.telemetry)
        return results


def _meta_dir(kb_root: Path) -> Path:
    d = kb_root / "meta"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _ledger_path(kb_root: Path) -> Path:
    return _meta_dir(kb_root) / "ledger.json"


def _notebook_path(kb_root: Path) -> Path:
    return _meta_dir(kb_root) / "strategy_notebook.json"


def _append_notebook(kb_root: Path, entry: dict) -> None:
    """Append a campaign lesson to the persistent strategy notebook."""
    path = _notebook_path(kb_root)
    entries = []
    if path.exists():
        try:
            entries = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            entries = []
    if not isinstance(entries, list):
        entries = []
    entries.append(entry)
    path.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def _load_notebook(kb_root: Path, limit: int = 5) -> list[dict]:
    """The most recent campaign lessons (LLM strategy memory)."""
    path = _notebook_path(kb_root)
    if not path.exists():
        return []
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    if not isinstance(entries, list):
        return []
    return entries[-limit:]


def _reload_portfolio(kb_root: Path) -> dict:
    """Seed the niches from the previous campaign's portfolio.json."""
    path = _meta_dir(kb_root) / "portfolio.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    niches = {}
    for name, entry in data.items():
        sha = entry.get("sha")
        if not sha:
            continue
        archived = _meta_dir(kb_root) / f"zero_{sha}.py"
        if not archived.exists():
            continue
        try:
            src = archived.read_text(encoding="utf-8")
        except OSError:
            continue
        median = float(entry.get("median_speedup", 0.0))
        niches[name] = {
            "src": src, "fit": {"median_speedup": median},
            "notes": list(entry.get("notes") or []), "sha": sha,
            "median": median, "novelty": float(entry.get("novelty", 0.0)),
            "robust": float(entry.get("robust", median)),
        }
    return niches


def _tabu_path(kb_root: Path) -> Path:
    return _meta_dir(kb_root) / "tabu.json"


def _spec_threshold(base: float, acceptance: Optional[float],
                    gain: float = 0.2) -> float:
    """Self-tuning spec threshold: a low spec->confirmation acceptance
    rate raises the bar (the spec signal is unreliable); a high rate
    lowers it (trust the spec more).  Clamped to [0.3, 0.9]."""
    if acceptance is None:
        return base
    return max(0.3, min(0.9, base + (0.5 - acceptance) * gain))


def _spec_gain(stats: dict, base_gain: float = 0.2) -> float:
    """The threshold-adaptation gain conditioned on the spec baseline:
    rejected candidates that had LARGE margins over the baseline mean
    the spec is miscalibrated — adapt faster (larger gain, capped)."""
    rej_mean = stats.get("rejected_margin_mean") or 0.0
    conf_mean = stats.get("confirmed_margin_mean") or 0.0
    ratio = rej_mean / max(0.01, conf_mean)
    return max(0.05, min(0.6, base_gain * (1.0 + ratio)))


def _spec_clear_win(best_q: dict, spec_baseline: float,
                    spec_margin: float, fit_median: float,
                    bar_now: float) -> bool:
    """A spec-kind candidate with a decisive spec margin AND a
    non-regressing GPU fit may skip the confirm re-scores."""
    if best_q.get("kind") != "spec":
        return False
    if spec_margin <= 0.0:
        return False
    return (best_q.get("spec_score", -1.0) >= spec_baseline + spec_margin
            and fit_median >= bar_now)


def _rank_qualifiers(qualifiers: list[dict]) -> list[dict]:
    """Rank promotion qualifiers by kind first (score > spec > novelty >
    anneal), then by effective value — a huge novelty bonus must not
    outbid a real fitness gain for the single promotion slot."""
    kind_rank = {"score": 0, "spec": 1, "novelty": 2, "anneal": 3}
    return sorted(qualifiers, key=lambda q: (
        kind_rank.get(q.get("kind"), 3), -q["effective"]))


def _credited_ancestors(kb_root: Path) -> list[dict]:
    """Credited ancestor shas with their total credit, best first."""
    path = _meta_dir(kb_root) / "credits.json"
    if not path.exists():
        return []
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    if not isinstance(entries, list):
        return []
    totals: dict[str, float] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        sha = entry.get("ancestor_sha")
        if sha:
            totals[sha] = totals.get(sha, 0.0) + float(entry.get("credit", 0.0))
    return sorted(({"sha": k, "credit": v} for k, v in totals.items()),
                  key=lambda e: -e["credit"])


def _tabu_sha(vector: tuple) -> str:
    import hashlib as _hashlib

    return _hashlib.sha256(repr(vector).encode("utf-8")).hexdigest()[:16]


def _load_tabu(kb_root: Path, tabu_campaigns: int) -> set:
    """Active tabu vector shas; entries expire after tabu_campaigns."""
    path = _tabu_path(kb_root)
    active: set = set()
    if not path.exists() or tabu_campaigns <= 0:
        return active
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return active
    if not isinstance(entries, list):
        return active
    kept = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        remaining = int(entry.get("remaining", tabu_campaigns)) - 1
        if remaining > 0:
            entry["remaining"] = remaining
            kept.append(entry)
            active.add(entry.get("sha", ""))
    path.write_text(json.dumps(kept, indent=2), encoding="utf-8")
    return active


def _record_tabu(kb_root: Path, vector: tuple, tabu_campaigns: int) -> None:
    """Remember a failed variant for tabu_campaigns campaigns."""
    if tabu_campaigns <= 0:
        return
    sha = _tabu_sha(vector)
    path = _tabu_path(kb_root)
    entries = []
    if path.exists():
        try:
            entries = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            entries = []
    if any(e.get("sha") == sha for e in entries):
        return
    entries.append({"sha": sha, "remaining": tabu_campaigns,
                    "recorded_at": time.time()})
    path.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def _snapshot_path(kb_root: Path) -> Path:
    return _meta_dir(kb_root) / "environment_snapshot.json"


def _save_snapshot(kb_root: Path, task_key, champion, best_median) -> None:
    _snapshot_path(kb_root).write_text(json.dumps({
        "task_key": task_key,
        "champion_engine": champion.get("engine"),
        "champion_speedup": champion.get("speedup"),
        "best_median_speedup": best_median,
        "saved_at": time.time(),
    }, indent=2), encoding="utf-8")


def _load_snapshot(kb_root: Path) -> dict:
    path = _snapshot_path(kb_root)
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}
    return data if isinstance(data, dict) else {}


def _ledger_vectors(kb_root: Path) -> list[tuple[tuple, float]]:
    """Reconstruct (policy vector, median) pairs from prior campaign ledgers
    (surrogate warm-start across campaigns)."""
    path = _ledger_path(kb_root)
    if not path.exists():
        return []
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    if not isinstance(entries, list):
        return []
    out = []
    for entry in entries:
        policy = entry.get("policy")
        median = (entry.get("fitness") or {}).get("median_speedup")
        if isinstance(policy, dict) and isinstance(median, (int, float)):
            out.append((tuple(sorted(policy.items())), float(median)))
    return out


def _promote(
    source: str,
    fitness: dict,
    kb_root: Path,
    notes: list[str],
    task_key: Optional[str] = None,
) -> str:
    sha = hashlib.sha256(source.encode("utf-8")).hexdigest()[:12]
    archive = _meta_dir(kb_root) / f"zero_{sha}.py"
    archive.write_text(source, encoding="utf-8")

    ledger = _ledger_path(kb_root)
    if ledger.exists():
        try:
            entries = json.loads(ledger.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            entries = []
    else:
        entries = []
    serializable_fitness = dict(fitness)
    if serializable_fitness.get("best_candidate") is not None:
        from tilegen.evolve.adapter import candidate_to_dict

        serializable_fitness["best_candidate"] = candidate_to_dict(
            serializable_fitness["best_candidate"])
    entries.append({
        "sha": sha,
        "policy": _policy_values(source),
        "fitness": serializable_fitness,
        "notes": notes,
        "promoted_at": time.time(),
    })
    ledger.write_text(json.dumps(entries, indent=2), encoding="utf-8")

# Cross-task policy memory: remember the best POLICY per
    # task signature so similar tasks warm-start instead of re-searching.
    if task_key:
        (_meta_dir(kb_root) / f"policy_{task_key}.json").write_text(
            json.dumps({
                "task_key": task_key,
                "policy": _policy_values(source),
                "fitness": serializable_fitness,
            }, indent=2),
            encoding="utf-8",
        )

    tmp = ZERO_PATH.with_suffix(".py.tmp")
    tmp.write_text(source, encoding="utf-8")
    os.replace(tmp, ZERO_PATH)
    return sha


_META_KNOBS = {
    "value_gamma": ("float", 0.0, 0.99),
    "novelty_bonus": ("float", 0.0, 10.0),
    "anneal_accept_prob": ("float", 0.0, 1.0),
    "anneal_margin": ("float", 0.0, 1.0),
    "incubation": ("int", 1, 10),
    "incubation_margin": ("float", 0.0, 1.0),
    "lineage_credit_threshold": ("float", 0.0, 1.0),
    "lineage_discount": ("float", 0.0, 1.0),
    "env_shift_threshold": ("float", 0.0, 1.0),
    "portfolio": ("bool", None, None),
}


def _coerce_meta_knobs(proposed: dict) -> dict:
    """Validate/clamp a proposed budget-knob dict against the schema."""
    constructors = {"int": int, "float": float, "bool": bool}
    clean: dict = {}
    for key, value in proposed.items():
        spec = _META_KNOBS.get(key)
        if spec is None:
            continue
        kind, lo, hi = spec
        try:
            out = constructors[kind](value)
        except (TypeError, ValueError):
            continue
        if lo is not None:
            out = max(lo, out)
        if hi is not None:
            out = min(hi, out)
        clean[key] = out
    return clean


def _knob_proposals_path(kb_root: Path) -> Path:
    return _meta_dir(kb_root) / "knob_proposals.json"


def _park_knob_proposals(kb_root: Path, proposals: dict, report: dict) -> None:
    """Park budget-knob proposals for human review (never auto-applied)."""
    path = _knob_proposals_path(kb_root)
    entries = []
    if path.exists():
        try:
            entries = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            entries = []
    if not isinstance(entries, list):
        entries = []
    entries.append({
        "proposals": proposals,
        "campaign_ts": report.get("campaign_ts"),
        "task_key": report.get("task_key"),
        "parked_at": time.time(),
    })
    path.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def _pending_knob_proposals(kb_root: Path) -> list[dict]:
    """The review-parked budget-knob proposals (read side)."""
    path = _knob_proposals_path(kb_root)
    if not path.exists():
        return []
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []
    return entries if isinstance(entries, list) else []


def _apply_knob_proposals(kb_root: Path, budget: dict) -> Optional[dict]:
    """Fold the newest un-applied parked proposal into the campaign budget.

    The parked file is the human review queue; applying is opt-in
    (`budget.apply_knob_proposals`).  Returns the applied dict (re-
    validated and clamped) or None.
    """
    path = _knob_proposals_path(kb_root)
    pending = _pending_knob_proposals(kb_root)
    newest = None
    for entry in reversed(pending):
        if (isinstance(entry, dict) and not entry.get("applied_at")
                and isinstance(entry.get("proposals"), dict)):
            newest = entry
            break
    if newest is None:
        return None
    applied = _coerce_meta_knobs(newest["proposals"])
    if not applied:
        return None
    budget.clear()
    budget.update(applied)  # caller merges: caller-wins precedence
    newest["applied_at"] = time.time()
    path.write_text(json.dumps(pending, indent=2), encoding="utf-8")
    return applied


_NICHE_NAMES = ("exploit", "explore", "robust")


def _coerce_portfolio_curation(proposed: dict) -> Optional[dict]:
    """Validate a portfolio-curation dict (prune / reparent) from the LLM."""
    if not isinstance(proposed, dict):
        return None
    out: dict = {"prune": [], "reparent": {}}
    prune = proposed.get("prune")
    if isinstance(prune, list):
        out["prune"] = [n for n in prune if n in _NICHE_NAMES]
    reparent = proposed.get("reparent")
    if isinstance(reparent, dict):
        out["reparent"] = {
            child: parent for child, parent in reparent.items()
            if child in _NICHE_NAMES and parent in _NICHE_NAMES
            and child != parent
        }
    if not out["prune"] and not out["reparent"]:
        return None
    return out


def _curation_path(kb_root: Path) -> Path:
    return _meta_dir(kb_root) / "portfolio_curation.json"


def _park_curation(kb_root: Path, curation: dict, report: dict) -> None:
    """Park portfolio-curation decisions for human review (never applied)."""
    path = _curation_path(kb_root)
    entries = []
    if path.exists():
        try:
            entries = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            entries = []
    if not isinstance(entries, list):
        entries = []
    entries.append({
        "curation": curation,
        "campaign_ts": report.get("campaign_ts"),
        "task_key": report.get("task_key"),
        "parked_at": time.time(),
    })
    path.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def _parse_jsonish(text: str):
    """Parse a brace-delimited JSON-ish dict (tolerates true/false/null)."""
    import ast as _ast
    import json as _json

    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    region = text[start:end + 1]
    try:
        return _ast.literal_eval(region)
    except (ValueError, SyntaxError):
        try:
            return _json.loads(region)
        except (ValueError, TypeError):
            return None


def _reflect_after_action(
    kb_root: Path,
    budget: dict,
    report: dict,
) -> Optional[dict]:
    """Ask the LLM for an after-action lesson (+ optional POLICY refinement).

    Returns {"lesson": str, "policy": dict | None} or None when no client
    is configured or the reply cannot be parsed strictly.
    """
    import ast as _ast

    client = _llm_client(budget)
    if client is None:
        return None
    user = (
        "After-action report from the last meta-evolution campaign:\n"
        + json.dumps(report, indent=2, default=str)
        + "\n\nWrite ONE concise strategy lesson for the next campaign "
        + "(<= 200 characters) and optionally a refined POLICY dict. "
        + "Reply as a JSON dict with keys lesson and, optionally, policy."
    )
    try:
        reply = client.complete(user)
    except Exception:
        return None
    if not reply:
        return None
    parsed = _parse_jsonish(reply)
    if not isinstance(parsed, dict) or not isinstance(
            parsed.get("lesson"), str):
        return None
    out: dict = {"lesson": parsed["lesson"][:200], "policy": None,
                 "meta_knobs": None}
    if isinstance(parsed.get("meta_knobs"), dict):
        knobs = _coerce_meta_knobs(parsed["meta_knobs"])
        if knobs:
            out["meta_knobs"] = knobs
    out["portfolio"] = _coerce_portfolio_curation(parsed.get("portfolio"))
    proposed = parsed.get("policy")
    if isinstance(proposed, dict):
        constructors = {"int": int, "float": float, "bool": bool}
        clean = {}
        for key, value in proposed.items():
            if key not in _POLICY_KINDS:
                continue
            try:
                clean[key] = constructors[_POLICY_KINDS[key]](value)
            except (TypeError, ValueError):
                continue
        if clean:
            out["policy"] = clean
    return out


def _park_review(
    source: str, notes: list[str], fitness: dict, kb_root: Path,
    task_key: Optional[str],
) -> str:
    """Park an LLM proposal for human review: archive + record."""
    sha = hashlib.sha256(source.encode("utf-8")).hexdigest()[:12]
    _meta_dir(kb_root)
    (kb_root / "meta" / f"review_pending_{sha}.py").write_text(
        source, encoding="utf-8")
    (kb_root / "meta" / f"review_pending_{sha}.json").write_text(
        json.dumps({
            "sha": sha, "task_key": task_key, "notes": notes,
            "fitness": fitness, "parked_at": time.time(),
        }, indent=2), encoding="utf-8")
    return sha


_NOVELTY_SCALE = {
    "plateau_window": 10.0,
    "variant_mutation_prob": 1.0,
    "warm_start": 1.0,
    "bias_strength": 1.0,
    "default_generations": 20.0,
    "default_candidates_per_generation": 20.0,
}


def _policy_vector(source: str) -> tuple:
    """Canonical, sort-stable POLICY vector (for novelty/archive use)."""
    values = _policy_values(source)
    return tuple(sorted(values.items()))


def _novelty(vector: tuple, archive: set,
            sensitivities: Optional[dict[str, float]] = None,
            fitness_map: Optional[dict[tuple, float]] = None,
            incumbent_fitness: Optional[float] = None) -> float:
    """Min normalized distance to any visited vector (0.0 if empty archive).

    ``sensitivities`` (per-dim fitness slopes, estimated by the FD first
    generation) weight each dimension: fitness-relevant dims dominate the
    distance, so cosmetic re-mutations of a same-fitness region stop
    refreshing its novelty.
    """
    if not archive:
        return 0.0
    sens = sensitivities or {}
    smax = max(sens.values(), default=0.0)
    best = float("inf")
    for entry in archive:
        dist = 0.0
        entry_fitness = (fitness_map or {}).get(entry) \
            if fitness_map is not None else None
        for (key, value), (akey, avalue) in zip(vector, entry):
            if key == akey and key in _NOVELTY_SCALE:
                scale = _NOVELTY_SCALE[key]
                # Zero-slope dims contribute almost nothing: their
                # re-mutations must stop refreshing novelty, so the walk
                # can escape same-fitness regions along sensitive dims.
                weight = 0.02
                if smax > 0.0 and key in sens:
                    weight += 0.98 * sens[key] / smax
                try:
                    d = (float(value) - float(avalue)) / scale
                except (TypeError, ValueError):
                    d = 0.0 if value == avalue else 1.0
                dist += (d * weight) ** 2
        # Fitness-gap awareness: entries at the INCUMBENT's fitness level
        # (the current basin) contribute almost nothing, so the basin
        # cannot keep refreshing its own novelty — moves away from the
        # incumbent's fitness count fully.
        if (fitness_map is not None and incumbent_fitness is not None
                and entry_fitness is not None):
            gap = abs(entry_fitness - incumbent_fitness)
            if gap <= 0.05 * max(1.0, abs(incumbent_fitness)):
                dist *= 0.02
        best = min(best, dist)
    return best ** 0.5


def _update_portfolio(
    niches: dict,
    src: str,
    fit: dict,
    notes: list[str],
    sha: str,
    novelty: float = 0.0,
) -> None:
    """Maintain behavior-descriptor niches (exploit / explore / robust).

    exploit = highest median speedup; explore = highest novelty distance;
    robust = best worst-case (min across the score vector).  The single
    incumbent stays the exploit niche; the others are alternative parents.
    """
    robust = min(fit.get("seed_scores") or [fit.get("median_speedup", 0.0)])
    entry = {"src": src, "fit": fit, "notes": notes, "sha": sha,
             "median": float(fit.get("median_speedup", 0.0)),
             "novelty": novelty, "robust": robust}
    for name, key in (("exploit", "median"),
                      ("explore", "novelty"),
                      ("robust", "robust")):
        current = niches.get(name)
        if current is None or entry[key] > current[key]:
            niches[name] = entry


def _record_lineage_credit(
    kb_root: Path, ancestor_sha: str, descendant_sha: str, amount: float,
) -> None:
    """Retro-credit an ancestor policy that enabled a big later win."""
    path = _meta_dir(kb_root) / "credits.json"
    entries = []
    if path.exists():
        try:
            entries = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            entries = []
    entries.append({
        "ancestor_sha": ancestor_sha,
        "descendant_sha": descendant_sha,
        "credit": round(amount, 6),
        "credited_at": time.time(),
    })
    path.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def load_best_policy(kb_root: Path, task_key: str) -> Optional[dict[str, Any]]:
    """Best known POLICY for a task signature, or None."""
    path = _meta_dir(kb_root) / f"policy_{task_key}.json"
    if not path.exists():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    return data.get("policy") if isinstance(data.get("policy"), dict) else None


class MetaEvolverEngine(SynthesisEngine):
    """Evolves zero.py (the Zero evolver); never touches kernels directly."""

    def __init__(self, seed: int = 0):
        self._seed = seed

    def run_campaign(
        self,
        initial_kernel: VTMKernel,
        target: TargetSpec,
        evaluator: KernelEvaluator,
        kb: KnowledgeStore,
        sealed_ref_id: Optional[str] = None,
        budget: Optional[dict] = None,
    ) -> KernelCandidate:
        del sealed_ref_id # the meta loop re-seals per seed via fresh KB roots
        budget = budget or {}
        meta_generations = budget.get("meta_generations", 3)
        meta_candidates = budget.get("meta_candidates", 4)
        seeds = budget.get("meta_seeds", 3)
        seeds = list(range(seeds)) if isinstance(seeds, int) else list(seeds)
# Note: no default inner budget. When the caller pins no keys, each
# zero.py variant falls back to its POLICY defaults, so budget-knob
        # mutations actually change behavior and can be selected for.
        inner_budget = dict(budget.get("inner_budget") or {})
        smoke_budget = {"generations": 1, "candidates_per_generation": 2}
        kb_root = Path(kb.root) if isinstance(kb, FileKnowledgeStore) \
            else Path("conf/kb")
        campaign_ts = time.time()

        applied_knobs: Optional[dict] = None
        if bool(budget.get("apply_knob_proposals", False)):
            applied_knobs = _apply_knob_proposals(kb_root, budget)
        rng = random.Random(self._seed)
        surrogate_on = bool(budget.get("surrogate", False))
        surrogate_data: list[tuple[tuple, float]] = []
        task = (initial_kernel, target, evaluator)
        tasks = list(budget.get("tasks") or [])
        tasks = [t for t in tasks
                 if isinstance(t, tuple) and len(t) == 3]
        if not tasks:
            tasks = [task]
        incumbent = ZERO_PATH.read_text(encoding="utf-8") if ZERO_PATH.exists() \
            else _bootstrap_source()
        original_zero_src = incumbent
        # Knowledge-store snapshot for the self-baseline revert: the
        # ledger / portfolio / policy memory must not keep records of a
        # policy the engine no longer uses.
        _ledger_snap = (_ledger_path(kb_root).read_text(encoding="utf-8")
                        if _ledger_path(kb_root).exists() else None)
        _portfolio_snap = ((_meta_dir(kb_root) / "portfolio.json")
                           .read_text(encoding="utf-8")
                           if (_meta_dir(kb_root) / "portfolio.json").exists()
                           else None)
        task_key = _task_key(initial_kernel, target)
        _policy_mem_snap = ((_meta_dir(kb_root)
                             / f"policy_{task_key}.json")
                            .read_text(encoding="utf-8")
                            if (_meta_dir(kb_root)
                                / f"policy_{task_key}.json").exists()
                            else None)
        _spec_artifacts = ("spec_scores.json", "spec_outcomes.json",
                           "spec_stats.json")
        _spec_snaps = {
            name: ((_meta_dir(kb_root) / name).read_text(encoding="utf-8")
                   if (_meta_dir(kb_root) / name).exists() else None)
            for name in _spec_artifacts
        }
        if budget.get("warm_start_policy", True):
            stored = load_best_policy(kb_root, task_key)
            if stored:
                incumbent = _set_policy(incumbent, stored)
        best_fit = _score_source(incumbent, tasks, kb_root / "meta_work",
                                 seeds, smoke_budget)
        best_fit = best_fit or {"median_speedup": 0.0, "seed_scores": [],
                                "best_candidate": None, "telemetry_agg": {},
                                "source_len": len(incumbent)}
        # baseline_own is 0.0 only when the bootstrap scoring itself
        # failed (the original policy was non-functional); in that case
        # persisting ANY working promotion is correct.
        baseline_own = best_fit["median_speedup"]
        if surrogate_on and best_fit is not None:
            surrogate_data.append(
                (_policy_vector(incumbent), best_fit["median_speedup"]))
        mutation_bias = policy_bias(best_fit.get("telemetry_agg", {}))
        incubation = max(1, int(budget.get("incubation", 1)))
        incubation_margin = float(budget.get("incubation_margin", 0.05))
        lineage_threshold = float(budget.get("lineage_credit_threshold", 0.10))
        lineage_discount = float(budget.get("lineage_discount", 1.0))
        value_gamma = float(budget.get("value_gamma", 0.0))
        portfolio_on = bool(budget.get("portfolio", False))
        niches: dict[str, dict] = {}
        if portfolio_on and budget.get("reload_portfolio", True):
            niches = _reload_portfolio(kb_root)
        tabu_campaigns = int(budget.get("tabu_campaigns", 0))
        active_tabu = _load_tabu(kb_root, tabu_campaigns)
        credits_revive_on = bool(budget.get("credits_revive", False))
        revive_cap = max(1, int(budget.get("revive_cap", 1)))
        revived_count = 0
        victory_margin = float(budget.get("victory_margin", 0.0))
        continue_past_victory = bool(
            budget.get("continue_past_victory", False))
        novelty_bonus = float(budget.get("novelty_bonus", 0.0))
        anneal_accept_prob = float(budget.get("anneal_accept_prob", 0.0))
        anneal_margin = float(budget.get("anneal_margin", 0.02))
        archive_path = _meta_dir(kb_root) / "novelty_archive.json"
        visited: set = set()
        visited_fitness: dict[tuple, float] = {}
        if bool(budget.get("replay_ledger", False)):
            surrogate_data.extend(_ledger_vectors(kb_root))
        if archive_path.exists():
            try:
                visited = {tuple(tuple(pair) for pair in vec)
                           for vec in json.loads(
                               archive_path.read_text(encoding="utf-8"))}
            except (json.JSONDecodeError, OSError, TypeError):
                visited = set()
        visited.add(_policy_vector(incumbent))
        dim_sensitivity: dict[str, float] = {}
        dim_slope: dict[str, float] = {}
        fd_both_directions = bool(budget.get("fd_both_directions", False))
        gradient_scale = float(budget.get("gradient_scale", 1.0))
        gradient_min_slope = float(budget.get("gradient_min_slope", 0.0))
        spec_fitness = bool(budget.get("spec_fitness", False))
        spec_threshold = float(budget.get("spec_threshold", 0.6))
        spec_cache: dict[str, float] = {}
        spec_qualified = 0
        spec_confirmed = 0
        spec_outcomes: list = []
        spec_weights: dict[str, float] = {}
        spec_baseline: float = -1.0
        if spec_fitness:
            # Persistent spec cache: re-campaigns skip re-scoring the
            # policies they already measured.
            spec_cache_path = _meta_dir(kb_root) / "spec_scores.json"
            if spec_cache_path.exists():
                try:
                    loaded = json.loads(
                        spec_cache_path.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        spec_cache = {k: float(v)
                                      for k, v in loaded.items()}
                except (json.JSONDecodeError, OSError, ValueError):
                    spec_cache = {}
            # Spec self-baseline: the incumbent policy's own spec score
            # is the no-regression floor for spec-kind promotions.
            from tilegen.evolve.spec import spec_conformance as _spec_cc

            original_sha = hashlib.sha256(
                original_zero_src.encode("utf-8")).hexdigest()[:12]
            if original_sha in spec_cache:
                spec_baseline = spec_cache[original_sha]
            else:
                spec_baseline, _baseline_report = _spec_cc(
                    original_zero_src, weights=spec_weights or None)
                spec_cache[original_sha] = spec_baseline
                spec_cache_path.write_text(
                    json.dumps(spec_cache, indent=2), encoding="utf-8")
            # Self-tuning: the previous campaign's acceptance rate
            # adjusts this campaign's threshold.
            stats_path = _meta_dir(kb_root) / "spec_stats.json"
            if stats_path.exists():
                try:
                    stats = json.loads(
                        stats_path.read_text(encoding="utf-8"))
                    q = int(stats.get("qualified", 0))
                    c = int(stats.get("confirmed", 0))
                    acceptance = (c / q) if q else None
                    spec_threshold = _spec_threshold(
                        spec_threshold, acceptance,
                        gain=_spec_gain(stats))
                except (json.JSONDecodeError, OSError, ValueError,
                        ZeroDivisionError):
                    pass
            from tilegen.evolve.spec import learn_weights

            outcomes_path = _meta_dir(kb_root) / "spec_outcomes.json"
            if outcomes_path.exists():
                try:
                    stored = json.loads(
                        outcomes_path.read_text(encoding="utf-8"))
                    spec_weights = learn_weights(
                        [(dict(e[0]), float(e[1])) for e in stored
                         if len(e) >= 2])
                except (json.JSONDecodeError, OSError, ValueError,
                        TypeError):
                    spec_weights = {}
                except (json.JSONDecodeError, OSError, ValueError,
                        ZeroDivisionError):
                    pass
        incubating: list[dict] = []
        lineage_map: dict[str, Optional[str]] = {}
        last_promoted_sha: Optional[str] = None
        best_median_so_far = best_fit["median_speedup"]
        best_policy_src = incumbent
        best_sha = hashlib.sha256(incumbent.encode("utf-8")).hexdigest()[:12]
        best_notes = ["bootstrap"]
        history: list[dict] = []

        champion: dict[str, Any] = {}
        if budget.get("champion_speedup") is not None:
            champion = {"speedup": float(budget["champion_speedup"]),
                        "engine": "override"}
        elif budget.get("beat_builtin_engines"):
            champion = champion_baseline(
                task, kb_root, inner_budget, seeds,
                recompute=bool(budget.get("recompute_champion")),
            )
        victory = False

        # Environment-shift detection: if the champion bar or the incumbent's
        # task-suite median moved materially since the last campaign, the old
        # archive and bias belong to a different landscape — reopen
        # exploration.
        prev_snapshot = _load_snapshot(kb_root)
        shift_threshold = float(budget.get("env_shift_threshold", 0.10))
        env_shifted = False
        if prev_snapshot:
            prev_engine = prev_snapshot.get("champion_engine")
            prev_speedup = prev_snapshot.get("champion_speedup")
            prev_median = prev_snapshot.get("best_median_speedup")
            cur_engine = champion.get("engine")
            cur_speedup = champion.get("speedup")
            cur_median = best_fit.get("median_speedup")
            engine_moved = prev_engine != cur_engine
            speedup_moved = (
                prev_speedup and cur_speedup
                and abs(cur_speedup - prev_speedup) / prev_speedup
                > shift_threshold)
            median_moved = (
                prev_median and cur_median
                and abs(cur_median - prev_median) / prev_median
                > shift_threshold)
            env_shifted = engine_moved or speedup_moved or median_moved
        if env_shifted:
            visited = set()
            mutation_bias = {}
            history.append({
                "gen": 0, "stage": "env_shift",
                "notes": ["champion bar or task median moved; "
                          "exploration reopened"],
                "ok": True,
            })
        if applied_knobs:
            history.append({
                "gen": 0, "stage": "knobs_applied",
                "notes": [str(applied_knobs)], "ok": True,
            })

        fd_first_gen = budget.get("meta_strategy", "hybrid") in (
            "finite_difference", "hybrid")
        for gen in range(meta_generations):
# Stage A (successive halving): screen every variant
# at one seed with the smoke budget. The first generation uses
# finite-difference probes (one per POLICY dim);
            # later generations use telemetry-biased random mutation.
            screened: list[tuple[str, list[str], dict]] = []
            llm_on = budget.get("llm_mutations", False) and (
                gen == 0 or budget.get("llm_every_generation", False))
            variants: list[tuple[str, list[str], str]] = []
            if surrogate_on and (gen == 0 or budget.get("surrogate_every_generation", False)):
                from tilegen.evolve.surrogate import (
                    KernelSurrogate,
                    expected_improvement,
                    propose_by_value,
                    propose_vectors,
                )

                sur = KernelSurrogate(scale=_NOVELTY_SCALE)
                sur.fit(surrogate_data)
                best_so_far = max((y for _, y in surrogate_data), default=0.0)
                inc_vec = _policy_vector(incumbent)
                if value_gamma > 0.0:
                    # Long-term planning: rank probes by bootstrapped value.
                    ranked = propose_by_value(
                        inc_vec, surrogate_data, _NOVELTY_SCALE,
                        meta_candidates, rng, gamma=value_gamma)
                else:
                    candidates_vec = propose_vectors(
                        inc_vec, _NOVELTY_SCALE, meta_candidates * 2, rng)
                    ranked = sorted(
                        candidates_vec,
                        key=lambda vec: -expected_improvement(
                            *sur.predict(vec), best_so_far),
                    )[: meta_candidates]
                for vec in ranked:
                    policy = {k: v for k, v in vec}
                    src = _set_policy(incumbent, policy)
                    notes = [f"{k}: {_policy_values(incumbent)[k]} -> {v}"
                             for k, v in vec
                             if k in _policy_values(incumbent)]
                    if src != incumbent and notes:
                        variants.append((src, notes, "surrogate"))
            if llm_on and not variants:
                client = _llm_client(budget)
                if client is not None:
                    context = {
                        "best_median_speedup": best_fit["median_speedup"],
                        "champion_speedup": champion.get("speedup"),
                        "champion_engine": champion.get("engine"),
                        "mutation_bias": mutation_bias,
                        "recent_history": history[-6:],
                        "strategy_notebook": _load_notebook(
                            kb_root, int(budget.get("notebook_entries", 5))),
                    }
                    proposed = llm_propose_policy(incumbent, context, client)
                    if proposed is not None:
                        variants.append((proposed[0], proposed[1], "llm"))
            if not variants:
                if fd_first_gen and gen == 0:
                    variants = [(src, notes, "fd")
                                for src, notes in _fd_variants(
                                    incumbent, rng,
                                    both=fd_both_directions)]
                else:
                    variants = [
                        (src, notes, "rule")
                        for src, notes in (
                            (mutate_source(incumbent, rng,
                                           bias=mutation_bias or None)
                             for _ in range(meta_candidates))
                        )
                    ]
            # Portfolio: draw one parent per non-exploit niche so the search
            # keeps alternative futures alive (long-term vision).
            if dim_slope and gen >= 1:
                gsrc, gnotes = _gradient_step_policy(
                    incumbent, dim_slope, gradient_scale,
                    gradient_min_slope)
                if gsrc and gsrc != incumbent:
                    variants.append((gsrc, gnotes, "gradient"))
            if active_tabu:
                variants = [(src, notes, origin) for src, notes, origin
                            in variants if _tabu_sha(_policy_vector(src))
                            not in active_tabu]
            if portfolio_on and gen > 0:
                for name in ("explore", "robust"):
                    niche = niches.get(name)
                    if niche is None or niche["src"] == incumbent:
                        continue
                    parent = niche["src"]
                    mutated_src, mutated_notes = mutate_source(parent, rng)
                    if mutated_src != parent:
                        variants.append(
                            (mutated_src,
                             [f"portfolio parent: {name}"] + mutated_notes,
                             "portfolio"))
            for src, notes, origin in variants:
                if static_gate(src):
                    history.append({"gen": gen, "stage": "static_gate", "notes": notes, "ok": False})
                    continue
                if smoke_gate(src):
                    history.append({"gen": gen, "stage": "smoke_gate", "notes": notes, "ok": False})
                    continue
                fit = _score_source(src, tasks, kb_root / "meta_work",
                                    seeds[:1], smoke_budget)
                if fit is None:
                    history.append({"gen": gen, "stage": "screen",
                                    "origin": origin, "notes": notes,
                                    "ok": False})
                    continue
                if surrogate_on:
                    surrogate_data.append(
                        (_policy_vector(src), fit["median_speedup"]))
                screened.append((src, notes, fit, origin))
                history.append({"gen": gen, "stage": "screen", "tier": "screen",
                                "origin": origin, "notes": notes, "ok": True})

            if not screened:
                continue
            # Stage B: keep the top half and confirm at all seeds.
            if gen == 0 and dim_sensitivity == {}:
                # FD probes move one POLICY dim at a time; the score spread
                # between the +/- probes is the dim's fitness sensitivity,
                # and the signed difference is its ascent slope.
                per_dim: dict[str, dict[int, float]] = {}
                for src, notes, fit, origin in screened:
                    del src, origin
                    for note in notes:
                        if ": " not in note or "->" not in note:
                            continue
                        key = note.split(":")[0]
                        if key not in _NOVELTY_SCALE:
                            continue
                        if _POLICY_KINDS.get(key) == "bool":
                            continue
                        try:
                            old_v = float(
                                note.split("->")[0].split(":")[1].strip())
                            new_v = float(note.split("->")[1].strip())
                        except (IndexError, ValueError):
                            continue
                        delta = 1 if new_v > old_v else -1
                        per_dim.setdefault(key, {})[delta] = \
                            fit["median_speedup"]
                for key, probes in per_dim.items():
                    if 1 in probes and -1 in probes:
                        dim_sensitivity[key] = abs(
                            probes[1] - probes[-1])
                        dim_slope[key] = probes[1] - probes[-1]
            screened.sort(key=lambda t: (-t[2]["median_speedup"], len(t[0])))
            keep = max(1, (len(screened) + 1) // 2)
            kept: list[tuple[str, list[str], dict, str]] = list(
                screened[:keep])
            if (novelty_bonus > 0.0 or anneal_accept_prob > 0.0) \
                    and len(screened) > keep:
                # Exploration quota: retain the most-novel screened variants
                # too, so low-score exploration paths survive the halving.
                known = visited | {_policy_vector(incumbent)}
                novelty_rank = sorted(
                    screened,
                    key=lambda t: -_novelty(_policy_vector(t[0]), known,
                                           dim_sensitivity))
                kept_srcs = {t[0] for t in kept}
                quota = max(1, keep // 2)
                for t in novelty_rank:
                    if t[0] not in kept_srcs:
                        kept.append(t)
                        kept_srcs.add(t[0])
                        quota -= 1
                        if quota <= 0:
                            break
            survivors: list[tuple[str, list[str], dict, str]] = []
            for src, notes, fit, origin in kept:
                fit_full = _score_source(
                    src, tasks, kb_root / "meta_work", seeds,
                    _scoring_budget(src, inner_budget, True, 1.0))
                if surrogate_on and fit_full is not None:
                    surrogate_data.append(
                        (_policy_vector(src), fit_full["median_speedup"]))
                if fit_full is None:
                    history.append({"gen": gen, "stage": "full", "tier": "full",
                                    "origin": origin, "notes": notes,
                                    "ok": False})
                    continue
                survivors.append((src, notes, fit_full, origin))
                history.append({"gen": gen, "stage": "full", "tier": "full",
                                "origin": origin, "notes": notes, "ok": True})
            # Collect every qualifying survivor, then promote the single
            # best one per generation (score > novelty > anneal by effective
            # value).  One promotion per generation keeps the incumbent
            # monotone within a generation instead of last-survivor-wins.
            qualifiers: list[dict] = []
            for src, notes, fit, origin in survivors:
                penalty = _COMPLEXITY_WEIGHT * max(
                    len(src) - len(incumbent), 0) / 100.0
                adjusted = fit["median_speedup"] - penalty
                bar = max(best_fit["median_speedup"],
                          champion.get("speedup", 0.0))
                if origin == "llm" and budget.get("require_review"):
                    # LLM proposals require human review — park the
                    # best one instead of promoting it.
                    _park_review(src, notes, fit, kb_root, task_key)
                    history.append({"gen": gen, "stage": "review_required",
                                    "notes": notes, "ok": True})
                    continue
                novelty = 0.0
                if origin != "llm":
                    vector = _policy_vector(src)
                    novelty = _novelty(
                        vector, visited, dim_sensitivity,
                        visited_fitness,
                        best_fit["median_speedup"])
                    visited.add(vector)
                    visited_fitness.setdefault(
                        vector, fit["median_speedup"])
                    if portfolio_on:
                        survivor_sha = hashlib.sha256(
                            src.encode("utf-8")).hexdigest()[:12]
                        _update_portfolio(niches, src, fit, notes,
                                          survivor_sha, novelty=novelty)
                if adjusted > bar:
                    qualifiers.append({"src": src, "notes": notes,
                                       "fit": fit, "kind": "score",
                                       "effective": adjusted,
                                       "novelty": novelty})
                elif origin != "llm" and bar > 0:
                    bonus = novelty_bonus * novelty
                    if novelty_bonus > 0.0 and adjusted + bonus > bar:
                        qualifiers.append({"src": src, "notes": notes,
                                           "fit": fit, "kind": "novelty",
                                           "effective": adjusted + bonus,
                                           "novelty": novelty})
                    elif (anneal_accept_prob > 0.0
                          and adjusted >= bar - anneal_margin
                          and rng.random() < anneal_accept_prob):
                        qualifiers.append({"src": src, "notes": notes,
                                           "fit": fit, "kind": "anneal",
                                           "effective": adjusted,
                                           "novelty": 0.0})
                    elif (bar - adjusted) <= incubation_margin * bar:
                        incubating.append({
                            "src": src, "notes": notes, "fit": fit,
                            "origin": origin, "age": 0,
                        })
                        history.append({"gen": gen, "stage": "incubating",
                                        "notes": notes, "ok": True})
                    else:
                        # Negative memory: exhausted variants are tabu'd
                        # for the next tabu_campaigns campaigns.
                        _record_tabu(kb_root, vector, tabu_campaigns)
            if spec_fitness and qualifiers:
                # The indirect evolving function: score the top promotion
                # candidates against the distilled spec (CPU-only); a
                # candidate that conforms well becomes a spec qualifier
                # between score and novelty.
                from tilegen.evolve.spec import spec_conformance

                ranked_pre = sorted(
                    qualifiers, key=lambda q: -q["effective"])[:2]
                for q in ranked_pre:
                    sha = hashlib.sha256(
                        q["src"].encode("utf-8")).hexdigest()[:12]
                    if sha not in spec_cache:
                        score, report = spec_conformance(
                            q["src"], weights=spec_weights or None)
                        spec_cache[sha] = score
                        q["spec_report"] = report
                        spec_cache_path = (_meta_dir(kb_root)
                                           / "spec_scores.json")
                        spec_cache_path.write_text(
                            json.dumps(spec_cache, indent=2),
                            encoding="utf-8")
                    q["spec_score"] = spec_cache[sha]
                best_spec = max(ranked_pre,
                                key=lambda q: q["spec_score"])
                if (best_spec["spec_score"] >= spec_threshold
                        and best_spec["spec_score"] > spec_baseline):
                    spec_qualified += 1
                    qualifiers.append({
                        "src": best_spec["src"],
                        "notes": best_spec["notes"]
                        + [f"spec: {best_spec['spec_score']:.2f}"],
                        "fit": best_spec["fit"], "kind": "spec",
                        "effective": best_spec["effective"],
                        "novelty": best_spec["novelty"],
                        "spec_score": best_spec["spec_score"],
                        "spec_report": best_spec.get("spec_report", {})})
                    history.append({"gen": gen, "stage": "spec_qualified",
                                    "notes": [f"{best_spec['spec_score']:.2f}"],
                                    "ok": True})
            if qualifiers:
                qualifiers = _rank_qualifiers(qualifiers)
                best_q = qualifiers[0]
                # Bounded-regret acceptance: with probability
                # anneal_accept_prob, accept a step down within the
                # regret budget so the walk can cross deceptive barriers
                # (the LCB/gate chain below still guards the promotion).
                regret_budget = float(
                    budget.get("anneal_regret_budget", 0.5))
                if (anneal_accept_prob > 0.0 and regret_budget > 0.0
                        and rng.random() < anneal_accept_prob):
                    within = [q for q in qualifiers if
                              q["effective"]
                              >= best_q["effective"] - regret_budget]
                    if len(within) > 1:
                        best_q = rng.choice(within)
                src = best_q["src"]
                notes = best_q["notes"]
                fit = best_q["fit"]
                # Confirmation throttling: clear wins (beyond the margin
                # over the bar) skip the confirm re-scores; borderline
                # wins still pay for the LCB confirmation.
                bar_now = max(best_fit["median_speedup"],
                              champion.get("speedup", 0.0))
                confirm_margin = float(budget.get("confirm_margin", 0.0))
                clear_win = (
                    confirm_margin > 0.0 and bar_now > 0.0
                    and fit["median_speedup"]
                    >= (1.0 + confirm_margin) * bar_now)
                clear_win = clear_win or _spec_clear_win(
                    best_q, spec_baseline,
                    float(budget.get("spec_margin", 0.15)),
                    fit["median_speedup"], bar_now)
                confirmed = clear_win
                if clear_win:
                    # Promotion proceeds without the confirm re-scores.
                    history.append({"gen": gen, "stage": "confirm_skipped",
                                    "notes": notes, "ok": True})
                elif _confirm_promotion(
                    src, tasks, kb_root, inner_budget,
                    best_fit.get("seed_scores") or [], seeds, budget,
                ):
                    confirmed = True
                else:
                    history.append({"gen": gen, "stage": "confirm",
                                    "notes": notes, "ok": False})
                if best_q.get("kind") == "spec" and not confirmed:
                    spec_outcomes.append(
                        (best_q.get("spec_report", {}), 0,
                         best_q.get("spec_score", 0.0) - spec_baseline))
                if confirmed:
                    if best_q.get("kind") == "spec":
                        spec_confirmed += 1
                        spec_outcomes.append(
                            (best_q.get("spec_report", {}), 1,
                             best_q.get("spec_score", 0.0)
                             - spec_baseline))
                    best_fit = fit
                    new_sha = _promote(src, fit, kb_root, notes, task_key)
                    if portfolio_on:
                        _update_portfolio(niches, src, fit, notes, new_sha,
                                          novelty=best_q["novelty"])
                    # Lineage: remember who enabled this win, and
                    # retro-credit ancestors on a large jump.
                    lineage_map[new_sha] = last_promoted_sha
                    if (last_promoted_sha is not None
                            and fit["median_speedup"]
                            > (1.0 + lineage_threshold) * best_median_so_far):
                        ancestor = last_promoted_sha
                        depth = 0
                        walked: set[str] = set()
                        while ancestor and ancestor not in walked:
                            walked.add(ancestor)
                            _record_lineage_credit(
                                kb_root, ancestor, new_sha,
                                (fit["median_speedup"] - best_median_so_far)
                                * (lineage_discount ** depth))
                            ancestor = lineage_map.get(ancestor)
                            depth += 1
                        history.append({"gen": gen, "stage": "lineage_credit",
                                        "notes": notes, "ok": True})
                    if fit["median_speedup"] > best_median_so_far:
                        best_median_so_far = fit["median_speedup"]
                        best_policy_src = src
                    last_promoted_sha = new_sha
                    best_sha = new_sha
                    best_notes = notes
                    incumbent = src
                    mutation_bias = policy_bias(fit.get("telemetry_agg", {}))
                    if best_q["kind"] == "novelty":
                        history.append({"gen": gen,
                                        "stage": "novelty_promoted",
                                        "notes": notes, "ok": True})
                    elif best_q["kind"] == "anneal":
                        history.append({"gen": gen,
                                        "stage": "annealed_promoted",
                                        "notes": notes, "ok": True})
                    if champion and champion["speedup"] is not None \
                            and fit["median_speedup"] \
                            >= (1.0 + victory_margin) * champion["speedup"]:
                        victory = True
            # Credits revival: when a generation truly stagnates (no
            # qualifiers), re-incubate the most-credited ancestor so a
            # keystone policy from an earlier win gets another chance.
            if (credits_revive_on and not qualifiers
                    and revived_count < revive_cap):
                for entry in _credited_ancestors(kb_root):
                    archived = _meta_dir(kb_root) / f"zero_{entry['sha']}.py"
                    if not archived.exists():
                        continue
                    try:
                        revived_src = archived.read_text(encoding="utf-8")
                    except OSError:
                        continue
                    if revived_src == incumbent:
                        continue
                    incubating.append({
                        "src": revived_src, "notes": ["credits revival"],
                        "fit": None, "origin": "credits", "age": 0,
                    })
                    revived_count += 1
                    history.append({"gen": gen, "stage": "credits_revived",
                                    "notes": [entry["sha"]], "ok": True})
                    break
            # Long-vision: re-score incubating variants with a doubled inner
            # horizon; promote if the longer horizon pays off, drop when the
            # incubation window expires.
            if incubating:
                long_budget = dict(inner_budget)
                long_budget["generations"] = max(
                    1, int(long_budget.get("generations", 2)) * 2)
                bar_now = max(best_fit["median_speedup"],
                              champion.get("speedup", 0.0))
                for entry in list(incubating):
                    entry["age"] += 1
                    refit = _score_source(
                        entry["src"], tasks, kb_root / "meta_work", seeds,
                        _scoring_budget(entry["src"], long_budget, True,
                                        2.0))
                    if refit is None:
                        incubating.remove(entry)
                        history.append({"gen": gen, "stage": "incubation_failed",
                                        "notes": entry["notes"], "ok": False})
                        continue
                    entry["fit"] = refit
                    penalty = _COMPLEXITY_WEIGHT * max(
                        len(entry["src"]) - len(incumbent), 0) / 100.0
                    if refit["median_speedup"] - penalty > bar_now:
                        if not _confirm_promotion(
                            entry["src"], tasks, kb_root, long_budget,
                            best_fit.get("seed_scores") or [], seeds, budget,
                        ):
                            history.append({"gen": gen, "stage": "confirm",
                                            "notes": entry["notes"],
                                            "ok": False})
                            continue
                        new_sha = _promote(entry["src"], refit, kb_root,
                                           entry["notes"], task_key)
                        if portfolio_on:
                            _update_portfolio(niches, entry["src"], refit,
                                              entry["notes"], new_sha)
                        lineage_map[new_sha] = last_promoted_sha
                        best_fit = refit
                        if refit["median_speedup"] > best_median_so_far:
                            best_median_so_far = refit["median_speedup"]
                            best_policy_src = incumbent
                        last_promoted_sha = new_sha
                        best_sha = new_sha
                        best_notes = entry["notes"]
                        incumbent = entry["src"]
                        mutation_bias = policy_bias(
                            refit.get("telemetry_agg", {}))
                        incubating.remove(entry)
                        history.append({"gen": gen, "stage": "incubation_promoted",
                                        "notes": entry["notes"], "ok": True})
                        if champion and champion["speedup"] is not None \
                                and refit["median_speedup"] \
                                >= (1.0 + victory_margin) \
                                * champion["speedup"]:
                            victory = True
                    elif entry["age"] >= incubation:
                        incubating.remove(entry)
                        history.append({"gen": gen, "stage": "incubation_expired",
                                        "notes": entry["notes"], "ok": False})

            if victory and not continue_past_victory:
                break

        if portfolio_on and niches:
            try:
                from tilegen.evolve.adapter import candidate_to_dict

                serializable = {}
                for name, entry in niches.items():
                    out = dict(entry)
                    if out["fit"].get("best_candidate") is not None:
                        out["fit"] = dict(out["fit"])
                        out["fit"]["best_candidate"] = candidate_to_dict(
                            out["fit"]["best_candidate"])
                    serializable[name] = {
                        "sha": out["sha"], "notes": out["notes"],
                        "novelty": out["novelty"], "robust": out["robust"],
                        "median_speedup": out["fit"]["median_speedup"],
                    }
                (_meta_dir(kb_root) / "portfolio.json").write_text(
                    json.dumps(serializable, indent=2), encoding="utf-8")
            except OSError:
                pass
        try:
            _save_snapshot(kb_root, task_key, champion,
                           best_fit["median_speedup"])
        except OSError:
            pass
        notebook_entry = {
            "campaign_ts": campaign_ts,
            "task_key": task_key,
            "champion_engine": champion.get("engine"),
            "champion_speedup": champion.get("speedup"),
            "promoted": best_notes[0] != "bootstrap" if best_notes else False,
            "victory": victory,
            "best_median_speedup": best_fit["median_speedup"],
            "notes": best_notes[-3:],
        }
        if bool(budget.get("llm_reflect", False)):
            report = {
                "campaign_ts": campaign_ts,
                "task_key": task_key,
                "champion_engine": champion.get("engine"),
                "champion_speedup": champion.get("speedup"),
                "promoted": notebook_entry["promoted"],
                "victory": victory,
                "best_median_speedup": best_fit["median_speedup"],
                "env_shifted": any(
                    h.get("stage") == "env_shift" for h in history),
                "lineage_credits": len(lineage_map),
                "portfolio_niches": {
                    name: {"median": entry["median"],
                           "novelty": entry["novelty"]}
                    for name, entry in niches.items()
                } if niches else {},
                "history_stages": [h.get("stage") for h in history][-12:],
                "recent_notes": best_notes[-3:],
            }
            reflection = _reflect_after_action(kb_root, budget, report)
            if reflection is not None:
                notebook_entry["lesson"] = reflection["lesson"]
                notebook_entry["source"] = "llm"
                if reflection.get("portfolio"):
                    _park_curation(kb_root, reflection["portfolio"], report)
                    notebook_entry["portfolio_curation"] = (
                        reflection["portfolio"])
                if reflection.get("meta_knobs"):
                    _park_knob_proposals(
                        kb_root, reflection["meta_knobs"], report)
                    notebook_entry["knob_proposals"] = list(
                        reflection["meta_knobs"])
                if reflection.get("policy"):
                    refined_src = _set_policy(
                        incumbent, reflection["policy"])
                    if (refined_src != incumbent
                            and not static_gate(refined_src)
                            and not smoke_gate(refined_src)):
                        sha = _park_review(
                            refined_src, ["after-action reflection"],
                            {"median_speedup": best_fit["median_speedup"]},
                            kb_root, task_key)
                        notebook_entry["reflection_parked_sha"] = sha
        try:
            _append_notebook(kb_root, notebook_entry)
        except OSError:
            pass
        try:
            archive_path.write_text(
                json.dumps([list(vec) for vec in visited], indent=2),
                encoding="utf-8")
        except OSError:
            pass
        if spec_fitness:
            stats_path = _meta_dir(kb_root) / "spec_stats.json"
            margins_ok = [m for _r, o, m in spec_outcomes if o == 1]
            margins_bad = [m for _r, o, m in spec_outcomes if o == 0]
            stats_payload = {
                "qualified": spec_qualified,
                "confirmed": spec_confirmed,
                "confirmed_margin_mean": (
                    sum(margins_ok) / len(margins_ok)
                    if margins_ok else 0.0),
                "rejected_margin_mean": (
                    sum(margins_bad) / len(margins_bad)
                    if margins_bad else 0.0),
            }
            stats_path.write_text(
                json.dumps(stats_payload, indent=2),
                encoding="utf-8")
            # Persist the spec->confirmation outcome pairs (deduped by
            # report content, capped) for the next campaign's weight fit.
            from tilegen.evolve.spec import learn_weights

            outcomes_path = _meta_dir(kb_root) / "spec_outcomes.json"
            stored: list = []
            if outcomes_path.exists():
                try:
                    stored = json.loads(
                        outcomes_path.read_text(encoding="utf-8"))
                except (json.JSONDecodeError, OSError):
                    stored = []
            seen = set()
            for entry in stored:
                if len(entry) >= 2:
                    seen.add((tuple(sorted(entry[0].items())), entry[1]))
            for report, outcome, margin in spec_outcomes:
                key = (tuple(sorted(report.items())), outcome)
                if key not in seen:
                    stored.append([report, outcome, margin])
                    seen.add(key)
            outcomes_path.write_text(
                json.dumps(stored[-64:], indent=2), encoding="utf-8")
        # Self-baseline persistence gate: if the walk ended on a policy
        # no better than the ORIGINAL policy's own search result, do not
        # persist the regression — the evolved ZeroEngine must never be
        # worse than its un-evolved self.
        if (best_sha is not None and original_zero_src is not None
                and best_median_so_far > baseline_own
                and best_policy_src is not None):
            # Persist the walk's BEST policy (self-improving by
            # construction), not necessarily the last promotion.
            if ZERO_PATH.read_text(encoding="utf-8") != best_policy_src:
                tmp = ZERO_PATH.with_suffix(".py.tmp")
                tmp.write_text(best_policy_src, encoding="utf-8")
                os.replace(tmp, ZERO_PATH)
        elif (best_sha is not None and original_zero_src is not None
              and best_median_so_far <= baseline_own):
            # The walk never beat the original policy's own result:
            # do not persist a regression.
            tmp = ZERO_PATH.with_suffix(".py.tmp")
            tmp.write_text(original_zero_src, encoding="utf-8")
            os.replace(tmp, ZERO_PATH)
            # Restore the knowledge-store snapshots so the ledger /
            # portfolio / policy memory do not remember reverted policies.
            for snap_path, snap in (
                (_ledger_path(kb_root), _ledger_snap),
                (_meta_dir(kb_root) / "portfolio.json", _portfolio_snap),
                (_meta_dir(kb_root) / f"policy_{task_key}.json",
                 _policy_mem_snap),
            ) + tuple(
                (_meta_dir(kb_root) / name, _spec_snaps[name])
                for name in _spec_artifacts
            ):
                if snap is None:
                    snap_path.unlink(missing_ok=True)
                else:
                    snap_path.write_text(snap, encoding="utf-8")
            history.append({"gen": max(0, gen - 1),
                            "stage": "self_baseline_revert",
                            "notes": ["no policy better than the original; "
                                      "reverted"], "ok": True})
        record = {
            "campaign_ts": campaign_ts,
            "task_key": task_key,
            "best_sha": best_sha,
            "promoted": best_notes[0] != "bootstrap" if best_notes else False,
            "champion_speedup": champion.get("speedup"),
            "champion_engine": champion.get("engine"),
            "victory": victory,
            "history": history,
        }
        _meta_dir(kb_root)
        (_meta_dir(kb_root)
         / f"campaign_{int(campaign_ts * 1e6):.0f}.json").write_text(
            json.dumps(record, indent=2), encoding="utf-8"
        )

        winner = best_fit.get("best_candidate")
        if champion.get("candidate") is not None and not victory:
            winner = champion["candidate"]
        if winner is None:
            winner = KernelCandidate(
                candidate_id=f"zero-{best_sha}", parent_ids=["meta_evolver"],
                vtm_ir=initial_kernel,
                rationale="; ".join(best_notes) + (" [victory]" if victory else ""),
            )
        return winner


def _bootstrap_source() -> str:
    """Fallback when zero.py is missing: refuse clearly rather than fabricate."""
    raise RuntimeError(
        f"{ZERO_PATH} is missing; the Zero evolver artifact must exist before "
        "the Meta-Evolver can run (it is shipped with the repository)."
    )


__all__ = [
    "MetaEvolverEngine",
    "ZERO_PATH",
    "static_gate",
    "smoke_gate",
    "mutate_source",
    "llm_propose_policy",
    "_fd_variants",
    "_confirm_promotion",
    "policy_bias",
    "load_best_policy",
    "_promote",
    "_policy_values",
    "_set_policy",
]
