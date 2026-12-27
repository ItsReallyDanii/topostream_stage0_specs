"""
src/topostream/cli.py
=======================
CLI entrypoint for the topostream pipeline.

Supports four sub-commands per agents/06_cli_reproduce.md:
    reproduce  — full sweep over L/T grid, extract, pair, emit tokens
    sweep      — single temperature run
    validate   — validate all tokens in results/ against JSON schema
    plot       — generate metric plots into figures/

Usage:
    python -m topostream.cli reproduce --config configs/default.yaml
    python -m topostream.cli sweep --model XY --L 16 --T 0.9 --seed 42
    python -m topostream.cli validate --results-dir results/
    python -m topostream.cli plot --results-dir results/ --output figures/
"""

from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import os
from collections.abc import Callable, Iterable
from concurrent.futures import Future, ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import jsonschema
import numpy as np

from topostream.io.json_utils import json_default

logger = logging.getLogger("topostream.cli")


# ===================================================================
# Config loader
# ===================================================================


def _load_config(path: str | Path) -> dict[str, Any]:
    """Load YAML config file.  Requires PyYAML (declared in pyproject.toml)."""
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "ERROR: PyYAML is required for config loading but is not installed.\n"
            "Install it with:  pip install pyyaml\n"
            "Or install the full package:  pip install topostream"
        ) from exc
    with open(path) as f:
        return yaml.safe_load(f)


def _make_T_list(t_range: dict) -> list[float]:
    """Build monotone temperature list from config range dict."""
    return list(
        np.linspace(
            t_range["start"],
            t_range["stop"],
            t_range["n_points"],
        )
    )


def _parse_r_max(policy: str, L: int) -> float:
    """Evaluate r_max policy string like 'L/4'."""
    # Only support L/N pattern for safety
    if policy.startswith("L/"):
        denom = int(policy[2:])
        return L / denom
    return float(policy)


# ===================================================================
# Provenance factory
# ===================================================================


def _make_provenance(
    model: str,
    L: int,
    T: float,
    seed: int,
    sweep_index: int,
    config: dict | None = None,
) -> dict:
    prov: dict[str, Any] = {
        "model": model,
        "L": L,
        "T": T,
        "seed": seed,
        "sweep_index": sweep_index,
        "schema_version": "1.1.0",
    }
    if config:
        for k in ("N_equil", "N_meas", "N_thin", "r_max_policy"):
            if k in config:
                prov[k] = config[k]
    return prov


# ===================================================================
# Single-sweep pipeline
# ===================================================================


def _run_single_sweep(
    model: str,
    L: int,
    T: float,
    seed: int,
    N_equil: int,
    N_meas: int,
    N_thin: int,
    r_max: float,
    output_dir: Path,
    sweep_index: int = 0,
    config: dict | None = None,
) -> list[dict]:
    """Run simulation → extraction → pairing → emit tokens for one (L,T,seed)."""
    from topostream.extract.pairing import extract_and_pair_tokens
    from topostream.metrics.clock import compute_clock6_order, compute_psi6

    logger.info("sweep: model=%s L=%d T=%.4f seed=%d", model, L, T, seed)

    # 1. Simulate — dispatch on model
    if model == "XY":
        from topostream.simulate.xy_numba import run_xy

        result = run_xy(
            L=L,
            T=T,
            J=1.0,
            N_equil=N_equil,
            N_meas=N_meas,
            N_thin=N_thin,
            seed=seed,
        )
    elif model == "clock6":
        from topostream.simulate.clock6_numba import run_clock6

        result = run_clock6(
            L=L,
            T=T,
            J=1.0,
            N_equil=N_equil,
            N_meas=N_meas,
            N_thin=N_thin,
            seed=seed,
        )
    else:
        raise ValueError(f"Unknown model: {model!r}. Supported: 'XY', 'clock6'.")
    cfg = result["configs"][-1]  # Last thinned config

    # Save spin config as .npy (SPEC_INPUTS §3)
    fname = f"sim_{model}_{L}x{L}_T{T:.4f}_seed{seed:04d}.npy"
    np.save(output_dir / fname, cfg)

    prov = _make_provenance(model, L, T, seed, sweep_index, config)

    # 2-5. Extract vortices, pair, and schema-validate — FAIL LOUDLY on first error
    def _on_validation_error(i: int, tok: dict, e: Exception) -> None:
        logger.error("Schema validation FAILED on token %d: %s", i, e)
        logger.error("Token: %s", json.dumps(tok, indent=2, default=str))
        raise SystemExit(f"FATAL: token {i} failed schema validation: {e}") from e

    vortex_tokens, pair_result, all_tokens = extract_and_pair_tokens(
        cfg,
        prov,
        L=L,
        r_max=r_max,
        on_validation_error=_on_validation_error,
    )

    # 6. Write tokens to JSONL
    tokens_file = output_dir / f"tokens_{model}_{L}x{L}_T{T:.4f}_seed{seed:04d}.jsonl"
    with tokens_file.open("w") as f:
        for tok in all_tokens:
            f.write(json.dumps(tok, default=json_default) + "\n")

    # 7. Write summary JSON (for metric aggregation)
    upsilon = result["helicity"]
    upsilon_err = result["helicity_err"]
    rho = len(vortex_tokens) / (L * L)
    f_paired = pair_result["f_paired"]
    psi6_val = float(abs(compute_psi6(cfg)))

    # Model-aware primary order parameter.
    # For clock6: clock6_order is the meaningful discriminant; |ψ₆| is
    # algebraically near-1 for all discrete clock configs and is kept only
    # as a diagnostic.
    # For XY: |ψ₆| is a continuous observable and may be used diagnostically;
    # no single-site order parameter is the standard primary metric here.
    if model == "clock6":
        primary_order_name = "clock6_order"
        primary_order_value = compute_clock6_order(cfg)
    else:  # XY and any future continuous model
        primary_order_name = "psi6_mag"
        primary_order_value = psi6_val

    summary = {
        "model": model,
        "L": L,
        "T": T,
        "seed": seed,
        "n_vortices": len(vortex_tokens),
        "n_pairs": len(pair_result["pairs"]),
        "rho": rho,
        "f_paired": f_paired,
        "upsilon": upsilon,
        "upsilon_err": upsilon_err,
        "psi6_mag": psi6_val,  # diagnostic for all models
        "primary_order_name": primary_order_name,
        "primary_order_value": primary_order_value,
        "r_max_used": r_max,
    }
    # For clock6 also store clock6_order explicitly so it is introspectable
    # without having to read primary_order_name first.
    if model == "clock6":
        summary["clock6_order"] = primary_order_value

    summary_file = output_dir / f"summary_{model}_{L}x{L}_T{T:.4f}_seed{seed:04d}.json"
    with summary_file.open("w") as f:
        json.dump(summary, f, indent=2, default=json_default)

    logger.info(
        "  → %d vortex tokens, %d pair tokens, Υ=%.4f, %s=%.4f",
        len(vortex_tokens),
        len(pair_result["pairs"]),
        upsilon,
        primary_order_name,
        primary_order_value,
    )

    return all_tokens


# ===================================================================
# Parallel reproduce helpers
# ===================================================================

_SweepJob = tuple[int, str, int, float, int, float]


def _positive_int(value: str) -> int:
    """Argparse type validator for strictly positive integers (>= 1)."""
    try:
        ivalue = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid integer value: {value!r}") from exc
    if ivalue < 1:
        raise argparse.ArgumentTypeError(
            f"must be a positive integer (>= 1), got {ivalue}"
        )
    return ivalue


def _resolve_workers(
    cli_workers: int | None,
    config: dict[str, Any],
    total_runs: int,
) -> int:
    """Resolve worker count from CLI flag, YAML config, and CPU count.

    Precedence: ``--workers`` CLI flag > ``workers`` key in YAML config >
    ``os.cpu_count() or 1``. Rejects values < 1 (or non-integer values) and
    caps the resolved count at ``max(1, total_runs)``.
    """
    raw: Any
    if cli_workers is not None:
        raw = cli_workers
    elif config.get("workers") is not None:
        raw = config["workers"]
    else:
        raw = os.cpu_count() or 1

    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 1:
        raise ValueError(f"workers must be a positive integer (>= 1), got {raw!r}")

    return min(raw, max(1, total_runs))


def _build_sweep_jobs(
    models: list[str],
    L_values: list[int],
    seeds: list[int],
    T_list: list[float],
    r_max_policy: str,
) -> list[_SweepJob]:
    """Pre-build ordered sweep jobs ``(sweep_idx, model, L, r_max, seed, T)``."""
    jobs: list[_SweepJob] = []
    sweep_idx = 0
    for model in models:
        for L in L_values:
            r_max = _parse_r_max(r_max_policy, L)
            for seed in seeds:
                for T in T_list:
                    jobs.append((sweep_idx, model, L, r_max, seed, T))
                    sweep_idx += 1
    return jobs


def _run_sweep_worker(
    job: _SweepJob,
    N_equil: int,
    N_meas: int,
    N_thin: int,
    output_dir: str,
    config: dict[str, Any],
) -> tuple[int, dict[str, Any], int]:
    """Top-level spawn-safe worker for a single reproduce parameter point.

    Returns only ``(sweep_idx, sweep_state, n_tokens)`` to keep IPC payloads
    compact.
    """
    sweep_idx, model, L, r_max, seed, T = job
    try:
        tokens = _run_single_sweep(
            model=model,
            L=L,
            T=T,
            seed=seed,
            N_equil=N_equil,
            N_meas=N_meas,
            N_thin=N_thin,
            r_max=r_max,
            output_dir=Path(output_dir),
            sweep_index=sweep_idx,
            config=config,
        )
    except SystemExit as exc:
        raise RuntimeError(
            f"Sweep failed for model={model} L={L} T={T:.4f} seed={seed} "
            f"(sweep_index={sweep_idx}): {exc}"
        ) from exc

    state = _extract_sweep_state(tokens, L)
    return sweep_idx, state, len(tokens)


def _prewarm_numba_kernels(models: Iterable[str]) -> None:
    """Pre-warm Numba-jitted kernels in the parent process before spawning workers.

    Populates the on-disk Numba cache once for the models present in the active
    configuration (``"XY"``, ``"clock6"``, or both) plus helicity calculation,
    using minimal in-memory arrays whose dtypes and dimensions match runtime
    calls.  Creates no output files and does not alter RNG seeds for real sweeps.
    """
    active_models = set(models)
    warm_xy = "XY" in active_models
    warm_clock6 = "clock6" in active_models
    if not (warm_xy or warm_clock6):
        return

    from topostream.metrics.helicity import _helicity_single_numba
    from topostream.simulate._mc_common import _STEP_SIZE, _make_rng_state

    L = 2
    theta = np.zeros((L, L), dtype=np.float64)
    order = np.empty(L * L, dtype=np.int64)
    rng_state = _make_rng_state(1)

    if warm_xy:
        from topostream.simulate._mc_common import _run_xy_sweeps, _total_energy

        cos_t = np.ones((L, L), dtype=np.float64)
        sin_t = np.zeros((L, L), dtype=np.float64)
        energies_out = np.empty(1, dtype=np.float64)
        energy = _total_energy(cos_t, sin_t, L, 1.0)
        _run_xy_sweeps(
            theta,
            cos_t,
            sin_t,
            order,
            L,
            1.0,
            1.0,
            rng_state,
            _STEP_SIZE,
            1,
            True,
            energy,
            energies_out,
        )

    if warm_clock6:
        from topostream.metrics.clock import CLOCK6_ALLOWED_ANGLES
        from topostream.simulate._mc_common import (
            _angles_to_states,
            _metropolis_sweep_clock6_int,
            _total_energy_int,
        )

        state = _angles_to_states(theta, CLOCK6_ALLOWED_ANGLES)
        energy = _total_energy_int(state, L, 1.0)
        _metropolis_sweep_clock6_int(
            state,
            L,
            1.0,
            1.0,
            rng_state,
            _STEP_SIZE,
            order,
            True,
            energy,
        )

    _helicity_single_numba(theta, 1.0, 1.0)


def _terminate_executor(executor: ProcessPoolExecutor) -> None:
    """Cancel pending futures and terminate any live worker processes."""
    procs = list((getattr(executor, "_processes", None) or {}).values())
    executor.shutdown(wait=False, cancel_futures=True)
    for proc in procs:
        if proc.is_alive():
            proc.terminate()
    for proc in procs:
        proc.join(timeout=5)


# ===================================================================
# Sub-commands
# ===================================================================


def cmd_reproduce(args: argparse.Namespace) -> None:
    """Full reproduce run over L/T grid."""
    config = _load_config(args.config)
    output_dir = Path(config.get("output_dir", "results/"))
    output_dir.mkdir(parents=True, exist_ok=True)

    models = config.get("models", ["XY"])
    L_values = config.get("L_values", [16])
    T_list = _make_T_list(config["T_range"])
    seeds = config.get("seeds", [42])
    N_equil = config.get("N_equil", 10000)
    N_meas = config.get("N_meas", 50000)
    N_thin = config.get("N_thin", 50)
    r_max_policy = config.get("r_max_policy", "L/4")

    jobs = _build_sweep_jobs(models, L_values, seeds, T_list, r_max_policy)
    total_runs = len(jobs)

    cli_workers = getattr(args, "workers", None)
    try:
        workers = _resolve_workers(cli_workers, config, total_runs)
    except ValueError as exc:
        logger.error("Invalid workers configuration: %s", exc)
        raise SystemExit(f"ERROR: {exc}") from exc

    logger.info("reproduce: %d total sweeps (workers=%d)", total_runs, workers)

    sweep_results: dict[int, tuple[dict[str, Any], int]] = {}

    if workers == 1:
        for sweep_idx, model, L, r_max, seed, T in jobs:
            tokens = _run_single_sweep(
                model=model,
                L=L,
                T=T,
                seed=seed,
                N_equil=N_equil,
                N_meas=N_meas,
                N_thin=N_thin,
                r_max=r_max,
                output_dir=output_dir,
                sweep_index=sweep_idx,
                config=config,
            )
            sweep_results[sweep_idx] = (
                _extract_sweep_state(tokens, L),
                len(tokens),
            )
    else:
        _prewarm_numba_kernels(models)
        mp_ctx = multiprocessing.get_context("spawn")
        executor = ProcessPoolExecutor(max_workers=workers, mp_context=mp_ctx)
        future_to_job: dict[Future[tuple[int, dict[str, Any], int]], _SweepJob] = {}
        failed = False
        try:
            for job in jobs:
                fut = executor.submit(
                    _run_sweep_worker,
                    job,
                    N_equil,
                    N_meas,
                    N_thin,
                    str(output_dir),
                    config,
                )
                future_to_job[fut] = job

            for fut in as_completed(future_to_job):
                job = future_to_job[fut]
                try:
                    sweep_idx, state, n_tokens = fut.result()
                except Exception as exc:
                    failed = True
                    sweep_idx, model, L, _r_max, seed, T = job
                    logger.error(
                        "Sweep failed for model=%s L=%d T=%.4f seed=%d "
                        "(sweep_index=%d): %s",
                        model,
                        L,
                        T,
                        seed,
                        sweep_idx,
                        exc,
                    )
                    for pending in future_to_job:
                        pending.cancel()
                    _terminate_executor(executor)
                    raise SystemExit(
                        f"FATAL: sweep failed for model={model} L={L} "
                        f"T={T:.4f} seed={seed} (sweep_index={sweep_idx}): {exc}"
                    ) from exc
                sweep_results[sweep_idx] = (state, n_tokens)
        except BaseException:
            if not failed:
                failed = True
                for pending in future_to_job:
                    pending.cancel()
                _terminate_executor(executor)
            raise
        finally:
            if not failed:
                executor.shutdown(wait=True)

    # --- Emit sweep_delta tokens in canonical (model, L, seed, T) order ---
    total_tokens = 0
    prev_state: dict[str, dict[str, Any]] = {}
    for sweep_idx, model, L, _r_max, seed, T in jobs:
        current_state, n_tokens = sweep_results[sweep_idx]
        total_tokens += n_tokens
        prev_key = f"{model}_{L}_{seed}"
        if prev_key in prev_state:
            deltas = _make_sweep_deltas(
                prev_state[prev_key],
                current_state,
                T_from=prev_state[prev_key]["T"],
                T_to=T,
                provenance=_make_provenance(
                    model,
                    L,
                    T,
                    seed,
                    sweep_idx,
                    config,
                ),
            )
            total_tokens += len(deltas)
            # Write deltas to their own JSONL
            delta_file = output_dir / (
                f"deltas_{model}_{L}x{L}_T{T:.4f}_seed{seed:04d}.jsonl"
            )
            with delta_file.open("w") as f:
                for d in deltas:
                    f.write(json.dumps(d, default=json_default) + "\n")

        current_state = dict(current_state)
        current_state["T"] = T
        prev_state[prev_key] = current_state

    logger.info("reproduce complete: %d total tokens emitted.", total_tokens)

    # --- Run multi-seed aggregation ---
    from topostream.aggregate.confidence import aggregate_results_dir

    agg_results = aggregate_results_dir(output_dir)
    logger.info(
        "aggregation complete: %d condition groups processed.",
        len(agg_results),
    )


def cmd_sweep(args: argparse.Namespace) -> None:
    """Single temperature sweep."""
    output_dir = Path("results/")
    output_dir.mkdir(parents=True, exist_ok=True)
    r_max = args.L / 4.0
    _run_single_sweep(
        model=args.model,
        L=args.L,
        T=args.T,
        seed=args.seed,
        N_equil=args.N_equil,
        N_meas=args.N_meas,
        N_thin=args.N_thin,
        r_max=r_max,
        output_dir=output_dir,
    )


def _check_token_validation_error(
    tok: dict[str, Any],
) -> jsonschema.ValidationError | None:
    """Return the ValidationError if *tok* fails schema validation, else None."""
    from topostream.io.schema_validate import validate_token

    try:
        validate_token(tok)
    except jsonschema.ValidationError as exc:
        return exc
    return None


def cmd_validate(args: argparse.Namespace) -> None:
    """Validate all JSONL tokens in results dir against schema."""
    results_dir = Path(args.results_dir)
    if not results_dir.exists():
        logger.error("Results directory does not exist: %s", results_dir)
        raise SystemExit(1)

    jsonl_files = sorted(results_dir.glob("*.jsonl"))
    if not jsonl_files:
        logger.error("No .jsonl files found in %s", results_dir)
        raise SystemExit(1)

    total = 0
    errors = 0
    for jf in jsonl_files:
        with jf.open() as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                tok = json.loads(line)
                total += 1
                err = _check_token_validation_error(tok)
                if err is not None:
                    errors += 1
                    logger.error(
                        "FAIL: %s line %d: %s",
                        jf.name,
                        line_num,
                        err,
                    )
                    if errors == 1:
                        logger.error(
                            "First failing token: %s",
                            json.dumps(tok, indent=2, default=str),
                        )

    if errors:
        logger.error("%d / %d tokens FAILED validation.", errors, total)
        raise SystemExit(1)

    logger.info(
        "validate: %d tokens from %d files — ALL PASSED.", total, len(jsonl_files)
    )


def _save_temperature_plot(
    plt: Any,
    grouped: dict[tuple[str, int], list[dict]],
    output_path: Path,
    *,
    ylabel: str,
    title: str,
    y_fn: Callable[[dict], float],
    label_fn: Callable[[str, int, list[dict]], str] | None = None,
    vline: tuple[float, str] | None = None,
) -> None:
    """Render and save a grouped metric-vs-temperature figure."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for (model, L), data in sorted(grouped.items()):
        data.sort(key=lambda x: x["T"])
        Ts = [d["T"] for d in data]
        ys = [y_fn(d) for d in data]
        label = label_fn(model, L, data) if label_fn is not None else f"{model} L={L}"
        ax.plot(Ts, ys, "o-", markersize=3, label=label)
    if vline is not None:
        ax.axvline(vline[0], color="gray", linestyle="--", alpha=0.5, label=vline[1])
    ax.set_xlabel("T")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    logger.info("Saved: %s", output_path)


def cmd_plot(args: argparse.Namespace) -> None:
    """Generate metric plots from results summaries."""
    results_dir = Path(args.results_dir)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    summary_files = sorted(results_dir.glob("summary_*.json"))
    if not summary_files:
        logger.error("No summary files in %s", results_dir)
        raise SystemExit(1)

    summaries: list[dict] = []
    for sf in summary_files:
        with sf.open() as f:
            summaries.append(json.load(f))

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "ERROR: matplotlib is required for plotting but is not installed.\n"
            "Install it with:  pip install matplotlib\n"
            "Or install the plot extra:  pip install 'topostream[plot]'"
        ) from exc

    # Group by (model, L)
    from collections import defaultdict

    grouped: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for s in summaries:
        grouped[(s["model"], s["L"])].append(s)

    _save_temperature_plot(
        plt,
        grouped,
        output_dir / "helicity_vs_T.png",
        ylabel="Υ(L,T)",
        title="Helicity modulus vs Temperature",
        y_fn=lambda d: d["upsilon"],
        vline=(0.893, "T_BKT ≈ 0.893"),
    )
    _save_temperature_plot(
        plt,
        grouped,
        output_dir / "vortex_density_vs_T.png",
        ylabel="ρ(T)",
        title="Vortex density vs Temperature",
        y_fn=lambda d: d["rho"],
    )
    _save_temperature_plot(
        plt,
        grouped,
        output_dir / "order_parameter_vs_T.png",
        ylabel="primary order parameter",
        title="Order parameter vs Temperature (model-aware)",
        y_fn=lambda d: d.get("primary_order_value", d.get("psi6_mag", 0)),
        label_fn=lambda model, L, data: (
            f"{model} L={L} ("
            f"{data[0].get('primary_order_name', 'psi6_mag') if data else 'psi6_mag'})"
        ),
    )
    _save_temperature_plot(
        plt,
        grouped,
        output_dir / "psi6_vs_T_diagnostic.png",
        ylabel="|ψ₆|(T)",
        title="|ψ₆| vs Temperature — DIAGNOSTIC (not primary for clock6)",
        y_fn=lambda d: d.get("psi6_mag", 0),
    )

    logger.info("plot: %d figures saved to %s", 4, output_dir)


def cmd_aggregate(args: argparse.Namespace) -> None:
    """Run multi-seed aggregation on an existing results directory."""
    from topostream.aggregate.confidence import aggregate_results_dir

    results_dir = Path(args.results_dir)
    if not results_dir.exists():
        logger.error("Results directory does not exist: %s", results_dir)
        raise SystemExit(1)

    match_tolerance = getattr(args, "match_tolerance", 1.0)
    agg_results = aggregate_results_dir(results_dir, match_tolerance=match_tolerance)

    if not agg_results:
        logger.warning("No conditions found to aggregate.")
        raise SystemExit(1)

    for key, summary in sorted(agg_results.items()):
        model, L, T = key
        logger.info(
            "  %s L=%d T=%.4f: stability=%.3f, %d consensus clusters, %d seeds",
            model,
            L,
            T,
            summary["global_detection_stability"],
            summary["n_consensus_clusters"],
            summary["N_seeds"],
        )

    logger.info("aggregate: %d condition groups processed.", len(agg_results))


# ===================================================================
# sweep_delta helpers
# ===================================================================


def _extract_sweep_state(tokens: list[dict], L: int) -> dict:
    """Extract summary state from tokens for sweep_delta computation."""
    n_v = sum(
        1 for t in tokens if t["token_type"] == "vortex" and t["vortex"]["charge"] == +1
    )
    n_a = sum(
        1 for t in tokens if t["token_type"] == "vortex" and t["vortex"]["charge"] == -1
    )
    n_pairs = sum(1 for t in tokens if t["token_type"] == "pair")
    total_defects = n_v + n_a
    rho = total_defects / (L * L) if L > 0 else 0.0
    f_paired = (2 * n_pairs) / total_defects if total_defects > 0 else 0.0
    return {
        "rho": rho,
        "f_paired": f_paired,
        "n_pairs": n_pairs,
        "n_free": total_defects - 2 * n_pairs,
    }


def _make_sweep_deltas(
    prev: dict,
    curr: dict,
    T_from: float,
    T_to: float,
    provenance: dict,
) -> list[dict]:
    """Generate sweep_delta tokens between consecutive temperature snapshots."""
    from topostream.io.schema_validate import validate_token

    delta_specs = [
        ("vortex_density_change", curr["rho"] - prev["rho"]),
        ("pairing_fraction_change", curr["f_paired"] - prev["f_paired"]),
        ("pair_count_change", curr["n_pairs"] - prev["n_pairs"]),
        ("free_vortex_count_change", curr["n_free"] - prev["n_free"]),
    ]

    deltas: list[dict] = []
    for delta_type, delta_value in delta_specs:
        tok = {
            "schema_version": "1.1.0",
            "token_type": "sweep_delta",
            "provenance": provenance,
            "sweep_delta": {
                "delta_type": delta_type,
                "T_from": T_from,
                "T_to": T_to,
                "delta_value": float(delta_value),
            },
        }
        validate_token(tok)
        deltas.append(tok)
    return deltas


# ===================================================================
# Argument parser
# ===================================================================


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="topostream",
        description="TopoStream: topological defect analysis pipeline.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # reproduce
    p_rep = sub.add_parser("reproduce", help="Full reproduce run")
    p_rep.add_argument("--config", required=True, help="Path to YAML config")
    p_rep.add_argument(
        "--workers",
        type=_positive_int,
        default=None,
        help=(
            "Number of worker processes for parallel sweeps (>= 1). "
            "Overrides 'workers' in YAML config; defaults to CPU count."
        ),
    )

    # sweep
    p_sw = sub.add_parser("sweep", help="Single temperature sweep")
    p_sw.add_argument("--model", default="XY", choices=["XY", "clock6"])
    p_sw.add_argument("--L", type=int, required=True)
    p_sw.add_argument("--T", type=float, required=True)
    p_sw.add_argument("--seed", type=int, default=42)
    p_sw.add_argument("--N-equil", type=int, default=10000)
    p_sw.add_argument("--N-meas", type=int, default=50000)
    p_sw.add_argument("--N-thin", type=int, default=50)

    # validate
    p_val = sub.add_parser("validate", help="Validate output tokens")
    p_val.add_argument(
        "--results-dir", required=True, help="Directory containing .jsonl token files"
    )

    # plot
    p_plt = sub.add_parser("plot", help="Generate metric plots")
    p_plt.add_argument("--results-dir", required=True)
    p_plt.add_argument("--output", required=True, help="Output figures directory")

    # aggregate
    p_agg = sub.add_parser("aggregate", help="Run multi-seed aggregation")
    p_agg.add_argument(
        "--results-dir",
        required=True,
        help="Directory containing per-seed .jsonl token files",
    )
    p_agg.add_argument(
        "--match-tolerance",
        type=float,
        default=1.0,
        help="Match tolerance in plaquette units (default: 1.0)",
    )

    return parser


# ===================================================================
# Main
# ===================================================================


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )

    parser = _build_parser()
    args = parser.parse_args()

    dispatch = {
        "reproduce": cmd_reproduce,
        "sweep": cmd_sweep,
        "validate": cmd_validate,
        "plot": cmd_plot,
        "aggregate": cmd_aggregate,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
