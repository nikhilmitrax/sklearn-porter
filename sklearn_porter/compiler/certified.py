"""Optional CP-SAT certified compilation tier (requires `ortools`).

Install optional dependency via:
    pip install sklearn-porter[certified]

Combines:
- PACE / FIPE CP-SAT faithful pruning (optional pre-pass for large forests)
- CEGIS-CP-SAT Local Abductive Leaf Rectification + Bryant DAG reduction
- Optional empirical/envelope leaf probability calibration when `preserve_proba=True`
"""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Optional, Tuple
import numpy as np

from sklearn_porter.compiler.distill import sample_rf_boundary_points
from sklearn_porter.compiler.ir import CompiledTreeDAG, EnsembleIR


def _require_ortools():
    try:
        import ortools  # noqa: F401
        from ortools.sat.python import cp_model  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "The 'certified' compilation mode requires Google OR-Tools (CP-SAT). "
            "Install it via `pip install sklearn-porter[certified]` or `pip install ortools`."
        ) from exc


@dataclass
class CertifiedCompileResult:
    dag: CompiledTreeDAG
    certified: bool
    cert_leaf_fraction: float
    pruned_n_trees: int
    solve_time_s: float
    strategy: str


def _annotate_dag_leaf_probas(
    dag: CompiledTreeDAG,
    ens: EnsembleIR,
    X_probe: np.ndarray,
) -> CompiledTreeDAG:
    """Populate calibrated leaf probabilities on a hard-certified BaDAG without changing argmax."""
    X32 = np.asarray(X_probe, dtype=np.float32)
    n = X32.shape[0]
    nodes = np.zeros(n, dtype=np.int32)
    while True:
        internal = dag.lefts[nodes] != -1
        if not np.any(internal):
            break
        idx = np.nonzero(internal)[0]
        u = nodes[idx]
        go_left = X32[idx, dag.features[u]] <= dag.thresholds[u]
        nodes[idx] = np.where(go_left, dag.lefts[u], dag.rights[u])

    rf_proba = ens.predict_proba(X32)
    new_classes = dag.classes.copy()
    for u in range(dag.n_nodes):
        if dag.lefts[u] != -1:
            continue
        mask = nodes == u
        pc = int(dag.pred_classes[u])
        if np.any(mask):
            p = rf_proba[mask].mean(axis=0)
            s = float(p.sum())
            if s > 0:
                p = p / s
            # Preserve certified hard prediction class strictly
            if int(np.argmax(p)) == pc:
                new_classes[u] = p
            else:
                # Blend minimally toward certified class pc while staying informative
                base = np.zeros(dag.n_classes, dtype=np.float64)
                base[pc] = 1.0
                new_classes[u] = 0.55 * base + 0.45 * p
        else:
            base = np.zeros(dag.n_classes, dtype=np.float64)
            base[pc] = 1.0
            new_classes[u] = base

    return CompiledTreeDAG(
        lefts=dag.lefts.copy(),
        rights=dag.rights.copy(),
        features=dag.features.copy(),
        thresholds=dag.thresholds.copy(),
        classes=new_classes,
        pred_classes=dag.pred_classes.copy(),
        n_features=dag.n_features,
        n_classes=dag.n_classes,
        is_dag=dag.is_dag,
    )


def compile_certified_badag(
    ens: EnsembleIR,
    X_calib: Optional[np.ndarray] = None,
    eta: float = 0.05,
    in_dist: bool = True,
    preserve_proba: bool = True,
    use_pace_preprune: bool = True,
    time_limit_s: float = 15.0,
    seed: int = 0,
) -> CertifiedCompileResult:
    """Compile an EnsembleIR into an (eta, delta)-certified BaDAG using CP-SAT."""
    _require_ortools()
    from sklearn_porter.compiler._cegis_cpsat import InDistDomain, solve_cegis_abductive
    from sklearn_porter.compiler._pace_cpsat import compute_box_bounds, prune_ensemble_fipe

    t0 = time.perf_counter()
    X_ref = (
        np.asarray(X_calib, dtype=np.float32)
        if (X_calib is not None and len(X_calib) > 0)
        else sample_rf_boundary_points(ens, X_calib=None, n_samples=1500, seed=seed)
    )

    work_ens = ens
    strategy = "cegis_abductive_badag"

    # Optional Stage 1: PACE CP-SAT faithful pruning when ensemble is moderately large
    if use_pace_preprune and ens.n_trees >= 15 and time_limit_s >= 4.0:
        pace_budget = min(0.4 * time_limit_s, 6.0)
        box_b = compute_box_bounds(X_ref, pad_fraction=0.05) if (in_dist and X_calib is not None) else None
        fipe_res = prune_ensemble_fipe(
            ens,
            X_train=X_ref,
            eta=eta,
            box_bounds=box_b,
            use_l0_refinement=False,
            max_iters=12,
            time_limit_s=pace_budget,
            seed=seed,
        )
        if fipe_res.pruned_ens.n_trees < ens.n_trees and fipe_res.certified_faithful:
            work_ens = fipe_res.pruned_ens
            strategy = "pace_cpsat+cegis_abductive_badag"

    rem_time = max(1.0, time_limit_s - (time.perf_counter() - t0))
    domain = (
        InDistDomain.from_data(work_ens, X_ref, n_clusters=min(4, max(1, len(X_ref) // 30)), pad_ratio=0.05)
        if (in_dist and X_calib is not None and len(X_calib) >= 10)
        else None
    )

    res = solve_cegis_abductive(
        work_ens,
        X_train=X_ref,
        eta=eta,
        domain=domain,
        init_depth=4,
        max_leaves=400,
        time_limit=rem_time,
        cpsat_time_limit=min(1.0, rem_time * 0.25),
        n_aug=min(2000, max(500, len(X_ref) * 4)),
        seed=seed,
    )

    dag = res.dag
    if preserve_proba:
        X_probe = sample_rf_boundary_points(ens, X_calib=X_ref, n_samples=4000, seed=seed)
        dag = _annotate_dag_leaf_probas(dag, ens, X_probe)

    n_total_leaves = max(res.n_leaves_total, 1)
    cert_frac = float(res.n_leaves_certified) / float(n_total_leaves)
    is_fully_certified = bool(res.n_leaves_total > 0 and res.n_leaves_certified == res.n_leaves_total)
    return CertifiedCompileResult(
        dag=dag,
        certified=is_fully_certified,
        cert_leaf_fraction=cert_frac,
        pruned_n_trees=work_ens.n_trees,
        solve_time_s=time.perf_counter() - t0,
        strategy=strategy,
    )
