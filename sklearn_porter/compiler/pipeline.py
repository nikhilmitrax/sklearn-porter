"""Top-level 3-tier Born-Again Tree & BaDAG compiler orchestrator (`compile_ensemble`).

Modes:
- `exact`     : Canonical-State Exact DP + Interval-Bound Monotonicity Pruning + Bryant BaDAG
                (supports `epl`, `leaves`, `depth`, `pareto`, and ε-faithful `predict_proba`).
- `certified` : Optional OR-Tools CP-SAT PACE pruning + CEGIS Abductive Leaf Rectification
                over (η, δ)-faithful regions (`pip install sklearn-porter[certified]`).
- `auto`      : Adaptive 3-tier router automatically choosing:
                  Tier 1 -> Exact Canonical-State BaDAG (small grids)
                  Tier 2 -> Boundary-Distilled Single BaDAG (low/moderate intrinsic D)
                  Tier 3 -> Factored Convex K-BaDAG vs Uniform-Weight Pruned RF (high-D deep RFs)
"""

from __future__ import annotations

import time
from typing import Optional, Tuple, Union
import numpy as np

from sklearn_porter.compiler.distill import (
    compile_factored_convex_kdag,
    distill_single_badag,
    prune_rf_uniform_proba,
    sample_rf_boundary_points,
)
from sklearn_porter.compiler.exact_dp import solve_exact_dp
from sklearn_porter.compiler.ir import (
    CompilationReport,
    CompiledTreeDAG,
    EnsembleIR,
    FactoredEnsembleDAG,
)


VALID_COMPILE_MODES = ("exact", "certified", "auto")


def _evaluate_candidate(
    cand: Union[CompiledTreeDAG, FactoredEnsembleDAG],
    ens: EnsembleIR,
    X_eval: np.ndarray,
) -> Tuple[float, float, float]:
    """Return (hard_fidelity, proba_mae, expected_path_length) on X_eval."""
    y_rf = ens.predict(X_eval)
    p_rf = ens.predict_proba(X_eval)
    y_c = cand.predict(X_eval)
    p_c = cand.predict_proba(X_eval)
    fid = float(np.mean(y_c == y_rf))
    mae = float(np.mean(np.abs(p_c - p_rf)))
    epl = float(cand.expected_path_length(X_eval))
    return fid, mae, epl


def compile_ensemble(
    estimator,
    mode: str = "auto",
    X_calib: Optional[np.ndarray] = None,
    preserve_proba: bool = True,
    objective: str = "epl",
    proba_eps: float = 0.02,
    eta: float = 0.05,
    in_dist: bool = True,
    max_trees: int = 15,
    k_clusters: int = 3,
    min_fidelity: float = 0.985,
    time_limit_s: float = 15.0,
    random_state: int = 0,
) -> Tuple[Union[CompiledTreeDAG, FactoredEnsembleDAG], CompilationReport]:
    """Compile a fitted RandomForestClassifier or ExtraTreesClassifier into a compact BaDAG/K-BaDAG.

    Parameters
    ----------
    estimator : RandomForestClassifier or ExtraTreesClassifier
        Fitted scikit-learn tree ensemble classifier.
    mode : {'exact', 'certified', 'auto'}, default='auto'
        Compilation tier.
    X_calib : array-like of shape (n_samples, n_features), optional
        Calibration/training feature matrix used for EPL weighting, in-distribution bounds,
        and fidelity verification. When omitted, synthetic probes are inferred from the
        ensemble's own hyperplane grid.
    preserve_proba : bool, default=True
        Preserve calibrated `predict_proba` outputs by default (via ε-envelope BaDAG,
        simplex-leaf Factored K-BaDAG, or uniform-weight probability-matching pruning).
        Set False for maximum hard-label-only compression.
    objective : {'epl', 'leaves', 'depth', 'pareto'}, default='epl'
        Optimization objective for `exact` mode (`epl` falls back to `leaves` if `X_calib` is None).
    proba_eps : float, default=0.02
        Maximum L_infinity probability approximation tolerance when `preserve_proba=True`
        in `exact` mode (and soft-cluster envelope tolerance in `auto` Tier 3).
    eta : float, default=0.05
        Confidence margin for `certified` mode (PACE / CEGIS Don't-Care region).
    in_dist : bool, default=True
        Restrict `certified` mode to in-distribution domain around `X_calib`.
    max_trees : int, default=15
        Maximum number of uniform-weight trees for Tier 3 probability-matching RF pruning.
    k_clusters : int, default=3
        Number of Jaccard-clustered BaDAGs for Tier 3 Factored Convex K-BaDAG.
    min_fidelity : float, default=0.985
        Minimum calibration fidelity required for `auto` mode to select a single distilled BaDAG.
    time_limit_s : float, default=15.0
        Wall-clock compilation budget in seconds.
    random_state : int, default=0
        Random seed for deterministic probing/distillation.

    Returns
    -------
    compiled : CompiledTreeDAG or FactoredEnsembleDAG
        Compiled drop-in model artifact.
    report : CompilationReport
        Structured compression, faithfulness, and timing telemetry.
    """
    if mode not in VALID_COMPILE_MODES:
        raise ValueError(f"Invalid compile_mode={mode!r}. Expected one of {VALID_COMPILE_MODES}.")

    t0 = time.perf_counter()
    ens = EnsembleIR.from_sklearn_ensemble(estimator)
    X_ref = np.asarray(X_calib, dtype=np.float32) if (X_calib is not None and len(X_calib) > 0) else None
    X_eval = X_ref if X_ref is not None else sample_rf_boundary_points(ens, X_calib=None, n_samples=1500, seed=random_state)

    # ------------------------------------------------------------------
    # Mode 1: EXACT (Canonical-State DP + Interval-Bound Pruning + BaDAG)
    # ------------------------------------------------------------------
    if mode == "exact":
        obj_lower = objective.lower()
        if preserve_proba:
            dp_obj = "D_proba" if obj_lower == "depth" else "L_proba"
            dp_res = solve_exact_dp(
                ens,
                objective=dp_obj,
                proba_eps=proba_eps,
                use_canonical_key=True,
                use_interval_pruning=True,
                use_vote_interval_purity=True,
                time_limit_s=time_limit_s,
            )
            strategy = f"exact_dp_{dp_obj}(eps={proba_eps})"
        else:
            if obj_lower == "depth":
                dp_obj = "D"
            elif obj_lower == "pareto":
                dp_obj = "pareto"
            elif obj_lower == "epl" and X_ref is not None:
                dp_obj = "EPL"
            else:
                dp_obj = "L"
            dp_res = solve_exact_dp(
                ens,
                objective=dp_obj,
                X_weight=X_ref if dp_obj == "EPL" else None,
                use_canonical_key=True,
                use_interval_pruning=True,
                use_vote_interval_purity=True,
                time_limit_s=time_limit_s,
            )
            strategy = f"exact_dp_{dp_obj}"

        if dp_res.dag is not None and dp_res.is_optimal:
            dag = dp_res.dag
            fid, mae, epl = _evaluate_candidate(dag, ens, X_eval)
            return dag, CompilationReport(
                mode=mode,
                strategy=strategy,
                original_n_trees=ens.n_trees,
                original_total_nodes=ens.total_nodes,
                compiled_n_models=1,
                compiled_total_nodes=dag.n_nodes,
                compiled_tree_leaves=dag.n_tree_leaves,
                max_depth=dag.max_depth,
                expected_path_length=epl,
                certified=True,
                preserve_proba=preserve_proba,
                proba_eps=proba_eps if preserve_proba else None,
                fidelity_calib=fid,
                proba_mae_calib=mae,
                solve_time_s=time.perf_counter() - t0,
            )

        # Graceful timeout fallback: compile boundary-distilled BaDAG with certified=False
        dag = distill_single_badag(
            ens, X_calib=X_ref, max_depth=8, preserve_proba=preserve_proba, n_probe=8000, seed=random_state
        )
        fid, mae, epl = _evaluate_candidate(dag, ens, X_eval)
        return dag, CompilationReport(
            mode=mode,
            strategy=f"{strategy}_timeout_fallback_badag",
            original_n_trees=ens.n_trees,
            original_total_nodes=ens.total_nodes,
            compiled_n_models=1,
            compiled_total_nodes=dag.n_nodes,
            compiled_tree_leaves=dag.n_tree_leaves,
            max_depth=dag.max_depth,
            expected_path_length=epl,
            certified=False,
            preserve_proba=preserve_proba,
            proba_eps=proba_eps if preserve_proba else None,
            fidelity_calib=fid,
            proba_mae_calib=mae,
            solve_time_s=time.perf_counter() - t0,
        )

    # ------------------------------------------------------------------
    # Mode 2: CERTIFIED (Optional OR-Tools CP-SAT PACE + CEGIS Abductive)
    # ------------------------------------------------------------------
    if mode == "certified":
        from sklearn_porter.compiler.certified import compile_certified_badag

        cert_res = compile_certified_badag(
            ens,
            X_calib=X_ref,
            eta=eta,
            in_dist=in_dist,
            preserve_proba=preserve_proba,
            use_pace_preprune=True,
            time_limit_s=time_limit_s,
            seed=random_state,
        )
        dag = cert_res.dag
        fid, mae, epl = _evaluate_candidate(dag, ens, X_eval)
        return dag, CompilationReport(
            mode=mode,
            strategy=cert_res.strategy,
            original_n_trees=ens.n_trees,
            original_total_nodes=ens.total_nodes,
            compiled_n_models=1,
            compiled_total_nodes=dag.n_nodes,
            compiled_tree_leaves=dag.n_tree_leaves,
            max_depth=dag.max_depth,
            expected_path_length=epl,
            certified=cert_res.certified,
            preserve_proba=preserve_proba,
            proba_eps=None,
            fidelity_calib=fid,
            proba_mae_calib=mae,
            solve_time_s=time.perf_counter() - t0,
        )

    # ------------------------------------------------------------------
    # Mode 3: AUTO (3-Tier Adaptive Router)
    # ------------------------------------------------------------------
    # Tier 1: Small ensembles -> exact Canonical-State BaDAG
    if ens.n_trees <= 10 and ens.total_hyperplanes <= 24:
        exact_budget = min(time_limit_s * 0.4, 5.0)
        if preserve_proba:
            dp_res = solve_exact_dp(
                ens,
                objective="L_proba",
                proba_eps=proba_eps,
                use_canonical_key=True,
                use_interval_pruning=True,
                time_limit_s=exact_budget,
            )
            strat = f"auto_tier1_exact_L_proba(eps={proba_eps})"
        else:
            dp_obj = "EPL" if X_ref is not None else "L"
            dp_res = solve_exact_dp(
                ens,
                objective=dp_obj,
                X_weight=X_ref if dp_obj == "EPL" else None,
                use_canonical_key=True,
                use_interval_pruning=True,
                time_limit_s=exact_budget,
            )
            strat = f"auto_tier1_exact_{dp_obj}"

        if dp_res.dag is not None and dp_res.is_optimal:
            dag = dp_res.dag
            fid, mae, epl = _evaluate_candidate(dag, ens, X_eval)
            return dag, CompilationReport(
                mode=mode,
                strategy=strat,
                original_n_trees=ens.n_trees,
                original_total_nodes=ens.total_nodes,
                compiled_n_models=1,
                compiled_total_nodes=dag.n_nodes,
                compiled_tree_leaves=dag.n_tree_leaves,
                max_depth=dag.max_depth,
                expected_path_length=epl,
                certified=True,
                preserve_proba=preserve_proba,
                proba_eps=proba_eps if preserve_proba else None,
                fidelity_calib=fid,
                proba_mae_calib=mae,
                solve_time_s=time.perf_counter() - t0,
            )

    # Tier 2: Boundary-distilled Single BaDAG (unlocks all 6 languages & ~3-5ns latency!)
    single_dag = distill_single_badag(
        ens,
        X_calib=X_ref,
        max_depth=7,
        preserve_proba=preserve_proba,
        n_probe=8000,
        seed=random_state,
    )
    fid_s, mae_s, epl_s = _evaluate_candidate(single_dag, ens, X_eval)
    proba_ok = (not preserve_proba) or (mae_s <= max(proba_eps * 2.5, 0.05))
    if fid_s >= min_fidelity and proba_ok:
        return single_dag, CompilationReport(
            mode=mode,
            strategy="auto_tier2_single_badag",
            original_n_trees=ens.n_trees,
            original_total_nodes=ens.total_nodes,
            compiled_n_models=1,
            compiled_total_nodes=single_dag.n_nodes,
            compiled_tree_leaves=single_dag.n_tree_leaves,
            max_depth=single_dag.max_depth,
            expected_path_length=epl_s,
            certified=False,
            preserve_proba=preserve_proba,
            proba_eps=proba_eps if preserve_proba else None,
            fidelity_calib=fid_s,
            proba_mae_calib=mae_s,
            solve_time_s=time.perf_counter() - t0,
        )

    # Tier 3: High-D / Complex RF -> compare Factored Convex K-BaDAG vs Uniform-Weight Pruned RF
    rem_budget = max(1.0, time_limit_s - (time.perf_counter() - t0))
    candidates = [
        ("auto_tier2_single_badag", single_dag, fid_s, mae_s, epl_s),
    ]

    if ens.n_trees > k_clusters:
        kdag = compile_factored_convex_kdag(
            ens,
            k_clusters=k_clusters,
            proba_eps=max(proba_eps, 0.03),
            X_calib=X_ref,
            max_nodes_per_dag=140,
            n_probe=5000,
            time_limit_s=rem_budget * 0.6,
            seed=random_state,
        )
        fid_k, mae_k, epl_k = _evaluate_candidate(kdag, ens, X_eval)
        candidates.append((f"auto_tier3_factored_{kdag.n_models}badag", kdag, fid_k, mae_k, epl_k))

    if ens.n_trees > max_trees:
        pruned_rf = prune_rf_uniform_proba(
            ens,
            X_calib=X_ref,
            max_trees=max_trees,
            n_probe=4000,
            seed=random_state,
        )
        fid_p, mae_p, epl_p = _evaluate_candidate(pruned_rf, ens, X_eval)
        candidates.append((f"auto_tier3_uniform_pruned_{pruned_rf.n_models}trees", pruned_rf, fid_p, mae_p, epl_p))

    # Select candidate maximizing fidelity & probability accuracy, breaking ties by compactness
    def _score(item):
        _, cand, fid, mae, _ = item
        nodes = cand.n_nodes if isinstance(cand, CompiledTreeDAG) else cand.total_nodes
        proba_pen = 0.4 * mae if preserve_proba else 0.0
        size_pen = 0.00001 * nodes
        return fid - proba_pen - size_pen

    best_strat, best_model, best_fid, best_mae, best_epl = max(candidates, key=_score)
    if isinstance(best_model, CompiledTreeDAG):
        n_models, n_nodes, n_leaves, max_d = 1, best_model.n_nodes, best_model.n_tree_leaves, best_model.max_depth
    else:
        n_models, n_nodes, n_leaves, max_d = (
            best_model.n_models,
            best_model.total_nodes,
            best_model.total_tree_leaves,
            best_model.max_depth,
        )

    return best_model, CompilationReport(
        mode=mode,
        strategy=best_strat,
        original_n_trees=ens.n_trees,
        original_total_nodes=ens.total_nodes,
        compiled_n_models=n_models,
        compiled_total_nodes=n_nodes,
        compiled_tree_leaves=n_leaves,
        max_depth=max_d,
        expected_path_length=best_epl,
        certified=False,
        preserve_proba=preserve_proba,
        proba_eps=proba_eps if preserve_proba else None,
        fidelity_calib=best_fid,
        proba_mae_calib=best_mae,
        solve_time_s=time.perf_counter() - t0,
    )
