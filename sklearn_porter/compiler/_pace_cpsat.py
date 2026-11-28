"""FIPE / PACE Faithful Ensemble Pruning (CP-SAT Separation Oracle) + Factored K-BaDAG Compilation.

Implements:
- Part A: `find_separating_sample_cpsat` — Exact OR-Tools CP-SAT separation oracle over the
  discrete hyperplane grid (with optional confidence margin `eta` and bounding box `box_bounds`).
- Part B: `prune_ensemble_fipe` — FIPE / PACE iterative cutting-plane pruner combining fast L1 LP
  (HiGHS), optional L0 cardinality refinement (HiGHS MILP), and exact CP-SAT certification.
- Part C: `compile_factored_kdag` — Feature/threshold Jaccard-clustered K-BaDAG factorization
  using a canonical-key memoized top-down Born-Again Decision DAG compiler with Bryant reduction.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from ortools.sat.python import cp_model
from scipy.optimize import Bounds, LinearConstraint, linprog, milp

from sklearn_porter.compiler.ir import BoxRestriction, CompiledTreeDAG, DAGNode, EPS, EnsembleIR, FactoredEnsembleDAG, TreeIR


# =============================================================================
# Helper utilities
# =============================================================================

def compute_box_bounds(
    X: np.ndarray,
    quantile: float = 0.0,
    pad_fraction: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-feature axis-aligned bounding box from reference data X."""
    X = np.asarray(X, dtype=np.float64)
    if quantile <= 0.0:
        lo = np.min(X, axis=0)
        hi = np.max(X, axis=0)
    else:
        lo = np.quantile(X, quantile, axis=0)
        hi = np.quantile(X, 1.0 - quantile, axis=0)
    if pad_fraction > 0.0:
        span = np.maximum(hi - lo, 1e-6)
        lo = lo - pad_fraction * span
        hi = hi + pad_fraction * span
    return lo.astype(np.float64), hi.astype(np.float64)


def _box_to_bucket_bounds(
    thresholds: List[np.ndarray],
    box_bounds: Optional[Tuple[np.ndarray, np.ndarray]],
) -> Tuple[List[int], List[int]]:
    """Map continuous box_bounds (x_lo, x_hi) to discrete grid bucket bounds [lo_j, hi_j]."""
    n_features = len(thresholds)
    lo_b = [0] * n_features
    hi_b = [int(len(h)) for h in thresholds]
    if box_bounds is not None:
        x_lo, x_hi = box_bounds
        for j in range(n_features):
            h = thresholds[j]
            if len(h) == 0:
                lo_b[j] = 0
                hi_b[j] = 0
            else:
                lo_b[j] = int(np.searchsorted(h, float(x_lo[j]), side="left"))
                hi_b[j] = int(np.searchsorted(h, float(x_hi[j]), side="left"))
                if hi_b[j] < lo_b[j]:
                    hi_b[j] = lo_b[j]
    return lo_b, hi_b


def _cell_to_feature_vector(
    ens: EnsembleIR,
    cell: Sequence[int],
    box_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    prefer_float32: bool = True,
) -> np.ndarray:
    """Convert discrete grid cell indices to a representative feature vector.

    When `box_bounds` is provided, picks a representative inside the intersection
    of the grid cell and `[x_lo, x_hi]`. Prefers float32 if float32 preserves the
    exact grid cell (matching sklearn & C float32 inputs); falls back to float64
    only if two adjacent thresholds are closer than float32 resolution.
    """
    n_features = ens.n_features
    x64 = np.empty(n_features, dtype=np.float64)
    for j in range(n_features):
        h = ens.thresholds[j]
        k = int(cell[j])
        if len(h) == 0:
            if box_bounds is not None:
                x64[j] = 0.5 * (float(box_bounds[0][j]) + float(box_bounds[1][j]))
            else:
                x64[j] = 0.0
            continue

        val = float(ens.cell_reps[j][k])
        if box_bounds is not None:
            bx_lo = float(box_bounds[0][j])
            bx_hi = float(box_bounds[1][j])
            if not (bx_lo <= val <= bx_hi):
                # Interval of cell k is (left_open, right_closed]
                left_open = float(h[k - 1]) if k > 0 else -np.inf
                right_closed = float(h[k]) if k < len(h) else np.inf
                eff_lo = max(left_open, bx_lo)
                eff_hi = min(right_closed, bx_hi)
                if eff_hi >= eff_lo:
                    if np.isfinite(eff_lo) and np.isfinite(eff_hi):
                        if eff_hi > left_open:
                            # If eff_lo == left_open, bias strictly above left_open
                            val = 0.5 * (eff_lo + eff_hi)
                            if val <= left_open:
                                val = eff_hi
                        else:
                            val = eff_hi
                    elif np.isfinite(eff_hi):
                        val = eff_hi
                    elif np.isfinite(eff_lo):
                        val = eff_lo + 1.0
        x64[j] = val

    if prefer_float32:
        x32 = x64.astype(np.float32)
        # Verify float32 lands in the exact same grid cell
        c32 = ens.points_to_cells(x32.reshape(1, -1))[0]
        if np.array_equal(c32, np.asarray(cell, dtype=np.int32)):
            return x32
        # Try nudging only mismatched coordinates in float32
        x32_adj = x32.copy()
        fixed_all = True
        for j in range(n_features):
            if c32[j] == cell[j]:
                continue
            h = ens.thresholds[j]
            k = int(cell[j])
            lo_t = float(h[k - 1]) if k > 0 else -np.inf
            hi_t = float(h[k]) if k < len(h) else np.inf
            cand = np.float32(x64[j])
            # Try nextafter up/down
            for step_cand in (
                cand,
                np.nextafter(cand, np.float32(np.inf)),
                np.nextafter(cand, np.float32(-np.inf)),
            ):
                fv = float(step_cand)
                if fv > lo_t and fv <= hi_t:
                    x32_adj[j] = step_cand
                    break
            else:
                fixed_all = False
                break
        if fixed_all:
            c32_adj = ens.points_to_cells(x32_adj.reshape(1, -1))[0]
            if np.array_equal(c32_adj, np.asarray(cell, dtype=np.int32)):
                return x32_adj
    return x64


def _build_merged_ensemble(ens_orig: EnsembleIR, ens_cand: EnsembleIR) -> Tuple[EnsembleIR, np.ndarray, np.ndarray]:
    """Merge two distinct EnsembleIRs onto a shared hyperplane grid with weight vectors."""
    assert ens_orig.n_features == ens_cand.n_features
    assert ens_orig.n_classes == ens_cand.n_classes
    n_features = ens_orig.n_features
    n_classes = ens_orig.n_classes

    raw_thresh: List[set] = [set() for _ in range(n_features)]
    for ens in (ens_orig, ens_cand):
        for j in range(n_features):
            for v in ens.thresholds[j]:
                raw_thresh[j].add(float(v))
    thresholds = [np.array(sorted(s), dtype=np.float64) for s in raw_thresh]
    thresh_maps = [{float(val): i for i, val in enumerate(h)} for h in thresholds]

    merged_trees: List[TreeIR] = []
    w_orig_list: List[float] = []
    w_cand_list: List[float] = []

    def _remap(t: TreeIR) -> TreeIR:
        tidx = np.full(t.n_nodes, -1, dtype=np.int32)
        for u in range(t.n_nodes):
            if t.children_left[u] != -1:
                tidx[u] = thresh_maps[int(t.feature[u])][float(t.threshold[u])]
        return TreeIR(
            children_left=t.children_left.copy(),
            children_right=t.children_right.copy(),
            feature=t.feature.copy(),
            threshold=t.threshold.copy(),
            thresh_idx=tidx,
            values=t.values.copy(),
            weight=float(t.weight),
        )

    for t, w in zip(ens_orig.trees, ens_orig.weights):
        merged_trees.append(_remap(t))
        w_orig_list.append(float(w))
        w_cand_list.append(0.0)
    for t, w in zip(ens_cand.trees, ens_cand.weights):
        merged_trees.append(_remap(t))
        w_orig_list.append(0.0)
        w_cand_list.append(float(w))

    merged_ens = EnsembleIR(
        trees=merged_trees,
        n_features=n_features,
        n_classes=n_classes,
        thresholds=thresholds,
        weights=np.ones(len(merged_trees), dtype=np.float64),
    )
    return merged_ens, np.array(w_orig_list, dtype=np.float64), np.array(w_cand_list, dtype=np.float64)


def _eval_weighted_proba(ens: EnsembleIR, weights: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Evaluate weighted soft probability predictions on X using explicit weight vector."""
    X = np.asarray(X, dtype=np.float64)
    out = np.zeros((X.shape[0], ens.n_classes), dtype=np.float64)
    for t, w in zip(ens.trees, weights):
        if w != 0.0:
            out += float(w) * t.predict_proba_batch(X)
    return out


# =============================================================================
# Part A: CP-SAT Exact Separation Oracle
# =============================================================================

@dataclass
class _PrunedTreeNode:
    """Lightweight box-pruned tree node for CP-SAT encoding."""
    is_leaf: bool
    leaf_val: Optional[np.ndarray] = None
    feat: int = -1
    tidx: int = -1
    left: Optional["_PrunedTreeNode"] = None
    right: Optional["_PrunedTreeNode"] = None


def _prune_tree_to_box(
    tree: TreeIR,
    lo_b: List[int],
    hi_b: List[int],
) -> _PrunedTreeNode:
    """Prune unreachable branches of `tree` within discrete box `[lo_b, hi_b]`."""
    cl = tree.children_left
    cr = tree.children_right
    feat = tree.feature
    tidx = tree.thresh_idx
    vals = tree.values

    # Track tightened per-feature bounds along recursion
    cur_lo = list(lo_b)
    cur_hi = list(hi_b)

    def _walk(u: int) -> _PrunedTreeNode:
        if cl[u] == -1:
            return _PrunedTreeNode(is_leaf=True, leaf_val=vals[u])
        f = int(feat[u])
        ti = int(tidx[u])
        if cur_hi[f] <= ti:
            return _walk(int(cl[u]))
        if cur_lo[f] > ti:
            return _walk(int(cr[u]))

        old_hi = cur_hi[f]
        cur_hi[f] = ti
        lnode = _walk(int(cl[u]))
        cur_hi[f] = old_hi

        old_lo = cur_lo[f]
        cur_lo[f] = ti + 1
        rnode = _walk(int(cr[u]))
        cur_lo[f] = old_lo

        # Collapse identical leaf siblings
        if lnode.is_leaf and rnode.is_leaf and np.allclose(lnode.leaf_val, rnode.leaf_val, atol=1e-12):
            return lnode
        return _PrunedTreeNode(is_leaf=False, feat=f, tidx=ti, left=lnode, right=rnode)

    return _walk(0)


def _collect_active_thresholds(node: _PrunedTreeNode, out: List[set]) -> None:
    if node.is_leaf:
        return
    out[node.feat].add(node.tidx)
    _collect_active_thresholds(node.left, out)
    _collect_active_thresholds(node.right, out)


def find_separating_sample_cpsat(
    ens_orig: EnsembleIR,
    w_cand: Optional[np.ndarray] = None,
    ens_cand: Optional[EnsembleIR] = None,
    w_orig: Optional[np.ndarray] = None,
    eta: float = 0.0,
    box_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    time_limit_s: float = 10.0,
    num_workers: int = 2,
    max_counterexamples: int = 1,
    scale: int = 1_000_000,
    return_status: bool = False,
):
    """Exact CP-SAT separation oracle checking faithfulness of candidate ensemble to original.

    Searches the discrete hyperplane grid (optionally restricted to `box_bounds`) for a point `x`
    such that `orig` predicts class `y0` with confidence margin `> eta` while `cand` predicts
    some `y1 != y0`.

    Returns:
      - If `return_status=False` (default): `np.ndarray` of shape `(m, n_features)` containing
        verified counterexample(s), or `None` if UNSAT (certified 100% faithful) / no counterexample.
      - If `return_status=True`: `(samples_or_None, status)` where `status` is one of
        `"SAT"`, `"UNSAT"`, or `"TIMEOUT"`.
    """
    t_start = time.perf_counter()

    if ens_cand is not None:
        ens, wo, wc = _build_merged_ensemble(ens_orig, ens_cand)
        if w_orig is not None:
            wo[: ens_orig.n_trees] = np.asarray(w_orig, dtype=np.float64)
        if w_cand is not None:
            wc[ens_orig.n_trees :] = np.asarray(w_cand, dtype=np.float64)
    else:
        ens = ens_orig
        wo = ens.weights.copy() if w_orig is None else np.asarray(w_orig, dtype=np.float64).copy()
        if w_cand is None:
            raise ValueError("Must provide either w_cand or ens_cand.")
        wc = np.asarray(w_cand, dtype=np.float64).copy()

    # Normalize weights to sum to 1 for uniform integer scaling & margin interpretation
    wo_sum = float(np.sum(wo))
    wc_sum = float(np.sum(wc))
    if wo_sum <= 0.0 or wc_sum <= 0.0:
        raise ValueError("Ensemble weights must have positive sum.")
    wo = wo / wo_sum
    wc = wc / wc_sum

    n_features = ens.n_features
    K = ens.n_classes
    lo_b, hi_b = _box_to_bucket_bounds(ens.thresholds, box_bounds)

    # Prune all active trees to box_bounds once
    active_tree_indices: List[int] = []
    pruned_roots: List[_PrunedTreeNode] = []
    const_orig = np.zeros(K, dtype=np.float64)
    const_cand = np.zeros(K, dtype=np.float64)
    active_thresh_sets: List[set] = [set() for _ in range(n_features)]

    for t_idx in range(ens.n_trees):
        if wo[t_idx] == 0.0 and wc[t_idx] == 0.0:
            continue
        pnode = _prune_tree_to_box(ens.trees[t_idx], lo_b, hi_b)
        if pnode.is_leaf:
            const_orig += wo[t_idx] * pnode.leaf_val
            const_cand += wc[t_idx] * pnode.leaf_val
        else:
            active_tree_indices.append(t_idx)
            pruned_roots.append(pnode)
            _collect_active_thresholds(pnode, active_thresh_sets)

    # Trivial case: all trees resolved to constants inside box
    if not active_tree_indices:
        y0 = int(np.argmax(const_orig))
        y1 = int(np.argmax(const_cand))
        others = [const_orig[c] for c in range(K) if c != y0]
        margin = float(const_orig[y0] - max(others)) if others else 1.0
        disagrees = (y0 != y1) and (margin > eta if eta > 0.0 else True)
        if disagrees:
            x = _cell_to_feature_vector(ens, lo_b, box_bounds=box_bounds)
            res = x.reshape(1, -1)
            return (res, "SAT") if return_status else res
        return (None, "UNSAT") if return_status else None

    active_thresh_lists: List[List[int]] = [sorted(s) for s in active_thresh_sets]
    eta_int = int(round(eta * scale))

    found_samples: List[np.ndarray] = []
    seen_cells: set = set()
    any_timeout = False

    # Check each target class y0 predicted by orig (with margin > eta) while cand != y0
    for y0 in range(K):
        elapsed = time.perf_counter() - t_start
        remaining = time_limit_s - elapsed
        if remaining <= 0.02:
            any_timeout = True
            break
        if len(found_samples) >= max_counterexamples:
            break

        # Build CP-SAT model for class y0
        model = cp_model.CpModel()

        # Feature order-encoding booleans p[j][ti] <=> (b_j <= ti)
        # Monotonicity: p[j][ti_k] => p[j][ti_{k+1}]
        p_vars: List[Dict[int, cp_model.IntVar]] = [{} for _ in range(n_features)]
        for j in range(n_features):
            tis = active_thresh_lists[j]
            if not tis:
                continue
            prev_var = None
            for ti in tis:
                v = model.NewBoolVar(f"p_{j}_{ti}")
                p_vars[j][ti] = v
                if prev_var is not None:
                    model.AddImplication(prev_var, v)
                prev_var = v

        # Tree flow + leaf indicators z_{t, l}
        # Accumulate integer score difference expressions:
        #   orig_diff[c] = S_orig[y0] - S_orig[c]   for c != y0
        #   cand_diff[c] = S_cand[c]  - S_cand[y0]  for c != y0
        orig_diff_terms: Dict[int, List] = {c: [] for c in range(K) if c != y0}
        cand_diff_terms: Dict[int, List] = {c: [] for c in range(K) if c != y0}
        orig_const_diff = {
            c: int(round((const_orig[y0] - const_orig[c]) * scale))
            for c in range(K) if c != y0
        }
        cand_const_diff = {
            c: int(round((const_cand[c] - const_cand[y0]) * scale))
            for c in range(K) if c != y0
        }

        leaf_counter = 0
        for local_i, (t_idx, root) in enumerate(zip(active_tree_indices, pruned_roots)):
            wt_o = wo[t_idx]
            wt_c = wc[t_idx]
            tree_leaves: List[Tuple[cp_model.IntVar, np.ndarray]] = []

            def _encode_tree(node: _PrunedTreeNode, parent_var) -> None:
                nonlocal leaf_counter
                if node.is_leaf:
                    # parent_var is the leaf indicator z_{t, l}
                    tree_leaves.append((parent_var, node.leaf_val))
                    return
                p_lit = p_vars[node.feat][node.tidx]
                if parent_var is None:
                    # Root split: left == p_lit, right == ~p_lit (zero extra vars!)
                    l_var = p_lit
                    r_var = p_lit.Not()
                else:
                    leaf_counter += 1
                    l_var = model.NewBoolVar(f"y_{local_i}_{leaf_counter}_L")
                    r_var = model.NewBoolVar(f"y_{local_i}_{leaf_counter}_R")
                    model.Add(l_var + r_var == parent_var)
                    model.AddImplication(l_var, p_lit)
                    model.AddImplication(r_var, p_lit.Not())
                _encode_tree(node.left, l_var)
                _encode_tree(node.right, r_var)

            _encode_tree(root, None)

            # Accumulate weighted leaf contributions
            for z_var, lval in tree_leaves:
                v_y0 = float(lval[y0])
                for c in range(K):
                    if c == y0:
                        continue
                    v_c = float(lval[c])
                    if wt_o != 0.0:
                        coeff_o = int(round(wt_o * (v_y0 - v_c) * scale))
                        if coeff_o != 0:
                            orig_diff_terms[c].append(coeff_o * z_var)
                    if wt_c != 0.0:
                        coeff_c = int(round(wt_c * (v_c - v_y0) * scale))
                        if coeff_c != 0:
                            cand_diff_terms[c].append(coeff_c * z_var)

        # Constraint 1: orig predicts y0 (with confidence margin > eta if eta > 0)
        for c in range(K):
            if c == y0:
                continue
            expr_o = orig_const_diff[c] + sum(orig_diff_terms[c])
            if eta > 0.0:
                model.Add(expr_o >= eta_int + 1)
            else:
                if c < y0:
                    model.Add(expr_o >= 1)   # strictly beats smaller index
                else:
                    model.Add(expr_o >= 0)   # ties broken in favor of smaller index y0

        # Constraint 2: cand does NOT predict y0 (exists y1 != y0 beating y0 in cand)
        other_classes = [c for c in range(K) if c != y0]
        if len(other_classes) == 1:
            y1 = other_classes[0]
            expr_c = cand_const_diff[y1] + sum(cand_diff_terms[y1])
            if y1 < y0:
                model.Add(expr_c >= 0)
            else:
                model.Add(expr_c >= 1)
        else:
            beat_vars = []
            for y1 in other_classes:
                bv = model.NewBoolVar(f"beat_{y1}")
                beat_vars.append(bv)
                expr_c = cand_const_diff[y1] + sum(cand_diff_terms[y1])
                if y1 < y0:
                    model.Add(expr_c >= 0).OnlyEnforceIf(bv)
                else:
                    model.Add(expr_c >= 1).OnlyEnforceIf(bv)
            model.AddBoolOr(beat_vars)

        solver = cp_model.CpSolver()
        # Allocate fair share of remaining time across remaining classes
        classes_left = K - y0
        per_class_limit = max(0.05, remaining / classes_left)
        # If we already have some budget, let each class use up to remaining (bounded if multiple classes)
        solver.parameters.max_time_in_seconds = min(remaining, max(per_class_limit, remaining * 0.7))
        solver.parameters.num_search_workers = int(num_workers)
        solver.parameters.cp_model_presolve = True

        status = solver.Solve(model)

        if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            # Reconstruct exact discrete cell b_j from active order-encoding booleans
            cell = [0] * n_features
            for j in range(n_features):
                tis = active_thresh_lists[j]
                if not tis:
                    cell[j] = lo_b[j]
                else:
                    last_false_ti = -1
                    for ti in tis:
                        if solver.Value(p_vars[j][ti]) == 0:
                            last_false_ti = ti
                    if last_false_ti == -1:
                        cell[j] = lo_b[j]
                    else:
                        cell[j] = last_false_ti + 1

            cell_key = tuple(cell)
            if cell_key not in seen_cells:
                x_vec = _cell_to_feature_vector(ens, cell, box_bounds=box_bounds, prefer_float32=True)
                # Exact float64 verification
                x_row = np.asarray(x_vec, dtype=np.float64).reshape(1, -1)
                po = _eval_weighted_proba(ens, wo, x_row)[0]
                pc = _eval_weighted_proba(ens, wc, x_row)[0]
                po_pred = int(np.argmax(po))
                pc_pred = int(np.argmax(pc))
                others_o = [po[c] for c in range(K) if c != po_pred]
                orig_margin = float(po[po_pred] - max(others_o)) if others_o else 1.0

                valid_orig = (orig_margin > eta - 1e-9) if eta > 0.0 else True
                if valid_orig and po_pred != pc_pred:
                    seen_cells.add(cell_key)
                    found_samples.append(x_vec)
                else:
                    # Rounding artifact right on boundary; fall back to float64 rep check
                    x64 = _cell_to_feature_vector(ens, cell, box_bounds=box_bounds, prefer_float32=False)
                    po2 = _eval_weighted_proba(ens, wo, x64.reshape(1, -1))[0]
                    pc2 = _eval_weighted_proba(ens, wc, x64.reshape(1, -1))[0]
                    po2_pred = int(np.argmax(po2))
                    pc2_pred = int(np.argmax(pc2))
                    others_o2 = [po2[c] for c in range(K) if c != po2_pred]
                    orig_margin2 = float(po2[po2_pred] - max(others_o2)) if others_o2 else 1.0
                    valid_orig2 = (orig_margin2 > eta - 1e-9) if eta > 0.0 else True
                    if valid_orig2 and po2_pred != pc2_pred:
                        seen_cells.add(cell_key)
                        found_samples.append(x64)
        elif status == cp_model.INFEASIBLE:
            continue
        else:
            any_timeout = True

    if found_samples:
        # Stack cleanly (float32 if all float32, else float64)
        all_f32 = all(s.dtype == np.float32 for s in found_samples)
        arr = np.vstack(found_samples).astype(np.float32 if all_f32 else np.float64)
        return (arr, "SAT") if return_status else arr

    if any_timeout:
        return (None, "TIMEOUT") if return_status else None

    return (None, "UNSAT") if return_status else None


# =============================================================================
# Part B: FIPE / PACE Iterative Cutting-Plane Pruner
# =============================================================================

@dataclass
class FipeResult:
    """Structured result of FIPE / PACE faithful ensemble pruning."""
    pruned_ens: EnsembleIR
    weights: np.ndarray               # shape (T_orig,) normalized weights over original trees
    selected_indices: List[int]
    n_trees_orig: int
    n_trees_pruned: int
    certified_faithful: bool
    status: str                       # "CERTIFIED", "TIMEOUT", "MAX_ITERS"
    iterations: int
    n_witnesses_final: int
    n_counterexamples_added: int
    elapsed_s: float
    eta: float
    used_box_bounds: bool


def _compute_tree_probas(ens: EnsembleIR, X: np.ndarray) -> np.ndarray:
    """Return tensor of shape (N, T, K) with per-tree leaf probabilities on X."""
    X = np.asarray(X, dtype=np.float64)
    N = X.shape[0]
    T = ens.n_trees
    K = ens.n_classes
    P = np.empty((N, T, K), dtype=np.float64)
    for t_idx, tree in enumerate(ens.trees):
        P[:, t_idx, :] = tree.predict_proba_batch(X)
    return P


def _build_witness_constraints(
    P: np.ndarray,
    w_orig: np.ndarray,
    eta: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build margin-difference rows D (shape M, T) and right-hand-side strictness flags.

    Only enforces witnesses where `orig` has margin > eta (for eta > 0).
    Returns:
      - D: shape (M, T) where row is `v_{t, y0}(x) - v_{t, c}(x)`
      - rhs_strict: shape (M,) bool indicating whether strict positive margin is required
      - orig_margins: shape (M,) float original ensemble margin on each constraint row
    """
    N, T, K = P.shape
    w_norm = w_orig / np.sum(w_orig)
    # orig probas: (N, K)
    S_orig = np.tensordot(P, w_norm, axes=([1], [0]))
    y0 = np.argmax(S_orig, axis=1)

    rows = []
    stricts = []
    margins = []

    for i in range(N):
        yi = int(y0[i])
        s_yi = S_orig[i, yi]
        other_max = max(S_orig[i, c] for c in range(K) if c != yi)
        sample_margin = float(s_yi - other_max)
        if eta > 0.0 and sample_margin <= eta + 1e-12:
            continue
        for c in range(K):
            if c == yi:
                continue
            m_ic = float(s_yi - S_orig[i, c])
            diff = P[i, :, yi] - P[i, :, c]
            rows.append(diff)
            # If c > yi and orig itself has exact tie (m_ic <= 1e-12), >= 0 suffices
            is_strict = (c < yi) or (m_ic > 1e-12)
            stricts.append(is_strict)
            margins.append(m_ic)

    if not rows:
        return np.zeros((0, T), dtype=np.float64), np.zeros(0, dtype=bool), np.zeros(0, dtype=np.float64)
    return np.asarray(rows, dtype=np.float64), np.asarray(stricts, dtype=bool), np.asarray(margins, dtype=np.float64)


def _solve_l1_lp(
    D: np.ndarray,
    rhs_strict: np.ndarray,
    c_obj: Optional[np.ndarray] = None,
    support_mask: Optional[np.ndarray] = None,
) -> Optional[np.ndarray]:
    """Solve max-margin L1 LP: min c^T w  s.t.  D w >= rhs, w >= 0. Returns normalized w."""
    M, T = D.shape
    if M == 0:
        w = np.zeros(T, dtype=np.float64)
        w[0] = 1.0
        return w

    if c_obj is None:
        c = np.ones(T, dtype=np.float64)
    else:
        c = np.asarray(c_obj, dtype=np.float64).copy()

    # -D w <= -rhs
    rhs = np.where(rhs_strict, 1.0, 0.0)
    if support_mask is not None:
        bounds = [(0.0, None) if support_mask[t] else (0.0, 0.0) for t in range(T)]
    else:
        bounds = (0.0, None)

    res = linprog(c=c, A_ub=-D, b_ub=-rhs, bounds=bounds, method="highs")
    if not res.success or res.x is None:
        return None
    w = np.maximum(res.x, 0.0)
    # Zero out numerical dust
    w[w < 1e-10 * max(1.0, float(np.max(w)))] = 0.0
    s = float(np.sum(w))
    if s <= 0.0:
        return None
    return w / s


def _solve_simplex_reweighted_l1(
    D: np.ndarray,
    rhs_strict: np.ndarray,
    orig_margins: np.ndarray,
    node_costs: Optional[np.ndarray] = None,
    warm_w: Optional[np.ndarray] = None,
    n_rounds: int = 4,
    min_margin_floor: float = 5e-4,
) -> Optional[np.ndarray]:
    """Simplex-constrained iteratively reweighted L1 LP (concave L0 surrogate) + max-margin polish.

    Solves:  min c^T w   s.t.   sum(w) == 1,  D w >= eps_m,  w >= 0
    repeatedly with c_t = 1 / (w_t + delta), then polishes weights on the selected sparse
    support S via unweighted max-margin LP (`min sum(w_S) s.t. D_S w_S >= 1`).
    """
    M, T = D.shape
    if M == 0:
        w = np.zeros(T, dtype=np.float64)
        w[0] = 1.0
        return w

    pos_margins = orig_margins[rhs_strict]
    if len(pos_margins) > 0:
        orig_min = float(np.min(pos_margins))
        eps_m = min(min_margin_floor, 0.5 * orig_min)
        eps_m = max(eps_m, 1e-6)
    else:
        eps_m = 0.0

    rhs = np.where(rhs_strict, eps_m, 0.0)
    A_eq = np.ones((1, T), dtype=np.float64)
    b_eq = np.array([1.0], dtype=np.float64)

    # Initial linear cost prefers smaller trees (or warm-start support)
    if warm_w is not None and np.sum(warm_w > 0) < T:
        c = 1.0 / (warm_w + 0.02)
    elif node_costs is not None:
        nc = np.asarray(node_costs, dtype=np.float64)
        c = 1.0 + 0.05 * (nc / max(1.0, float(np.mean(nc)))) + 1e-5 * np.arange(T)
    else:
        c = 1.0 + 1e-4 * np.arange(T, dtype=np.float64)

    best_w = None
    best_nnz = T + 1
    w = None

    for r in range(n_rounds):
        res = linprog(
            c=c,
            A_ub=-D,
            b_ub=-rhs,
            A_eq=A_eq,
            b_eq=b_eq,
            bounds=(0.0, 1.0),
            method="highs",
        )
        if not res.success or res.x is None:
            break
        w = np.maximum(res.x, 0.0)
        w[w < 1e-9] = 0.0
        s = float(np.sum(w))
        if s <= 0.0:
            break
        w = w / s
        nnz = int(np.sum(w > 0))
        if nnz < best_nnz:
            best_nnz = nnz
            best_w = w.copy()
        if nnz <= 1:
            break
        # Concave reweighting strongly penalizes small weights toward 0
        delta = 0.005 if r >= 1 else 0.015
        c = 1.0 / (w + delta)

    if best_w is None:
        return _solve_l1_lp(D, rhs_strict)

    # Polish weights on the chosen sparse support via max-margin LP (does NOT add any trees!)
    mask = best_w > 0
    w_pol = _solve_l1_lp(D, rhs_strict, support_mask=mask)
    return w_pol if w_pol is not None else best_w


def _solve_l0_milp(
    D: np.ndarray,
    rhs_strict: np.ndarray,
    orig_margins: np.ndarray,
    max_trees_ub: Optional[int] = None,
    time_limit_s: float = 1.5,
    min_margin_floor: float = 5e-4,
) -> Optional[np.ndarray]:
    """Minimize ||w||_0 subject to sum(w) == 1, w_t <= z_t, D w >= eps_m via HiGHS MILP,
    then polish weights on the selected support via max-margin LP.
    """
    M, T = D.shape
    if M == 0:
        w = np.zeros(T, dtype=np.float64)
        w[0] = 1.0
        return w

    pos_margins = orig_margins[rhs_strict]
    if len(pos_margins) > 0:
        orig_min = float(np.min(pos_margins))
        eps_m = min(min_margin_floor, 0.5 * orig_min)
        eps_m = max(eps_m, 1e-6)
    else:
        eps_m = 0.0

    # Variables: [w_0..w_{T-1}, z_0..z_{T-1}]
    c = np.concatenate([np.zeros(T, dtype=np.float64), np.ones(T, dtype=np.float64)])
    integrality = np.concatenate([np.zeros(T, dtype=np.int32), np.ones(T, dtype=np.int32)])
    lb = np.zeros(2 * T, dtype=np.float64)
    ub = np.ones(2 * T, dtype=np.float64)

    rows_A = []
    clb_list = []
    cub_list = []

    # 1. sum(w) == 1
    row_sum = np.zeros((1, 2 * T), dtype=np.float64)
    row_sum[0, :T] = 1.0
    rows_A.append(row_sum)
    clb_list.append(np.array([1.0]))
    cub_list.append(np.array([1.0]))

    # 2. Optional upper bound sum(z) <= max_trees_ub (for proving optimality against best certified!)
    if max_trees_ub is not None:
        row_ub = np.zeros((1, 2 * T), dtype=np.float64)
        row_ub[0, T:] = 1.0
        rows_A.append(row_ub)
        clb_list.append(np.array([-np.inf]))
        cub_list.append(np.array([float(max_trees_ub)]))

    # 3. w_t - z_t <= 0
    row_link = np.zeros((T, 2 * T), dtype=np.float64)
    row_link[np.arange(T), np.arange(T)] = 1.0
    row_link[np.arange(T), T + np.arange(T)] = -1.0
    rows_A.append(row_link)
    clb_list.append(np.full(T, -np.inf))
    cub_list.append(np.zeros(T))

    # 4. D w >= rhs_vec
    row_d = np.zeros((M, 2 * T), dtype=np.float64)
    row_d[:, :T] = D
    rows_A.append(row_d)
    rhs_d = np.where(rhs_strict, eps_m, 0.0)
    clb_list.append(rhs_d)
    cub_list.append(np.full(M, np.inf))

    A = np.vstack(rows_A)
    clb = np.concatenate(clb_list)
    cub = np.concatenate(cub_list)

    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, clb, cub),
        options={"time_limit": float(time_limit_s), "mip_rel_gap": 0.0},
    )
    if res.x is None:
        return None

    z_sol = res.x[T:]
    w_sol = np.maximum(res.x[:T], 0.0)
    mask = (z_sol > 0.5) & (w_sol > 1e-10)
    if not np.any(mask):
        return None

    # Polish weights on support via max-margin LP for maximum generalization & numerical safety
    w_pol = _solve_l1_lp(D, rhs_strict, support_mask=mask)
    if w_pol is not None:
        return w_pol
    w_sol[~mask] = 0.0
    return w_sol / np.sum(w_sol)


def _dedup_constraints(
    D: np.ndarray,
    rhs_strict: np.ndarray,
    orig_margins: np.ndarray,
    triv_thresh: float = 1e-3,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Filter out trivially satisfied rows (min_t d_t >= triv_thresh) and exact duplicates."""
    if len(D) == 0:
        return D, rhs_strict, orig_margins
    non_triv = np.min(D, axis=1) < triv_thresh
    if not np.any(non_triv):
        return D[:0], rhs_strict[:0], orig_margins[:0]
    D_nt = D[non_triv]
    rs_nt = rhs_strict[non_triv]
    om_nt = orig_margins[non_triv]
    _, uniq_idx = np.unique(np.round(D_nt, 6), axis=0, return_index=True)
    uniq_idx.sort()
    return D_nt[uniq_idx], rs_nt[uniq_idx], om_nt[uniq_idx]


def _generate_boundary_probe_pool(
    X_train: np.ndarray,
    box_bounds: Optional[Tuple[np.ndarray, np.ndarray]],
    n_probe: int = 4000,
    seed: int = 42,
) -> np.ndarray:
    """Generate a fast synthetic probe pool (mixup + jitter + uniform box) to catch easy violations."""
    rng = np.random.default_rng(seed)
    X_tr = np.asarray(X_train, dtype=np.float64)
    n_tr, p = X_tr.shape

    pools = []
    # 1. Convex combinations (mixup) of training pairs (concentrates near decision boundaries)
    n_mix = n_probe // 3
    idx_a = rng.integers(0, n_tr, size=n_mix)
    idx_b = rng.integers(0, n_tr, size=n_mix)
    alpha = rng.uniform(0.1, 0.9, size=(n_mix, 1))
    X_mix = alpha * X_tr[idx_a] + (1.0 - alpha) * X_tr[idx_b]
    pools.append(X_mix)

    # 2. Gaussian jitter around training points
    n_jit = n_probe // 4
    idx_j = rng.integers(0, n_tr, size=n_jit)
    std = np.std(X_tr, axis=0, keepdims=True)
    std = np.where(std < 1e-8, 0.0, std)
    X_jit = X_tr[idx_j] + rng.normal(0.0, 0.15, size=(n_jit, p)) * std
    pools.append(X_jit)

    # 3. Uniform samples across box (or padded training range if global)
    n_uni = max(1, n_probe - n_mix - n_jit)
    if box_bounds is not None:
        lo, hi = box_bounds
    else:
        span = np.maximum(np.max(X_tr, axis=0) - np.min(X_tr, axis=0), 1e-3)
        lo = np.min(X_tr, axis=0) - 0.25 * span
        hi = np.max(X_tr, axis=0) + 0.25 * span
    X_uni = rng.uniform(lo, hi, size=(n_uni, p))
    pools.append(X_uni)

    X_pool = np.vstack(pools)
    if box_bounds is not None:
        X_pool = np.clip(X_pool, box_bounds[0], box_bounds[1])
    return X_pool.astype(np.float32)


def prune_ensemble_fipe(
    ens_orig: EnsembleIR,
    X_train: np.ndarray,
    eta: float = 0.0,
    box_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    use_l0_refinement: bool = True,
    max_iters: int = 35,
    time_limit_s: float = 20.0,
    num_workers: int = 2,
    seed: int = 42,
) -> FipeResult:
    """FIPE / PACE iterative cutting-plane faithful ensemble pruner.

    Phase 1: Fast inner probe-screening loop (4000-point boundary/box pool) + simplex-constrained
             reweighted L1 LP (deduplicated non-trivial constraints, warm-started to avoid
             oscillation) + exact CP-SAT separation oracle.
    Phase 2 (optional, `use_l0_refinement=True`): L0 cardinality minimization (HiGHS MILP) with
             strict upper bound `sum(z) <= best_cert_nnz - 1` on the accumulated witness set,
             certifying minimal-cardinality faithfulness within `time_limit_s`.
    """
    t0 = time.perf_counter()
    w_orig = ens_orig.weights.copy()
    w_orig = w_orig / np.sum(w_orig)
    T = ens_orig.n_trees
    node_costs = np.array([t.n_nodes for t in ens_orig.trees], dtype=np.float64)

    X_w = np.asarray(X_train, dtype=np.float64).copy()
    if box_bounds is not None:
        in_box = np.all((X_w >= box_bounds[0] - 1e-9) & (X_w <= box_bounds[1] + 1e-9), axis=1)
        if np.any(in_box):
            X_w = X_w[in_box]

    # Precompute 4000-point probe pool and its per-tree probas once
    X_probe = _generate_boundary_probe_pool(X_train, box_bounds, n_probe=4000, seed=seed)
    P_probe = _compute_tree_probas(ens_orig, X_probe)
    S_orig_probe = np.tensordot(P_probe, w_orig, axes=([1], [0]))
    y0_probe = np.argmax(S_orig_probe, axis=1)
    sorted_s = np.sort(S_orig_probe, axis=1)
    margin_probe = sorted_s[:, -1] - sorted_s[:, -2]
    if eta > 0.0:
        valid_probe_mask = margin_probe > eta + 1e-9
    else:
        valid_probe_mask = np.ones(len(X_probe), dtype=bool)

    P_w = _compute_tree_probas(ens_orig, X_w)
    D, rhs_strict, orig_margins = _build_witness_constraints(P_w, w_orig, eta)
    D, rhs_strict, orig_margins = _dedup_constraints(D, rhs_strict, orig_margins)

    best_cert_w: Optional[np.ndarray] = None
    best_cert_nnz = T + 1
    last_w = w_orig.copy()
    prev_w: Optional[np.ndarray] = None
    n_cex_added = 0
    cp_iters = 0
    final_status = "TIMEOUT"

    def _append_witnesses_from_probas(X_new: np.ndarray, P_new: np.ndarray) -> int:
        nonlocal X_w, D, rhs_strict, orig_margins, n_cex_added
        X_new = np.atleast_2d(np.asarray(X_new, dtype=np.float64))
        D_new, rs_new, om_new = _build_witness_constraints(P_new, w_orig, eta)
        if len(D_new) > 0:
            X_w = np.vstack([X_w, X_new])
            D = np.vstack([D, D_new]) if len(D) > 0 else D_new
            rhs_strict = np.concatenate([rhs_strict, rs_new]) if len(rhs_strict) > 0 else rs_new
            orig_margins = np.concatenate([orig_margins, om_new]) if len(orig_margins) > 0 else om_new
            D, rhs_strict, orig_margins = _dedup_constraints(D, rhs_strict, orig_margins)
            n_cex_added += len(X_new)
            return len(X_new)
        return 0

    def _screen_with_probe(w_cand: np.ndarray, max_add: int = 30) -> int:
        S_cand = np.tensordot(P_probe, w_cand, axes=([1], [0]))
        y_cand = np.argmax(S_cand, axis=1)
        viol = valid_probe_mask & (y_cand != y0_probe)
        if not np.any(viol):
            return 0
        viol_idx = np.nonzero(viol)[0]
        order = np.argsort(-margin_probe[viol_idx])[:max_add]
        chosen = viol_idx[order]
        return _append_witnesses_from_probas(X_probe[chosen], P_probe[chosen])

    rng_amp = np.random.default_rng(seed + 1337)
    x_std = np.std(np.asarray(X_train, dtype=np.float64), axis=0)
    x_std = np.where(x_std < 1e-8, 0.0, x_std)

    def _amplify_counterexamples(cex: np.ndarray, w_cand: np.ndarray, max_extra: int = 12) -> Tuple[np.ndarray, np.ndarray]:
        """Generate nearby perturbations around CP-SAT counterexamples to cut off whole regions at once."""
        cex64 = np.atleast_2d(np.asarray(cex, dtype=np.float64))
        cands_list = [cex64]
        for row in cex64:
            # Perturb 1-3 coordinates around the counterexample
            noise = rng_amp.normal(0.0, 0.08, size=(24, ens_orig.n_features)) * x_std
            mask = rng_amp.random((24, ens_orig.n_features)) < max(0.15, 2.0 / max(1, ens_orig.n_features))
            pert = row[None, :] + noise * mask
            if box_bounds is not None:
                pert = np.clip(pert, box_bounds[0], box_bounds[1])
            cands_list.append(pert)
        X_all = np.vstack(cands_list)
        P_all = _compute_tree_probas(ens_orig, X_all)
        S_o = np.tensordot(P_all, w_orig, axes=([1], [0]))
        S_c = np.tensordot(P_all, w_cand, axes=([1], [0]))
        y_o = np.argmax(S_o, axis=1)
        y_c = np.argmax(S_c, axis=1)
        ss_o = np.sort(S_o, axis=1)
        m_o = ss_o[:, -1] - ss_o[:, -2]
        valid = (y_o != y_c) & ((m_o > eta + 1e-9) if eta > 0.0 else True)
        # Always include the original CP-SAT counterexamples (indices 0..len(cex64)-1)
        keep_idx = list(range(len(cex64)))
        extra_idx = [i for i in np.nonzero(valid)[0] if i >= len(cex64)]
        if extra_idx:
            # Prefer highest original margin violations
            extra_idx.sort(key=lambda i: -m_o[i])
            keep_idx.extend(extra_idx[:max_extra])
        return X_all[keep_idx], P_all[keep_idx]

    def _run_cutting_plane_phase(mode: str, phase_deadline: float, max_cp_iters: int) -> str:
        nonlocal best_cert_w, best_cert_nnz, last_w, prev_w, cp_iters
        for local_cp in range(max_cp_iters):
            rem = phase_deadline - time.perf_counter()
            if rem <= 0.05:
                return "TIMEOUT"

            # Fast inner probe-screening loop so CP-SAT is only called on probe-clean candidates
            w_cand = None
            max_probe_steps = 12 if mode == "l1" else 4
            for p_step in range(max_probe_steps):
                if phase_deadline - time.perf_counter() <= 0.05:
                    return "TIMEOUT"
                if mode == "l1":
                    n_r = 4 if (local_cp == 0 and p_step == 0) else 1
                    w_cand = _solve_simplex_reweighted_l1(
                        D, rhs_strict, orig_margins,
                        node_costs=node_costs,
                        warm_w=prev_w,
                        n_rounds=n_r,
                    )
                else:
                    ub_k = (best_cert_nnz - 1) if best_cert_w is not None else None
                    if ub_k is not None and ub_k < 1:
                        return "CERTIFIED"
                    milp_t = min(1.2, max(0.2, (phase_deadline - time.perf_counter()) * 0.35))
                    w_cand = _solve_l0_milp(
                        D, rhs_strict, orig_margins,
                        max_trees_ub=ub_k,
                        time_limit_s=milp_t,
                    )
                    if w_cand is None:
                        if best_cert_w is not None:
                            return "CERTIFIED"
                        w_cand = _solve_simplex_reweighted_l1(
                            D, rhs_strict, orig_margins, node_costs=node_costs, warm_w=prev_w, n_rounds=1
                        )

                if w_cand is None:
                    w_cand = w_orig.copy()
                last_w = w_cand
                prev_w = w_cand

                n_added = _screen_with_probe(w_cand, max_add=30)
                if n_added == 0:
                    break

            if w_cand is None:
                w_cand = w_orig.copy()
            nnz = int(np.sum(w_cand > 0))

            if nnz == T and np.allclose(w_cand, w_orig, atol=1e-9):
                if T < best_cert_nnz:
                    best_cert_w = w_orig.copy()
                    best_cert_nnz = T
                return "CERTIFIED"

            rem = phase_deadline - time.perf_counter()
            if rem <= 0.05:
                return "TIMEOUT"

            cp_iters += 1
            cex, sep_status = find_separating_sample_cpsat(
                ens_orig=ens_orig,
                w_cand=w_cand,
                w_orig=w_orig,
                eta=eta,
                box_bounds=box_bounds,
                time_limit_s=min(rem, 5.0),
                num_workers=num_workers,
                max_counterexamples=ens_orig.n_classes,
                return_status=True,
            )

            if sep_status == "UNSAT":
                if nnz < best_cert_nnz:
                    best_cert_w = w_cand.copy()
                    best_cert_nnz = nnz
                return "CERTIFIED"
            elif sep_status == "SAT" and cex is not None:
                X_amp, P_amp = _amplify_counterexamples(cex, w_cand, max_extra=12)
                added = _append_witnesses_from_probas(X_amp, P_amp)
                if added == 0:
                    return "TIMEOUT"
            else:
                return "TIMEOUT"

        return "MAX_ITERS"

    deadline = t0 + time_limit_s

    st1 = _run_cutting_plane_phase("l1", deadline, max_cp_iters=max_iters)

    if use_l0_refinement and best_cert_w is not None and (deadline - time.perf_counter()) > 0.35 and (best_cert_nnz > 1):
        st2 = _run_cutting_plane_phase("l0", deadline, max_cp_iters=max(1, max_iters - cp_iters))
        final_status = "CERTIFIED" if best_cert_w is not None else st2
    else:
        final_status = "CERTIFIED" if best_cert_w is not None else st1

    chosen_w = best_cert_w if best_cert_w is not None else last_w
    certified = best_cert_w is not None
    selected_indices = [i for i in range(T) if chosen_w[i] > 0.0]
    selected_weights = [float(chosen_w[i]) for i in selected_indices]
    pruned_ens = ens_orig.subset(selected_indices, weights=selected_weights)

    return FipeResult(
        pruned_ens=pruned_ens,
        weights=chosen_w,
        selected_indices=selected_indices,
        n_trees_orig=T,
        n_trees_pruned=len(selected_indices),
        certified_faithful=certified,
        status=final_status,
        iterations=cp_iters,
        n_witnesses_final=int(len(X_w)),
        n_counterexamples_added=n_cex_added,
        elapsed_s=time.perf_counter() - t0,
        eta=float(eta),
        used_box_bounds=(box_bounds is not None),
    )


# =============================================================================
# Part C: Feature-Clustered K-BaDAG Factorization
# =============================================================================

def _tree_feature_split_sets(tree: TreeIR) -> Tuple[set, set]:
    """Return (feature_set, (feature, thresh_idx)_set) for internal nodes of `tree`."""
    feats = set()
    splits = set()
    for u in range(tree.n_nodes):
        if tree.children_left[u] != -1:
            f = int(tree.feature[u])
            ti = int(tree.thresh_idx[u])
            feats.add(f)
            splits.add((f, ti))
    return feats, splits


def _jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    union = len(a | b)
    return (len(a & b) / union) if union > 0 else 0.0


def cluster_trees_jaccard(ens: EnsembleIR, K: int) -> List[List[int]]:
    """Greedy balanced clustering of trees into K groups maximizing feature/threshold Jaccard overlap."""
    T = ens.n_trees
    K = max(1, min(int(K), T))
    if K == 1:
        return [list(range(T))]
    if K == T:
        return [[i] for i in range(T)]

    feat_sets = []
    split_sets = []
    for t in ens.trees:
        fs, ss = _tree_feature_split_sets(t)
        feat_sets.append(fs)
        split_sets.append(ss)

    def _sim(fs1: set, ss1: set, fs2: set, ss2: set) -> float:
        return 0.6 * _jaccard(fs1, fs2) + 0.4 * _jaccard(ss1, ss2)

    base_cap = T // K
    extra = T % K
    capacities = [base_cap + (1 if g < extra else 0) for g in range(K)]

    seed0 = int(np.argmax([t.n_nodes for t in ens.trees]))
    seeds = [seed0]
    assigned = {seed0}
    while len(seeds) < K:
        best_t = -1
        best_max_sim = 2.0
        for t in range(T):
            if t in assigned:
                continue
            max_s = max(_sim(feat_sets[t], split_sets[t], feat_sets[s], split_sets[s]) for s in seeds)
            if max_s < best_max_sim:
                best_max_sim = max_s
                best_t = t
        seeds.append(best_t)
        assigned.add(best_t)

    clusters: List[List[int]] = [[s] for s in seeds]
    cluster_feats: List[set] = [set(feat_sets[s]) for s in seeds]
    cluster_splits: List[set] = [set(split_sets[s]) for s in seeds]

    remaining = [t for t in range(T) if t not in assigned]
    while remaining:
        best_choice = None
        best_score = (-1.0, -1, -1)
        for t in remaining:
            for g in range(K):
                if len(clusters[g]) >= capacities[g]:
                    continue
                sim = _sim(feat_sets[t], split_sets[t], cluster_feats[g], cluster_splits[g])
                score = (sim, -len(clusters[g]), -len(cluster_feats[g] | feat_sets[t]))
                if score > best_score:
                    best_score = score
                    best_choice = (t, g)
        t_pick, g_pick = best_choice
        clusters[g_pick].append(t_pick)
        cluster_feats[g_pick] |= feat_sets[t_pick]
        cluster_splits[g_pick] |= split_sets[t_pick]
        remaining.remove(t_pick)

    return clusters


def _tree_ir_to_dag(tree: TreeIR, n_features: int, n_classes: int, preserve_proba: bool) -> CompiledTreeDAG:
    """Convert a single TreeIR directly into a Bryant-reduced CompiledTreeDAG (exact, O(nodes))."""
    def _conv(u: int) -> DAGNode:
        if tree.children_left[u] == -1:
            p = tree.values[u]
            return DAGNode(
                is_leaf=True,
                pred_class=int(np.argmax(p)),
                proba=tuple(float(v) for v in p),
            )
        return DAGNode(
            is_leaf=False,
            feature=int(tree.feature[u]),
            threshold=float(tree.threshold[u]),
            left=_conv(int(tree.children_left[u])),
            right=_conv(int(tree.children_right[u])),
        )

    return CompiledTreeDAG.from_node(
        _conv(0),
        n_features=n_features,
        n_classes=n_classes,
        reduce_dag=True,
        preserve_proba=preserve_proba,
    )


def compile_subensemble_badag(
    sub_ens: EnsembleIR,
    proba_eps: Optional[float] = 0.04,
    max_depth: int = 20,
    max_nodes: int = 500,
    top_b_splits: int = 3,
    time_limit_s: float = 2.0,
    X_ref: Optional[np.ndarray] = None,
    box_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
) -> Tuple[CompiledTreeDAG, bool]:
    """Compile a sub-ensemble into a compact Born-Again Decision DAG (`reduce_dag=True`).

    Uses **Best-First priority-queue expansion** with `sub_ens.restrict_box(lo, hi, proba_eps)`
    and canonical-key DAG sharing:
    - Expands data-bearing impure boxes first (prioritized by ensemble probability SSE / hard
      disagreement mass on `X_ref`), then remaining empty boundary boxes by `proba_spread`.
    - When `max_nodes` and `time_limit_s` are NOT exceeded, every leaf is `br.is_pure` ->
      **100% exact within `proba_eps`**.
    - When `proba_eps > 0`, quantizes leaf probability vectors to grid step `proba_eps / 4`
      so bottom-up Bryant DAG reduction merges near-identical soft leaves aggressively.
    """
    import heapq

    t_start = time.perf_counter()

    # Fast path for single-tree cluster
    if sub_ens.n_trees == 1 and box_bounds is None and (proba_eps is None or proba_eps == 0.0):
        return _tree_ir_to_dag(sub_ens.trees[0], sub_ens.n_features, sub_ens.n_classes, preserve_proba=(proba_eps is not None)), True

    w_sum = float(np.sum(sub_ens.weights))
    if abs(w_sum - 1.0) > 1e-12 and w_sum > 0.0:
        sub_ens = sub_ens.subset(list(range(sub_ens.n_trees)), weights=sub_ens.weights / w_sum)

    lo_init_list, hi_init_list = _box_to_bucket_bounds(sub_ens.thresholds, box_bounds)
    lo_init = tuple(lo_init_list)
    hi_init = tuple(hi_init_list)

    split_priority: Dict[Tuple[int, int], float] = {}
    feat_priority: Dict[int, float] = {}
    for tree in sub_ens.trees:
        w = float(tree.weight)
        stack = [(0, 0)]
        while stack:
            u, d = stack.pop()
            if tree.children_left[u] == -1:
                continue
            f = int(tree.feature[u])
            ti = int(tree.thresh_idx[u])
            gain = w * (0.6 ** d)
            split_priority[(f, ti)] = split_priority.get((f, ti), 0.0) + gain
            feat_priority[f] = feat_priority.get(f, 0.0) + gain
            stack.append((int(tree.children_left[u]), d + 1))
            stack.append((int(tree.children_right[u]), d + 1))

    ref_cells = None
    ref_probas = None
    ref_preds = None
    if X_ref is not None and len(X_ref) > 0:
        X_r = np.asarray(X_ref, dtype=np.float64)
        if len(X_r) < 1000:
            rng_r = np.random.default_rng(123)
            n_add = min(800, max(350, 1000 - len(X_r)))
            ia = rng_r.integers(0, len(X_r), size=n_add)
            ib = rng_r.integers(0, len(X_r), size=n_add)
            al = rng_r.uniform(0.15, 0.85, size=(n_add, 1))
            X_aug = al * X_r[ia] + (1.0 - al) * X_r[ib]
            if box_bounds is not None:
                X_aug = np.clip(X_aug, box_bounds[0], box_bounds[1])
            X_r = np.vstack([X_r, X_aug])
        ref_cells = sub_ens.points_to_cells(X_r)
        ref_probas = sub_ens.predict_proba(X_r)
        ref_preds = np.argmax(ref_probas, axis=1)

    q_step = (proba_eps * 0.25) if (proba_eps is not None and proba_eps > 0.0) else 0.0

    def _quantize_proba(pvec: np.ndarray) -> Tuple[float, ...]:
        s = float(np.sum(pvec))
        if s > 0.0:
            pvec = pvec / s
        if q_step > 0.0:
            pq = np.round(pvec / q_step) * q_step
            sq = float(np.sum(pq))
            if sq > 0.0:
                pq = pq / sq
            return tuple(round(float(v), 5) for v in pq)
        return tuple(float(v) for v in pvec)

    def _leaf_stats(br: BoxRestriction, ref_idx: Optional[np.ndarray]) -> Tuple[int, Tuple[float, ...], float]:
        """Return (pred_class, proba_tuple, data_error_priority)."""
        if br.is_pure and br.pure_proba is not None:
            pvec = np.asarray(br.pure_proba, dtype=np.float64)
            pt = _quantize_proba(pvec)
            pc = int(br.pure_class) if (proba_eps is None and br.pure_class >= 0) else int(np.argmax(pt))
            return pc, pt, 0.0

        if ref_idx is not None and len(ref_idx) > 0:
            sub_p = ref_probas[ref_idx]
            pvec = np.mean(sub_p, axis=0)
            pt = _quantize_proba(pvec)
            pc = int(np.argmax(pt))
            if proba_eps is None:
                n_err = float(np.sum(ref_preds[ref_idx] != pc))
                sse = float(np.sum((sub_p - pvec) ** 2))
                prio = 100.0 + 10.0 * n_err + sse + 0.05 * br.proba_spread
            else:
                sse = float(np.sum((sub_p - pvec) ** 2))
                max_dev = float(np.max(np.abs(sub_p - pvec)))
                prio = (100.0 if max_dev > proba_eps else 10.0) + 5.0 * sse + br.proba_spread
            return pc, pt, prio

        pvec = 0.5 * (br.leaf_min_vals + br.leaf_max_vals)
        pt = _quantize_proba(pvec)
        pc = int(np.argmax(pt))
        prio = float(br.proba_spread) + 1e-4 * len(br.active_trees)
        return pc, pt, prio

    def _pick_best_split_fast(
        lo: Tuple[int, ...],
        hi: Tuple[int, ...],
        br: BoxRestriction,
        ref_idx: Optional[np.ndarray],
        shared_nodes: Dict[Tuple, DAGNode],
    ) -> Tuple[int, int, BoxRestriction, BoxRestriction, Tuple[int, ...], Tuple[int, ...]]:
        all_cands: List[Tuple[int, int]] = [
            (f, ti) for f, tis in br.active_splits.items() for ti in tis
        ]

        picked: List[Tuple[int, int]] = []
        picked_set = set()
        eff_top_b = 2 if (sub_ens.n_trees >= 10 and ref_idx is not None and len(ref_idx) >= 4) else top_b_splits

        if ref_idx is not None and len(ref_idx) >= 4:
            sub_cells = ref_cells[ref_idx]
            sub_p = ref_probas[ref_idx]
            n_sub = len(ref_idx)
            best_data_cands: List[Tuple[float, int, int]] = []
            for f, tis in br.active_splits.items():
                col = sub_cells[:, f]
                c_min = int(np.min(col))
                c_max = int(np.max(col))
                valid_tis = [ti for ti in tis if c_min <= ti < c_max]
                if not valid_tis:
                    continue
                order = np.argsort(col)
                col_s = col[order]
                p_s = sub_p[order]
                csum = np.cumsum(p_s, axis=0)
                tot_sum = csum[-1]
                pos = np.searchsorted(col_s, valid_tis, side="right")
                for idx_t, n_l in enumerate(pos):
                    n_l_i = int(n_l)
                    n_r_i = n_sub - n_l_i
                    if n_l_i == 0 or n_r_i == 0:
                        continue
                    sum_l = csum[n_l_i - 1]
                    sum_r = tot_sum - sum_l
                    gain = float(np.dot(sum_l, sum_l) / n_l_i + np.dot(sum_r, sum_r) / n_r_i)
                    best_data_cands.append((gain, f, valid_tis[idx_t]))

            if best_data_cands:
                best_data_cands.sort(key=lambda x: -x[0])
                for _, f, ti in best_data_cands[: max(1, eff_top_b)]:
                    if (f, ti) not in picked_set:
                        picked.append((f, ti))
                        picked_set.add((f, ti))

        if len(picked) < eff_top_b:
            if len(all_cands) <= eff_top_b:
                for c in all_cands:
                    if c not in picked_set:
                        picked.append(c)
                        picked_set.add(c)
            else:
                feats_ranked = sorted(
                    br.active_splits.keys(),
                    key=lambda f: (feat_priority.get(f, 0.0), len(br.active_splits[f])),
                    reverse=True,
                )
                for f in feats_ranked[:2]:
                    tis = br.active_splits[f]
                    c = (f, tis[len(tis) // 2])
                    if c not in picked_set and len(picked) < eff_top_b:
                        picked.append(c)
                        picked_set.add(c)
                cands_ranked = sorted(all_cands, key=lambda c: split_priority.get(c, 0.0), reverse=True)
                for c in cands_ranked:
                    if len(picked) >= eff_top_b:
                        break
                    if c not in picked_set:
                        picked.append(c)
                        picked_set.add(c)

        best_tuple = None
        best_score = (1e18, 1e18, 1e18)
        for rank_i, (f, ti) in enumerate(picked):
            hi_l = hi[:f] + (ti,) + hi[f + 1 :]
            lo_r = lo[:f] + (ti + 1,) + lo[f + 1 :]
            br_l = sub_ens.restrict_box(lo, hi_l, proba_eps=proba_eps)
            br_r = sub_ens.restrict_box(lo_r, hi, proba_eps=proba_eps)

            pure_bonus = (-2.0 if br_l.is_pure else 0.0) + (-2.0 if br_r.is_pure else 0.0)
            reuse_bonus = (-1.5 if br_l.canonical_key in shared_nodes else 0.0) + (-1.5 if br_r.canonical_key in shared_nodes else 0.0)
            data_bias = 0.15 * rank_i if (ref_idx is not None and len(ref_idx) >= 4) else 0.0

            if proba_eps is not None:
                primary = pure_bonus + reuse_bonus + data_bias + 2.0 * (br_l.proba_spread + br_r.proba_spread)
            else:
                primary = pure_bonus + reuse_bonus + data_bias + 0.15 * (len(br_l.active_trees) + len(br_r.active_trees))

            splits_rem = sum(len(v) for v in br_l.active_splits.values()) + sum(len(v) for v in br_r.active_splits.values())
            sc = (primary, float(splits_rem), float(len(br_l.active_trees) + len(br_r.active_trees)))
            if sc < best_score:
                best_score = sc
                best_tuple = (f, ti, br_l, br_r, hi_l, lo_r)

        return best_tuple

    root_br = sub_ens.restrict_box(lo_init, hi_init, proba_eps=proba_eps)
    init_ref_idx = np.arange(len(ref_cells), dtype=np.int32) if ref_cells is not None else None
    pc0, pr0, prio0 = _leaf_stats(root_br, init_ref_idx)
    root_node = DAGNode(is_leaf=True, pred_class=pc0, proba=pr0)

    shared_nodes: Dict[Tuple, DAGNode] = {}
    heap: List[Tuple[float, int, DAGNode, Tuple[int, ...], Tuple[int, ...], BoxRestriction, int, Optional[np.ndarray]]] = []
    tie_ctr = 0

    if not root_br.is_pure and root_br.active_splits:
        shared_nodes[root_br.canonical_key] = root_node
        heapq.heappush(heap, (-prio0, tie_ctr, root_node, lo_init, hi_init, root_br, 0, init_ref_idx))
        tie_ctr += 1

    expanded = 0
    any_truncated = False

    while heap:
        neg_prio, _, node, lo, hi, br, depth, ref_idx = heapq.heappop(heap)
        if not node.is_leaf:
            continue
        if expanded >= max_nodes or depth >= max_depth or (time.perf_counter() - t_start) >= time_limit_s:
            any_truncated = True
            continue

        f, ti, br_l, br_r, hi_l, lo_r = _pick_best_split_fast(lo, hi, br, ref_idx, shared_nodes)

        ref_l = None
        ref_r = None
        if ref_idx is not None and len(ref_idx) > 0:
            go_l = ref_cells[ref_idx, f] <= ti
            ref_l = ref_idx[go_l]
            ref_r = ref_idx[~go_l]

        if br_l.is_pure or not br_l.active_splits:
            pcl, prl, _ = _leaf_stats(br_l, ref_l)
            left_node = DAGNode(is_leaf=True, pred_class=pcl, proba=prl)
        elif br_l.canonical_key in shared_nodes:
            left_node = shared_nodes[br_l.canonical_key]
        else:
            pcl, prl, priol = _leaf_stats(br_l, ref_l)
            left_node = DAGNode(is_leaf=True, pred_class=pcl, proba=prl)
            shared_nodes[br_l.canonical_key] = left_node
            heapq.heappush(heap, (-priol, tie_ctr, left_node, lo, hi_l, br_l, depth + 1, ref_l))
            tie_ctr += 1

        if br_r.is_pure or not br_r.active_splits:
            pcr, prr, _ = _leaf_stats(br_r, ref_r)
            right_node = DAGNode(is_leaf=True, pred_class=pcr, proba=prr)
        elif br_r.canonical_key in shared_nodes:
            right_node = shared_nodes[br_r.canonical_key]
        else:
            pcr, prr, prior = _leaf_stats(br_r, ref_r)
            right_node = DAGNode(is_leaf=True, pred_class=pcr, proba=prr)
            shared_nodes[br_r.canonical_key] = right_node
            heapq.heappush(heap, (-prior, tie_ctr, right_node, lo_r, hi, br_r, depth + 1, ref_r))
            tie_ctr += 1

        node.is_leaf = False
        node.feature = f
        node.threshold = float(sub_ens.thresholds[f][ti])
        node.left = left_node
        node.right = right_node
        expanded += 1

    compiled = CompiledTreeDAG.from_node(
        root_node,
        n_features=sub_ens.n_features,
        n_classes=sub_ens.n_classes,
        reduce_dag=True,
        preserve_proba=(proba_eps is not None),
    )
    return compiled, (not any_truncated)


@dataclass
class KBaDAGResult:
    """Structured result of Feature-Clustered K-BaDAG factorization."""
    factored_dag: FactoredEnsembleDAG
    clusters: List[List[int]]
    K_effective: int
    all_exact_within_eps: bool
    proba_eps: Optional[float]
    compile_time_s: float


def compile_factored_kdag(
    ens: EnsembleIR,
    K: int = 3,
    proba_eps: float = 0.05,
    max_depth: int = 20,
    max_nodes_per_group: Optional[int] = None,
    max_total_nodes: int = 500,
    time_limit_s: float = 3.0,
    X_ref: Optional[np.ndarray] = None,
    box_bounds: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    preserve_proba_k1: bool = False,
) -> KBaDAGResult:
    """Partition `ens` into K feature/threshold-clustered groups and compile each to a BaDAG.

    For K == 1 (unless `preserve_proba_k1=True`), compiles directly for exact hard classification
    (`proba_eps=None`) to maximize compression. For K > 1, compiles each group preserving its
    soft probability vector within `proba_eps` so weighted averaging matches `ens`.
    """
    t0 = time.perf_counter()
    clusters = cluster_trees_jaccard(ens, K)
    K_eff = len(clusters)

    models: List[CompiledTreeDAG] = []
    group_weights: List[float] = []
    all_exact = True

    eff_eps = proba_eps if (K_eff > 1 or preserve_proba_k1) else None
    per_grp_budget = (
        int(max_nodes_per_group)
        if max_nodes_per_group is not None
        else max(80, int(max_total_nodes // K_eff))
    )
    per_grp_time = max(0.3, float(time_limit_s) / K_eff)

    for grp in clusters:
        raw_w = np.array([float(ens.weights[i]) for i in grp], dtype=np.float64)
        W_g = float(np.sum(raw_w))
        sub_ens = ens.subset(grp, weights=raw_w / W_g)
        dag, is_exact = compile_subensemble_badag(
            sub_ens=sub_ens,
            proba_eps=eff_eps,
            max_depth=max_depth,
            max_nodes=per_grp_budget,
            time_limit_s=per_grp_time,
            X_ref=X_ref,
            box_bounds=box_bounds,
        )
        models.append(dag)
        group_weights.append(W_g)
        all_exact = all_exact and is_exact

    gw = np.array(group_weights, dtype=np.float64)
    gw = gw / np.sum(gw)

    fdag = FactoredEnsembleDAG(models=models, weights=gw, n_classes=ens.n_classes)
    return KBaDAGResult(
        factored_dag=fdag,
        clusters=clusters,
        K_effective=K_eff,
        all_exact_within_eps=all_exact,
        proba_eps=eff_eps,
        compile_time_s=time.perf_counter() - t0,
    )
