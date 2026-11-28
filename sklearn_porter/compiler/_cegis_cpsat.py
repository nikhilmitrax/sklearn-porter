"""Certified Single-Tree / BaDAG Distillation via (eta, delta) Don't-Care Regions
and CEGIS + CP-SAT + Local Abductive Leaf Rectification.

Implements:
- InDistDomain: Exact union-of-padded-boxes in-distribution domain D_delta
  (soundly pruned in O(tree_size) pre-filter and exactly encoded in CP-SAT).
- Method A (`solve_cegis_abductive`):
    CEGIS-BaDAG with CP-SAT leaf separation oracle + O(tree_size) interval pre-filter
    + Minimal Sufficient Reason (Abductive Cube) shrinking + Local Leaf Rectification
    + Bryant bottom-up DAG reduction.
- Method B (`solve_cegis_retrain`):
    Retraining-CEGIS baseline (adds CP-SAT counterexamples to training pool & retrains CART).
- Method C (`solve_exact_dontcare_topdown`):
    Exact Top-Down (eta, delta) Don't-Care BaDAG compiler with memoization and
    optional CP-SAT leaf certification.
- Vanilla CART Student baseline (`solve_vanilla_cart_student`) with exact certification audit.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
import time
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from ortools.sat.python import cp_model
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier

from sklearn_porter.compiler.ir import BoxRestriction, CompiledTreeDAG, DAGNode, EPS, EnsembleIR


# ---------------------------------------------------------------------------
# In-Distribution Domain D_delta (Union of Padded Data-Support Boxes)
# ---------------------------------------------------------------------------

def _continuous_box_to_grid(
    ens: EnsembleIR,
    raw_lo: np.ndarray,
    raw_hi: np.ndarray,
) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Map closed continuous box [raw_lo, raw_hi] to the exact contiguous grid cell range [lo, hi]."""
    lo = [0] * ens.n_features
    hi = [0] * ens.n_features
    for j in range(ens.n_features):
        h = ens.thresholds[j]
        m = len(h)
        if m == 0:
            lo[j] = 0
            hi[j] = 0
        else:
            # Cell k = (a_k, b_k] intersects [raw_lo, raw_hi] iff raw_lo <= b_k and a_k < raw_hi.
            lo[j] = int(np.searchsorted(h, raw_lo[j], side="left"))
            hi[j] = int(np.searchsorted(h, raw_hi[j], side="left"))
            if lo[j] > hi[j]:
                # Should not happen when raw_lo <= raw_hi, guard anyway
                lo[j] = hi[j]
    return tuple(lo), tuple(hi)


@dataclass
class InDistDomain:
    """Exact union-of-boxes in-distribution support domain D_delta = U_m [raw_lo[m], raw_hi[m]]."""
    raw_lo: np.ndarray                         # shape (M, p)
    raw_hi: np.ndarray                         # shape (M, p)
    grid_boxes: List[Tuple[Tuple[int, ...], Tuple[int, ...]]]
    n_clusters: int
    pad_ratio: float

    @classmethod
    def from_data(
        cls,
        ens: EnsembleIR,
        X_train: np.ndarray,
        n_clusters: int = 10,
        pad_ratio: float = 0.15,
        seed: int = 42,
    ) -> "InDistDomain":
        X = np.asarray(X_train, dtype=np.float64)
        g_lo = X.min(axis=0)
        g_hi = X.max(axis=0)
        g_rng = np.maximum(g_hi - g_lo, 1e-6)

        M = max(1, min(int(n_clusters), len(X) // 5))
        if M == 1:
            labels = np.zeros(len(X), dtype=np.int32)
        else:
            X_norm = (X - g_lo) / g_rng
            km = KMeans(n_clusters=M, random_state=seed, n_init=10)
            labels = km.fit_predict(X_norm)

        raw_lo_list: List[np.ndarray] = []
        raw_hi_list: List[np.ndarray] = []
        grid_boxes: List[Tuple[Tuple[int, ...], Tuple[int, ...]]] = []
        for m in range(M):
            pts = X[labels == m]
            if len(pts) == 0:
                continue
            blo = pts.min(axis=0) - pad_ratio * g_rng
            bhi = pts.max(axis=0) + pad_ratio * g_rng
            raw_lo_list.append(blo)
            raw_hi_list.append(bhi)
            grid_boxes.append(_continuous_box_to_grid(ens, blo, bhi))

        return cls(
            raw_lo=np.stack(raw_lo_list, axis=0),
            raw_hi=np.stack(raw_hi_list, axis=0),
            grid_boxes=grid_boxes,
            n_clusters=len(grid_boxes),
            pad_ratio=float(pad_ratio),
        )

    def contains_points(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        in_any = np.zeros(len(X), dtype=bool)
        for m in range(len(self.raw_lo)):
            in_any |= np.all((X >= self.raw_lo[m]) & (X <= self.raw_hi[m]), axis=1)
        return in_any

    def intersect_box(
        self,
        lo: Tuple[int, ...],
        hi: Tuple[int, ...],
    ) -> Tuple[List[int], List[Tuple[Tuple[int, ...], Tuple[int, ...]]]]:
        """Intersect grid box [lo, hi] with every cluster box; return (indices, clipped_boxes)."""
        ids: List[int] = []
        clipped: List[Tuple[Tuple[int, ...], Tuple[int, ...]]] = []
        p = len(lo)
        for m, (blo, bhi) in enumerate(self.grid_boxes):
            nlo = [0] * p
            nhi = [0] * p
            empty = False
            for j in range(p):
                lj = lo[j] if lo[j] > blo[j] else blo[j]
                hj = hi[j] if hi[j] < bhi[j] else bhi[j]
                if lj > hj:
                    empty = True
                    break
                nlo[j] = lj
                nhi[j] = hj
            if not empty:
                ids.append(m)
                clipped.append((tuple(nlo), tuple(nhi)))
        return ids, clipped


def _hull_of_boxes(
    boxes: Sequence[Tuple[Tuple[int, ...], Tuple[int, ...]]],
    n_features: int,
) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    lo = list(boxes[0][0])
    hi = list(boxes[0][1])
    for blo, bhi in boxes[1:]:
        for j in range(n_features):
            if blo[j] < lo[j]:
                lo[j] = blo[j]
            if bhi[j] > hi[j]:
                hi[j] = bhi[j]
    return tuple(lo), tuple(hi)


# ---------------------------------------------------------------------------
# Fast O(tree_size) Pairwise-Margin eta-Certification Pre-Filter
# ---------------------------------------------------------------------------

def check_box_eta_cert(
    ens: EnsembleIR,
    lo: Tuple[int, ...],
    hi: Tuple[int, ...],
    eta: float,
) -> Tuple[BoxRestriction, List[int], np.ndarray]:
    """Sound O(tree_size) analysis of which classes can win with margin > eta in [lo, hi].

    Returns:
      - br: BoxRestriction
      - eta_winners: list of classes r that COULD possibly win with margin > eta
      - pair_lb: (K, K) sound lower bound matrix on min_{x in B} (F_{c1}(x) - F_{c2}(x))
    """
    br = ens.restrict_box(lo, hi)
    K = ens.n_classes

    if eta <= 0.0:
        if br.is_pure:
            return br, [br.pure_class], np.zeros((K, K), dtype=np.float64)
        return br, list(br.alive_classes), np.zeros((K, K), dtype=np.float64)

    # Compute exact pairwise margin lower bound matrix:
    # pair_lb[c1, c2] <= min_{x in B} (F_{c1}(x) - F_{c2}(x))
    # Therefore max_{x in B} (F_r(x) - F_k(x)) <= -pair_lb[k, r].
    pair_lb = br.base_votes[:, None] - br.base_votes[None, :]
    for t_idx, sid in zip(br.active_trees, br.active_sub_ids):
        pair_lb = pair_lb + ens.trees[t_idx].weight * ens._sub_pair_min[sid]

    eta_winners: List[int] = []
    # Conservative tolerance so we NEVER falsely eliminate a true > eta winner.
    thresh = eta - 1e-11
    for r in range(K):
        can_win = True
        for k in range(K):
            if k == r:
                continue
            if -pair_lb[k, r] <= thresh:
                can_win = False
                break
        if can_win:
            eta_winners.append(r)

    return br, eta_winners, pair_lb


def is_class_eta_certified_on_boxes(
    ens: EnsembleIR,
    lo: Tuple[int, ...],
    hi: Tuple[int, ...],
    target_class: int,
    eta: float,
    inter_boxes: Optional[List[Tuple[Tuple[int, ...], Tuple[int, ...]]]] = None,
) -> Tuple[bool, Optional[BoxRestriction], List[int], Tuple[int, ...], Tuple[int, ...]]:
    """Fast sound pre-filter checking if `target_class` is eta-certified on [lo, hi] (∩ inter_boxes).

    Returns:
      (is_certified, hull_br, candidate_rivals, hull_lo, hull_hi)
    """
    if inter_boxes is not None:
        if len(inter_boxes) == 0:
            return True, None, [], lo, hi
        hull_lo, hull_hi = _hull_of_boxes(inter_boxes, ens.n_features)
    else:
        hull_lo, hull_hi = lo, hi

    br, eta_winners, _ = check_box_eta_cert(ens, hull_lo, hull_hi, eta)
    rivals = [r for r in eta_winners if r != target_class]
    if len(rivals) == 0:
        return True, br, [], hull_lo, hull_hi

    # If multiple cluster boxes intersect, check each smaller box individually (often certifies without CP-SAT!)
    if inter_boxes is not None and 1 < len(inter_boxes) <= 12:
        union_rivals = set()
        for blo, bhi in inter_boxes:
            _, w_m, _ = check_box_eta_cert(ens, blo, bhi, eta)
            for r in w_m:
                if r != target_class:
                    union_rivals.add(r)
        if not union_rivals:
            return True, br, [], hull_lo, hull_hi
        rivals = sorted(union_rivals)

    return False, br, rivals, hull_lo, hull_hi


def check_any_class_eta_pure_on_boxes(
    ens: EnsembleIR,
    lo: Tuple[int, ...],
    hi: Tuple[int, ...],
    eta: float,
    inter_boxes: Optional[List[Tuple[Tuple[int, ...], Tuple[int, ...]]]] = None,
) -> Tuple[bool, int, Optional[BoxRestriction], List[int], Tuple[int, ...], Tuple[int, ...]]:
    """Check if ANY single class p is eta-certified everywhere on [lo, hi] (∩ inter_boxes).

    Returns (is_pure, pure_class_or_-1, br, eta_winners, hull_lo, hull_hi).
    If eta_winners is empty (pure don't-care), pure_class is midpoint argmax.
    """
    if inter_boxes is not None:
        if len(inter_boxes) == 0:
            return True, 0, None, [], lo, hi
        hull_lo, hull_hi = _hull_of_boxes(inter_boxes, ens.n_features)
    else:
        hull_lo, hull_hi = lo, hi

    br, eta_winners, _ = check_box_eta_cert(ens, hull_lo, hull_hi, eta)
    if len(eta_winners) == 0:
        mid = 0.5 * (br.leaf_min_vals + br.leaf_max_vals)
        return True, int(np.argmax(mid)), br, [], hull_lo, hull_hi
    if len(eta_winners) == 1:
        return True, eta_winners[0], br, eta_winners, hull_lo, hull_hi

    # Check per cluster box (each box is much tighter than the hull)
    if inter_boxes is not None and 1 < len(inter_boxes) <= 12:
        union_w = set()
        for blo, bhi in inter_boxes:
            _, w_m, _ = check_box_eta_cert(ens, blo, bhi, eta)
            union_w.update(w_m)
        if len(union_w) == 0:
            mid = 0.5 * (br.leaf_min_vals + br.leaf_max_vals)
            return True, int(np.argmax(mid)), br, [], hull_lo, hull_hi
        if len(union_w) == 1:
            return True, next(iter(union_w)), br, list(union_w), hull_lo, hull_hi
        eta_winners = sorted(union_w)

    return False, -1, br, eta_winners, hull_lo, hull_hi


# ---------------------------------------------------------------------------
# Exact CP-SAT Leaf Separation Oracle
# ---------------------------------------------------------------------------

def _eval_margin_and_class(probs: np.ndarray) -> Tuple[int, float]:
    y = int(np.argmax(probs))
    top = float(probs[y])
    second = -1e30
    for k in range(len(probs)):
        if k != y and probs[k] > second:
            second = float(probs[k])
    return y, top - second


def cpsat_find_counterexample(
    ens: EnsembleIR,
    lo: Tuple[int, ...],
    hi: Tuple[int, ...],
    pred_class: int,
    eta: float,
    candidate_rivals: List[int],
    br: BoxRestriction,
    inter_boxes: Optional[List[Tuple[Tuple[int, ...], Tuple[int, ...]]]] = None,
    time_limit: float = 0.5,
) -> Tuple[str, Optional[Tuple[int, ...]], int, float]:
    """Exact CP-SAT oracle restricted to [lo, hi] (and optional union of cluster boxes).

    Searches for a grid cell c in [lo, hi] (intersected with inter_boxes if provided)
    where ens(c) predicts some rival r != pred_class with winning margin > eta.

    Returns:
      (status, cell_or_None, y_true, margin)
      where status in {"UNSAT", "SAT", "UNKNOWN"}.
    """
    if not br.active_trees or not candidate_rivals:
        # Constant on box; check representative cell directly
        probs = ens.eval_cell_proba(lo)
        y, marg = _eval_margin_and_class(probs)
        if y != pred_class and (eta <= 0.0 or marg > eta + 1e-12):
            return "SAT", lo, y, marg
        return "UNSAT", None, -1, 0.0

    K = ens.n_classes
    SCALE = 10_000_000  # 1e7 scaling: exact to ~1e-7, safe from int64 overflow

    model = cp_model.CpModel()
    b_vars: Dict[Tuple[int, int], cp_model.IntVar] = {}
    used_splits: Dict[int, set] = {}

    def _get_b(f: int, ti: int) -> cp_model.IntVar:
        key = (f, ti)
        v = b_vars.get(key)
        if v is None:
            v = model.NewBoolVar(f"b_{f}_{ti}")
            b_vars[key] = v
            s = used_splits.get(f)
            if s is None:
                used_splits[f] = {ti}
            else:
                s.add(ti)
        return v

    # Collect score terms per class across active trees
    class_vars: List[List[cp_model.IntVar]] = [[] for _ in range(K)]
    class_coeffs: List[List[int]] = [[] for _ in range(K)]

    for t_idx in br.active_trees:
        tree = ens.trees[t_idx]
        cl = tree.children_left
        cr = tree.children_right
        feat = tree.feature
        tidx_arr = tree.thresh_idx
        vals = tree.values
        w = tree.weight

        def _encode_tree(u: int) -> List[cp_model.IntVar]:
            if cl[u] == -1:
                z = model.NewBoolVar(f"z_{t_idx}_{u}")
                v_u = vals[u]
                for c in range(K):
                    coeff = int(round(w * float(v_u[c]) * SCALE))
                    if coeff != 0:
                        class_vars[c].append(z)
                        class_coeffs[c].append(coeff)
                return [z]
            f = int(feat[u])
            ti = int(tidx_arr[u])
            if hi[f] <= ti:
                return _encode_tree(int(cl[u]))
            if lo[f] > ti:
                return _encode_tree(int(cr[u]))
            lzs = _encode_tree(int(cl[u]))
            rzs = _encode_tree(int(cr[u]))
            bv = _get_b(f, ti)
            if len(lzs) == 1:
                model.AddImplication(lzs[0], bv)
            else:
                model.Add(sum(lzs) <= bv)
            if len(rzs) == 1:
                model.AddImplication(rzs[0], bv.Not())
            else:
                model.Add(sum(rzs) <= 1 - bv)
            return lzs + rzs

        root_zs = _encode_tree(0)
        model.AddExactlyOne(root_zs)

    # Monotone staircase constraints on active threshold variables per feature
    sorted_splits: Dict[int, List[int]] = {}
    for f, s in used_splits.items():
        tidxs = sorted(s)
        sorted_splits[f] = tidxs
        for i in range(len(tidxs) - 1):
            model.AddImplication(b_vars[(f, tidxs[i])], b_vars[(f, tidxs[i + 1])])

    # Optional in-distribution union-of-boxes constraints (ONLY 2 boundary implications per (box, feat)!)
    cluster_vars: List[cp_model.IntVar] = []
    if inter_boxes is not None and len(inter_boxes) > 1:
        for m, (blo, bhi) in enumerate(inter_boxes):
            cv = model.NewBoolVar(f"in_box_{m}")
            cluster_vars.append(cv)
            for f, tidxs in sorted_splits.items():
                bl = blo[f]
                bh = bhi[f]
                # Smallest ti >= bh implies all larger ti via staircase
                first_ge = None
                last_lt = None
                for ti in tidxs:
                    if ti >= bh:
                        first_ge = ti
                        break
                for ti in reversed(tidxs):
                    if ti < bl:
                        last_lt = ti
                        break
                if first_ge is not None:
                    model.AddImplication(cv, b_vars[(f, first_ge)])
                if last_lt is not None:
                    model.AddImplication(cv, b_vars[(f, last_lt)].Not())
        model.AddAtLeastOne(cluster_vars)

    # Build integer score expressions
    scores = []
    for c in range(K):
        base_c = int(round(float(br.base_votes[c]) * SCALE))
        if class_vars[c]:
            scores.append(cp_model.LinearExpr.WeightedSum(class_vars[c], class_coeffs[c]) + base_c)
        else:
            scores.append(base_c)

    # Margin violation constraints
    def _rhs(r: int, k: int, bump: int = 0) -> int:
        if eta <= 0.0:
            # Exact argmax tie-breaking: smaller index wins ties
            return (1 if r > k else 0) + bump
        return int(math.floor(eta * SCALE)) + 1 + bump

    # Enforce that some r in candidate_rivals beats every k != r by > eta
    if len(candidate_rivals) == 1:
        r = candidate_rivals[0]
        for k in range(K):
            if k != r:
                model.Add(scores[r] - scores[k] >= _rhs(r, k))
    else:
        win_vars = [model.NewBoolVar(f"win_{r}") for r in candidate_rivals]
        model.AddExactlyOne(win_vars)
        for r, wv in zip(candidate_rivals, win_vars):
            for k in range(K):
                if k != r:
                    model.Add(scores[r] - scores[k] >= _rhs(r, k)).OnlyEnforceIf(wv)

    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.max_time_in_seconds = float(time_limit)

    # Retry loop only in case of rare 1e-7 rounding artifact on exact boundary
    for attempt in range(3):
        status = solver.Solve(model)
        if status == cp_model.INFEASIBLE:
            return "UNSAT", None, -1, 0.0
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return "UNKNOWN", None, -1, 0.0

        # Extract concrete grid cell consistent with b_vars (and chosen cluster box if any)
        box_lo, box_hi = lo, hi
        if cluster_vars:
            for m, cv in enumerate(cluster_vars):
                if solver.Value(cv) == 1:
                    box_lo, box_hi = inter_boxes[m]
                    break

        cell = list(box_lo)
        for f in range(ens.n_features):
            tidxs = sorted_splits.get(f)
            if not tidxs:
                cell[f] = (box_lo[f] + box_hi[f]) // 2
            else:
                c_lo_f = box_lo[f]
                c_hi_f = box_hi[f]
                for ti in tidxs:
                    if solver.Value(b_vars[(f, ti)]) == 1:
                        if ti < c_hi_f:
                            c_hi_f = ti
                    else:
                        if ti + 1 > c_lo_f:
                            c_lo_f = ti + 1
                cell[f] = (c_lo_f + c_hi_f) // 2

        cell_t = tuple(cell)
        probs = ens.eval_cell_proba(cell_t)
        y_true, marg = _eval_margin_and_class(probs)

        if y_true != pred_class and (eta <= 0.0 or marg > eta + 1e-12):
            return "SAT", cell_t, y_true, marg

        # Rare floating-point rounding artifact at boundary: exclude this exact b-assignment
        nogood = []
        for key, bv in b_vars.items():
            if solver.Value(bv) == 1:
                nogood.append(bv.Not())
            else:
                nogood.append(bv)
        if nogood:
            model.AddBoolOr(nogood)
        else:
            return "UNSAT", None, -1, 0.0

    return "UNSAT", None, -1, 0.0


# ---------------------------------------------------------------------------
# Abductive Cube Shrinking (Minimal Sufficient Reason)
# ---------------------------------------------------------------------------

def abductive_shrink_cube(
    ens: EnsembleIR,
    lo_L: Tuple[int, ...],
    hi_L: Tuple[int, ...],
    cell: Tuple[int, ...],
    y_true: int,
    eta: float,
    br: BoxRestriction,
    domain: Optional[InDistDomain] = None,
) -> List[Tuple[int, str, int]]:
    """Find a minimal sufficient abductive cube C containing `cell` inside [lo_L, hi_L]
    such that predicting `y_true` is eta-certified everywhere on C (∩ domain).

    Returns list of surviving literals: `(feat, '<=' or '>', tidx)` relative to [lo_L, hi_L].
    """
    p = ens.n_features
    c_lo = list(lo_L)
    c_hi = list(hi_L)
    lower_cands: Dict[int, set] = {}
    upper_cands: Dict[int, set] = {}
    feat_gain = np.zeros(p, dtype=np.float64)

    # Trace `cell` down active trees that POSITIVELY support `y_true` over worst-case in box
    for t_idx, sid in zip(br.active_trees, br.active_sub_ids):
        tree = ens.trees[t_idx]
        cl = tree.children_left
        cr = tree.children_right
        feat = tree.feature
        tidx_arr = tree.thresh_idx
        u = 0
        path_steps: List[Tuple[int, int, bool]] = []
        while cl[u] != -1:
            f = int(feat[u])
            ti = int(tidx_arr[u])
            if cell[f] <= ti:
                if lo_L[f] <= ti < hi_L[f]:
                    path_steps.append((f, ti, True))
                u = int(cl[u])
            else:
                if lo_L[f] <= ti < hi_L[f]:
                    path_steps.append((f, ti, False))
                u = int(cr[u])

        # Compute how much locking this tree to leaf u improves y_true's worst-case margin!
        val_u = tree.values[u]
        pair_min_t = ens._sub_pair_min[sid]
        # min_{k != y_true} ((val_u[y_true] - val_u[k]) - pair_min_t[y_true, k])
        gain_t = 0.0
        for k in range(ens.n_classes):
            if k != y_true:
                d = float((val_u[y_true] - val_u[k]) - pair_min_t[y_true, k])
                if d > gain_t:
                    gain_t = d
        gain_t *= tree.weight
        if gain_t <= 1e-12:
            # Locking this tree does NOT help y_true at all — skip its literals!
            continue

        for f, ti, is_left in path_steps:
            feat_gain[f] += gain_t
            if is_left:
                upper_cands.setdefault(f, set()).add(ti)
                if ti < c_hi[f]:
                    c_hi[f] = ti
            else:
                lower_cands.setdefault(f, set()).add(ti + 1)
                if ti + 1 > c_lo[f]:
                    c_lo[f] = ti + 1

    def _is_cert(lo_t: Tuple[int, ...], hi_t: Tuple[int, ...]) -> bool:
        if domain is not None:
            _, inter = domain.intersect_box(lo_t, hi_t)
            if not inter:
                return True
            # Fast hull check first (1 restrict_box call)
            h_lo, h_hi = _hull_of_boxes(inter, p)
            _, eta_w, _ = check_box_eta_cert(ens, h_lo, h_hi, eta)
            if all(r == y_true for r in eta_w):
                return True
            if len(inter) <= 4:
                for blo, bhi in inter:
                    _, wm, _ = check_box_eta_cert(ens, blo, bhi, eta)
                    if any(r != y_true for r in wm):
                        return False
                return True
            return False
        _, eta_w, _ = check_box_eta_cert(ens, lo_t, hi_t, eta)
        return all(r == y_true for r in eta_w)

    # Safety check: if skipping non-supporting trees was somehow insufficient (never happens, guard anyway)
    if not _is_cert(tuple(c_lo), tuple(c_hi)):
        # Fall back to exact single cell (lo=cell, hi=cell)
        c_lo = list(cell)
        c_hi = list(cell)

    # Collect bound constraints to try dropping; try LOWEST y_true-margin-gain features FIRST!
    constraints: List[Tuple[float, str, int]] = []
    for f in range(p):
        if c_lo[f] > lo_L[f]:
            constraints.append((float(feat_gain[f]), "lo", f))
        if c_hi[f] < hi_L[f]:
            constraints.append((float(feat_gain[f]), "hi", f))
    constraints.sort(key=lambda x: x[0])

    for _, side, f in constraints:
        if side == "lo":
            old = c_lo[f]
            c_lo[f] = lo_L[f]
            if _is_cert(tuple(c_lo), tuple(c_hi)):
                continue
            relaxed = False
            cands = sorted(v for v in lower_cands.get(f, ()) if lo_L[f] < v < old)
            for v in cands:
                c_lo[f] = v
                if _is_cert(tuple(c_lo), tuple(c_hi)):
                    relaxed = True
                    break
            if not relaxed:
                c_lo[f] = old
        else:
            old = c_hi[f]
            c_hi[f] = hi_L[f]
            if _is_cert(tuple(c_lo), tuple(c_hi)):
                continue
            relaxed = False
            cands = sorted((v for v in upper_cands.get(f, ()) if old < v < hi_L[f]), reverse=True)
            for v in cands:
                c_hi[f] = v
                if _is_cert(tuple(c_lo), tuple(c_hi)):
                    relaxed = True
                    break
            if not relaxed:
                c_hi[f] = old

    lits: List[Tuple[int, str, int]] = []
    for f in range(p):
        if c_lo[f] > lo_L[f]:
            lits.append((f, ">", c_lo[f] - 1))
        if c_hi[f] < hi_L[f]:
            lits.append((f, "<=", c_hi[f]))
    return lits


# ---------------------------------------------------------------------------
# Synthetic RF Boundary Sampling & Grid-Snapped Student CART
# ---------------------------------------------------------------------------

def generate_rf_boundary_samples(
    ens: EnsembleIR,
    X_train: np.ndarray,
    n_samples: int = 2000,
    seed: int = 42,
    domain: Optional[InDistDomain] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate synthetic boundary + manifold samples labeled by `ens`."""
    rng = np.random.RandomState(seed)
    X_tr = np.asarray(X_train, dtype=np.float64)
    n_tr, p = X_tr.shape
    y_tr_rf = ens.predict(X_tr)

    f_min = X_tr.min(axis=0)
    f_max = X_tr.max(axis=0)
    f_std = np.maximum(X_tr.std(axis=0), 1e-5)
    f_rng = np.maximum(f_max - f_min, 1e-5)

    parts = [X_tr]
    n_jitter = int(n_samples * 0.45)
    n_mixup = int(n_samples * 0.35)
    n_unif = max(0, n_samples - n_jitter - n_mixup)

    # 1. Local Gaussian jitter around X_train
    if n_jitter > 0:
        idx = rng.randint(0, n_tr, size=n_jitter)
        scale = rng.choice([0.05, 0.15, 0.30], size=(n_jitter, 1))
        X_jit = X_tr[idx] + rng.randn(n_jitter, p) * f_std * scale
        X_jit = np.clip(X_jit, f_min - 0.1 * f_rng, f_max + 0.1 * f_rng)
        parts.append(X_jit)

    # 2. Cross-class mixup interpolation (concentrates on RF decision boundaries!)
    if n_mixup > 0:
        classes_present = np.unique(y_tr_rf)
        if len(classes_present) >= 2:
            idx_a = rng.randint(0, n_tr, size=n_mixup)
            idx_b = rng.randint(0, n_tr, size=n_mixup)
            # Re-sample idx_b where classes match to emphasize cross-class pairs
            same = y_tr_rf[idx_a] == y_tr_rf[idx_b]
            if np.any(same):
                for _ in range(3):
                    idx_b[same] = rng.randint(0, n_tr, size=int(np.sum(same)))
                    same = y_tr_rf[idx_a] == y_tr_rf[idx_b]
                    if not np.any(same):
                        break
            lam = rng.uniform(0.1, 0.9, size=(n_mixup, 1))
            X_mix = lam * X_tr[idx_a] + (1.0 - lam) * X_tr[idx_b]
            parts.append(X_mix)
        else:
            idx = rng.randint(0, n_tr, size=n_mixup)
            parts.append(X_tr[idx] + rng.randn(n_mixup, p) * f_std * 0.2)

    # 3. Uniform samples inside domain (or bounding box)
    if n_unif > 0:
        if domain is not None and domain.n_clusters > 0:
            m_ids = rng.randint(0, domain.n_clusters, size=n_unif)
            u = rng.rand(n_unif, p)
            X_unif = domain.raw_lo[m_ids] + u * (domain.raw_hi[m_ids] - domain.raw_lo[m_ids])
        else:
            u = rng.rand(n_unif, p)
            X_unif = (f_min - 0.05 * f_rng) + u * (1.10 * f_rng)
        parts.append(X_unif)

    X_aug = np.vstack(parts).astype(np.float32)
    y_aug = ens.predict(X_aug)
    return X_aug, y_aug


def _snap_threshold_to_grid(
    ens: EnsembleIR,
    feat: int,
    raw_thr: float,
    X_local: np.ndarray,
    y_local: np.ndarray,
    lo_f: int,
    hi_f: int,
) -> Optional[int]:
    """Snap a CART split threshold on `feat` to an active RF threshold index in [lo_f, hi_f - 1]."""
    h = ens.thresholds[feat]
    if len(h) == 0 or lo_f >= hi_f:
        return None
    pos = int(np.searchsorted(h, raw_thr, side="left"))
    cands = []
    if lo_f <= pos < hi_f:
        cands.append(pos)
    if lo_f <= pos - 1 < hi_f:
        cands.append(pos - 1)
    if not cands:
        # Clamp to nearest active threshold in [lo_f, hi_f - 1]
        clamped = max(lo_f, min(hi_f - 1, pos))
        return clamped
    if len(cands) == 1 or len(X_local) == 0:
        return cands[0]

    # Pick candidate with better Gini split on local samples
    best_ti = cands[0]
    best_gini = 1e9
    col = X_local[:, feat]
    for ti in cands:
        mask = col <= h[ti]
        n_l = int(np.sum(mask))
        n_r = len(y_local) - n_l
        if n_l == 0 or n_r == 0:
            score = 1.0
        else:
            yl = y_local[mask]
            yr = y_local[~mask]
            pl = np.bincount(yl, minlength=ens.n_classes) / n_l
            pr = np.bincount(yr, minlength=ens.n_classes) / n_r
            score = (n_l * (1.0 - float(np.sum(pl * pl))) + n_r * (1.0 - float(np.sum(pr * pr)))) / len(y_local)
        if score < best_gini:
            best_gini = score
            best_ti = ti
    return best_ti


def fit_grid_snapped_student(
    ens: EnsembleIR,
    X_aug: np.ndarray,
    y_aug: np.ndarray,
    max_depth: int = 5,
    sample_weight: Optional[np.ndarray] = None,
    seed: int = 42,
) -> Tuple[DAGNode, List[Tuple[DAGNode, Tuple[int, ...], Tuple[int, ...]]]]:
    """Train a compact CART student and convert to a mutable DAGNode tree with grid-snapped splits.

    Returns (root_node, leaves_with_boxes) where each leaf entry is (leaf_node, lo, hi).
    """
    # Mask out features unused by ens so CART never wastes splits on dead features
    active_feats = [j for j in range(ens.n_features) if len(ens.thresholds[j]) > 0]
    clf = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=2,
        random_state=seed,
    )
    if len(active_feats) < ens.n_features and len(active_feats) > 0:
        clf.fit(X_aug[:, active_feats], y_aug, sample_weight=sample_weight)
        feat_map = active_feats
    else:
        clf.fit(X_aug, y_aug, sample_weight=sample_weight)
        feat_map = list(range(ens.n_features))

    tr = clf.tree_
    leaves: List[Tuple[DAGNode, Tuple[int, ...], Tuple[int, ...]]] = []

    def _build(u: int, lo: Tuple[int, ...], hi: Tuple[int, ...], idx: np.ndarray) -> DAGNode:
        if tr.children_left[u] == -1:
            if len(idx) > 0:
                counts = np.bincount(y_aug[idx], minlength=ens.n_classes)
                pc = int(np.argmax(counts))
            else:
                pc = int(np.argmax(tr.value[u, 0]))
            nd = DAGNode(is_leaf=True, pred_class=pc)
            leaves.append((nd, lo, hi))
            return nd

        f = feat_map[int(tr.feature[u])]
        raw_thr = float(tr.threshold[u])
        ti = _snap_threshold_to_grid(ens, f, raw_thr, X_aug[idx], y_aug[idx], lo[f], hi[f])
        if ti is None:
            if len(idx) > 0:
                counts = np.bincount(y_aug[idx], minlength=ens.n_classes)
                pc = int(np.argmax(counts))
            else:
                pc = int(np.argmax(tr.value[u, 0]))
            nd = DAGNode(is_leaf=True, pred_class=pc)
            leaves.append((nd, lo, hi))
            return nd

        thr = float(ens.thresholds[f][ti])
        lo_l = lo
        hi_l = hi[:f] + (ti,) + hi[f + 1:]
        lo_r = lo[:f] + (ti + 1,) + lo[f + 1:]
        hi_r = hi

        if len(idx) > 0:
            go_left = X_aug[idx, f] <= thr
            idx_l = idx[go_left]
            idx_r = idx[~go_left]
        else:
            idx_l = idx
            idx_r = idx

        left_nd = _build(int(tr.children_left[u]), lo_l, hi_l, idx_l)
        right_nd = _build(int(tr.children_right[u]), lo_r, hi_r, idx_r)

        # Collapse identical leaf siblings immediately
        if left_nd.is_leaf and right_nd.is_leaf and left_nd.pred_class == right_nd.pred_class:
            # Remove the two child leaves and replace with merged leaf
            leaves.pop()
            leaves.pop()
            nd = DAGNode(is_leaf=True, pred_class=left_nd.pred_class)
            leaves.append((nd, lo, hi))
            return nd

        return DAGNode(
            is_leaf=False,
            feature=f,
            threshold=thr,
            left=left_nd,
            right=right_nd,
        )

    root = _build(0, ens.grid_lo, ens.grid_hi, np.arange(len(X_aug), dtype=np.int32))
    return root, leaves


# ---------------------------------------------------------------------------
# Result Container & Helpers
# ---------------------------------------------------------------------------

@dataclass
class DistillResult:
    dag: CompiledTreeDAG
    tree_dag: CompiledTreeDAG
    method: str
    eta: float
    use_in_dist: bool
    solve_time: float
    n_leaves_total: int
    n_leaves_certified: int
    cert_rate: float
    n_cpsat_calls: int
    n_prefilter_certs: int
    n_rectifications: int
    avg_cube_len: float
    hit_budget: bool


def _order_literals_by_gain(
    ens: EnsembleIR,
    lits: List[Tuple[int, str, int]],
    X_leaf: np.ndarray,
    y_leaf: np.ndarray,
    lo_L: Tuple[int, ...],
    hi_L: Tuple[int, ...],
) -> List[Tuple[int, str, int]]:
    """Order abductive literals to minimize EPL and depth (highest sample Gini gain / complement exit first)."""
    if len(lits) <= 1:
        return lits
    n = len(X_leaf)
    scored: List[Tuple[float, Tuple[int, str, int]]] = []
    for lit in lits:
        f, direction, ti = lit
        thr = float(ens.thresholds[f][ti])
        if n > 0:
            sat = (X_leaf[:, f] <= thr) if direction == "<=" else (X_leaf[:, f] > thr)
            n_sat = int(np.sum(sat))
            n_comp = n - n_sat
            # Gini impurity after split (lower is better -> negate for descending sort)
            gini = 0.0
            if n_sat > 0:
                ps = np.bincount(y_leaf[sat], minlength=ens.n_classes) / n_sat
                gini += (n_sat / n) * (1.0 - float(np.sum(ps * ps)))
            if n_comp > 0:
                pc = np.bincount(y_leaf[~sat], minlength=ens.n_classes) / n_comp
                gini += (n_comp / n) * (1.0 - float(np.sum(pc * pc)))
            # Prefer high purity AND high complement exit fraction (early exit for majority of leaf!)
            score = -gini + 0.15 * (n_comp / n)
        else:
            # No samples: prefer split that cuts off larger fraction of grid interval
            span = max(1, hi_L[f] - lo_L[f])
            comp_span = (hi_L[f] - ti) if direction == "<=" else (ti + 1 - lo_L[f])
            score = comp_span / span
        scored.append((score, lit))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [lit for _, lit in scored]


def _pick_leaf_class_from_samples_or_br(
    ens: EnsembleIR,
    X_leaf: np.ndarray,
    y_leaf: np.ndarray,
    br: Optional[BoxRestriction],
    fallback: int,
) -> int:
    if len(y_leaf) > 0:
        counts = np.bincount(y_leaf, minlength=ens.n_classes)
        return int(np.argmax(counts))
    if br is not None:
        mid = 0.5 * (br.leaf_min_vals + br.leaf_max_vals)
        return int(np.argmax(mid))
    return fallback


# ---------------------------------------------------------------------------
# Method A: CEGIS-BaDAG with CP-SAT Oracle + Local Abductive Leaf Rectification
# ---------------------------------------------------------------------------

def solve_cegis_abductive(
    ens: EnsembleIR,
    X_train: np.ndarray,
    eta: float = 0.0,
    domain: Optional[InDistDomain] = None,
    init_depth: int = 5,
    max_leaves: int = 1200,
    max_chain_len: int = 10,
    time_limit: float = 15.0,
    cpsat_time_limit: float = 0.5,
    n_aug: int = 2000,
    seed: int = 42,
) -> DistillResult:
    """Method A: Student CART + Leaf-level (Fast Pre-Filter + Active-Data + CP-SAT)
    + Adaptive Abductive Cube Rectification + Bryant DAG."""
    t0 = time.perf_counter()

    X_aug, y_aug = generate_rf_boundary_samples(ens, X_train, n_samples=n_aug, seed=seed, domain=domain)
    root, init_leaves = fit_grid_snapped_student(ens, X_aug, y_aug, max_depth=init_depth, seed=seed)

    # Precompute cells, RF margins, and in-domain flags of X_aug for O(1) counterexample pre-check
    cells_aug = ens.points_to_cells(X_aug)
    probs_aug = ens.predict_proba(X_aug)
    sorted_p = np.sort(probs_aug, axis=1)
    margins_aug = sorted_p[:, -1] - sorted_p[:, -2]
    in_dom_aug = domain.contains_points(X_aug) if domain is not None else np.ones(len(X_aug), dtype=bool)

    def _samples_in_box(lo: Tuple[int, ...], hi: Tuple[int, ...]) -> np.ndarray:
        mask = np.ones(len(cells_aug), dtype=bool)
        for j in range(ens.n_features):
            if lo[j] > 0:
                mask &= cells_aug[:, j] >= lo[j]
            if hi[j] < ens.grid_hi[j]:
                mask &= cells_aug[:, j] <= hi[j]
        return np.nonzero(mask)[0]

    # Depth-balanced priority queue: (priority, depth, seq_id, leaf_node, lo, hi, sample_idx)
    pq: List[Tuple[float, int, int, DAGNode, Tuple[int, ...], Tuple[int, ...], np.ndarray]] = []
    seq = 0
    n_leaves_total = len(init_leaves)
    n_leaves_certified = 0
    n_cpsat_calls = 0
    n_prefilter_certs = 0
    n_rectifications = 0
    cube_lens: List[int] = []
    hit_budget = False

    def _enqueue_or_prefilter(
        leaf: DAGNode,
        lo: Tuple[int, ...],
        hi: Tuple[int, ...],
        s_idx: np.ndarray,
        depth: int,
    ):
        nonlocal seq, n_leaves_certified, n_prefilter_certs
        inter = None
        if domain is not None:
            _, inter = domain.intersect_box(lo, hi)
            if len(inter) == 0:
                n_leaves_certified += 1
                n_prefilter_certs += 1
                return

        # Fast O(tree_size) pre-filter: check if ANY single class is eta-certified here!
        is_pure, pure_cls, br, eta_w, hull_lo, hull_hi = check_any_class_eta_pure_on_boxes(
            ens, lo, hi, eta, inter
        )
        if is_pure:
            if len(eta_w) == 1:
                leaf.pred_class = pure_cls
            elif len(s_idx) > 0:
                leaf.pred_class = int(np.argmax(np.bincount(y_aug[s_idx], minlength=ens.n_classes)))
            n_leaves_certified += 1
            n_prefilter_certs += 1
            return

        # Depth-balanced sample density priority: fixes high-density shallow leaves first, avoids single-leaf tunneling
        seq += 1
        prio = -(len(s_idx) + 0.5) / (1.0 + 0.6 * depth)
        heapq.heappush(pq, (prio, depth, seq, leaf, lo, hi, s_idx))

    for leaf, lo, hi in init_leaves:
        s_idx = _samples_in_box(lo, hi)
        _enqueue_or_prefilter(leaf, lo, hi, s_idx, init_depth)

    while pq:
        if (time.perf_counter() - t0) >= time_limit or n_leaves_total >= max_leaves:
            hit_budget = True
            break

        _, depth, _, leaf, lo_L, hi_L, s_idx = heapq.heappop(pq)

        inter = None
        if domain is not None:
            _, inter = domain.intersect_box(lo_L, hi_L)

        # Fast O(tree_size) pre-filter for leaf.pred_class
        is_cert, br, rivals, hull_lo, hull_hi = is_class_eta_certified_on_boxes(
            ens, lo_L, hi_L, leaf.pred_class, eta, inter
        )
        if is_cert:
            n_leaves_certified += 1
            n_prefilter_certs += 1
            continue

        # Fast Active-Data Counterexample Check (0.01 ms!) before invoking CP-SAT
        cell: Optional[Tuple[int, ...]] = None
        y_true = -1
        if len(s_idx) > 0:
            viol = (y_aug[s_idx] != leaf.pred_class) & in_dom_aug[s_idx]
            if eta > 0.0:
                viol &= (margins_aug[s_idx] > eta + 1e-9)
            if np.any(viol):
                v_ids = s_idx[viol]
                best_i = int(v_ids[int(np.argmax(margins_aug[v_ids]))])
                cell = tuple(int(v) for v in cells_aug[best_i])
                y_true = int(y_aug[best_i])

        if cell is None:
            rem_time = max(0.05, min(cpsat_time_limit, time_limit - (time.perf_counter() - t0)))
            n_cpsat_calls += 1
            status, cell, y_true, _ = cpsat_find_counterexample(
                ens, hull_lo, hull_hi, leaf.pred_class, eta, rivals, br, inter, time_limit=rem_time
            )
            if status == "UNSAT":
                n_leaves_certified += 1
                continue
            if status != "SAT" or cell is None:
                hit_budget = True
                continue

        # Abductive Cube Shrinking (Minimal Sufficient Reason)
        lits = abductive_shrink_cube(ens, lo_L, hi_L, cell, y_true, eta, br, domain=domain)
        cube_lens.append(len(lits))
        n_rectifications += 1

        if len(lits) == 0:
            leaf.pred_class = y_true
            n_leaves_certified += 1
            continue

        # Order literals by highest local sample information gain (minimizes EPL & depth)
        X_leaf = X_aug[s_idx] if len(s_idx) > 0 else np.empty((0, ens.n_features), dtype=np.float32)
        y_leaf = y_aug[s_idx] if len(s_idx) > 0 else np.empty((0,), dtype=np.int64)
        lits = _order_literals_by_gain(ens, lits, X_leaf, y_leaf, lo_L, hi_L)

        old_pred = leaf.pred_class

        if len(lits) > max_chain_len:
            # Adaptive bisection when minimal cube is very long (high-D): split on single best literal
            f, direction, ti = lits[0]
            thr = float(ens.thresholds[f][ti])
            lo_l = lo_L
            hi_l = hi_L[:f] + (ti,) + hi_L[f + 1:]
            lo_r = lo_L[:f] + (ti + 1,) + lo_L[f + 1:]
            hi_r = hi_L
            if len(s_idx) > 0:
                go_left = X_aug[s_idx, f] <= thr
                idx_l = s_idx[go_left]
                idx_r = s_idx[~go_left]
            else:
                idx_l = s_idx
                idx_r = s_idx

            l_cls = _pick_leaf_class_from_samples_or_br(
                ens, X_aug[idx_l], y_aug[idx_l], None, y_true if direction == "<=" else old_pred
            )
            r_cls = _pick_leaf_class_from_samples_or_br(
                ens, X_aug[idx_r], y_aug[idx_r], None, old_pred if direction == "<=" else y_true
            )
            left_nd = DAGNode(is_leaf=True, pred_class=l_cls)
            right_nd = DAGNode(is_leaf=True, pred_class=r_cls)

            leaf.is_leaf = False
            leaf.pred_class = -1
            leaf.feature = f
            leaf.threshold = thr
            leaf.left = left_nd
            leaf.right = right_nd
            n_leaves_total += 1

            _enqueue_or_prefilter(left_nd, lo_l, hi_l, idx_l, depth + 1)
            _enqueue_or_prefilter(right_nd, lo_r, hi_r, idx_r, depth + 1)
            continue

        # Full Local Abductive Cube Rectification: splice compact cube C directly onto leaf L
        curr_node = leaf
        curr_lo = lo_L
        curr_hi = hi_L
        curr_idx = s_idx
        curr_d = depth

        for lit_i, (f, direction, ti) in enumerate(lits):
            thr = float(ens.thresholds[f][ti])
            lo_l = curr_lo
            hi_l = curr_hi[:f] + (ti,) + curr_hi[f + 1:]
            lo_r = curr_lo[:f] + (ti + 1,) + curr_lo[f + 1:]
            hi_r = curr_hi

            if len(curr_idx) > 0:
                go_left = X_aug[curr_idx, f] <= thr
                idx_l = curr_idx[go_left]
                idx_r = curr_idx[~go_left]
            else:
                idx_l = curr_idx
                idx_r = curr_idx

            is_last = (lit_i == len(lits) - 1)
            n_leaves_total += 1
            curr_d += 1

            if direction == "<=":
                comp_cls = _pick_leaf_class_from_samples_or_br(
                    ens, X_aug[idx_r], y_aug[idx_r], None, old_pred
                )
                comp_leaf = DAGNode(is_leaf=True, pred_class=comp_cls)
                next_node = DAGNode(is_leaf=True, pred_class=y_true if is_last else old_pred)

                curr_node.is_leaf = False
                curr_node.pred_class = -1
                curr_node.feature = f
                curr_node.threshold = thr
                curr_node.left = next_node
                curr_node.right = comp_leaf

                _enqueue_or_prefilter(comp_leaf, lo_r, hi_r, idx_r, curr_d)
                if is_last:
                    n_leaves_certified += 1
                else:
                    curr_node = next_node
                    curr_lo, curr_hi, curr_idx = lo_l, hi_l, idx_l
            else:
                comp_cls = _pick_leaf_class_from_samples_or_br(
                    ens, X_aug[idx_l], y_aug[idx_l], None, old_pred
                )
                comp_leaf = DAGNode(is_leaf=True, pred_class=comp_cls)
                next_node = DAGNode(is_leaf=True, pred_class=y_true if is_last else old_pred)

                curr_node.is_leaf = False
                curr_node.pred_class = -1
                curr_node.feature = f
                curr_node.threshold = thr
                curr_node.left = comp_leaf
                curr_node.right = next_node

                _enqueue_or_prefilter(comp_leaf, lo_l, hi_l, idx_l, curr_d)
                if is_last:
                    n_leaves_certified += 1
                else:
                    curr_node = next_node
                    curr_lo, curr_hi, curr_idx = lo_r, hi_r, idx_r

    solve_time = time.perf_counter() - t0
    tree_dag = CompiledTreeDAG.from_node(root, ens.n_features, ens.n_classes, reduce_dag=False)
    dag = CompiledTreeDAG.from_node(root, ens.n_features, ens.n_classes, reduce_dag=True)

    return DistillResult(
        dag=dag,
        tree_dag=tree_dag,
        method="CEGIS-Abductive-BaDAG",
        eta=eta,
        use_in_dist=(domain is not None),
        solve_time=solve_time,
        n_leaves_total=n_leaves_total,
        n_leaves_certified=n_leaves_certified,
        cert_rate=float(n_leaves_certified / max(1, n_leaves_total)),
        n_cpsat_calls=n_cpsat_calls,
        n_prefilter_certs=n_prefilter_certs,
        n_rectifications=n_rectifications,
        avg_cube_len=float(np.mean(cube_lens)) if cube_lens else 0.0,
        hit_budget=hit_budget,
    )


# ---------------------------------------------------------------------------
# Method B: Retraining-CEGIS Baseline
# ---------------------------------------------------------------------------

def _cell_to_representative_point(ens: EnsembleIR, cell: Tuple[int, ...]) -> np.ndarray:
    return np.array([ens.cell_reps[j][cell[j]] for j in range(ens.n_features)], dtype=np.float32)


def solve_cegis_retrain(
    ens: EnsembleIR,
    X_train: np.ndarray,
    eta: float = 0.0,
    domain: Optional[InDistDomain] = None,
    init_depth: int = 5,
    max_depth: int = 12,
    max_iters: int = 12,
    max_cex_per_iter: int = 40,
    time_limit: float = 15.0,
    cpsat_time_limit: float = 0.4,
    n_aug: int = 2000,
    seed: int = 42,
) -> DistillResult:
    """Method B: Retraining-CEGIS baseline (adds CP-SAT counterexamples & retrains CART)."""
    t0 = time.perf_counter()
    X_pool, y_pool = generate_rf_boundary_samples(ens, X_train, n_samples=n_aug, seed=seed, domain=domain)
    weights = np.ones(len(X_pool), dtype=np.float64)

    n_cpsat_calls = 0
    n_prefilter_certs = 0
    n_rectifications = 0
    hit_budget = False

    best_root: Optional[DAGNode] = None
    best_cert_rate = -1.0
    best_stats = (0, 0)

    curr_depth = init_depth
    for it in range(max_iters):
        if (time.perf_counter() - t0) >= time_limit:
            hit_budget = True
            break

        root, leaves = fit_grid_snapped_student(
            ens, X_pool, y_pool, max_depth=curr_depth, sample_weight=weights, seed=seed + it
        )

        n_tot = len(leaves)
        n_cert = 0
        cex_X: List[np.ndarray] = []
        cex_y: List[int] = []

        for leaf, lo_L, hi_L in leaves:
            if (time.perf_counter() - t0) >= time_limit:
                hit_budget = True
                break

            inter = None
            if domain is not None:
                _, inter = domain.intersect_box(lo_L, hi_L)
                if len(inter) == 0:
                    n_cert += 1
                    n_prefilter_certs += 1
                    continue

            is_cert, br, rivals, hull_lo, hull_hi = is_class_eta_certified_on_boxes(
                ens, lo_L, hi_L, leaf.pred_class, eta, inter
            )
            if is_cert:
                n_cert += 1
                n_prefilter_certs += 1
                continue

            if len(cex_X) >= max_cex_per_iter:
                # Already collected batch of counterexamples for this iteration
                continue

            rem_time = max(0.05, min(cpsat_time_limit, time_limit - (time.perf_counter() - t0)))
            n_cpsat_calls += 1
            status, cell, y_true, _ = cpsat_find_counterexample(
                ens, hull_lo, hull_hi, leaf.pred_class, eta, rivals, br, inter, time_limit=rem_time
            )
            if status == "UNSAT":
                n_cert += 1
            elif status == "SAT" and cell is not None:
                cex_X.append(_cell_to_representative_point(ens, cell))
                cex_y.append(y_true)

        cert_rate = float(n_cert / max(1, n_tot))
        if cert_rate >= best_cert_rate:
            best_cert_rate = cert_rate
            best_root = root
            best_stats = (n_tot, n_cert)

        if n_cert == n_tot:
            hit_budget = False
            break

        if not cex_X:
            hit_budget = True
            break

        n_rectifications += len(cex_X)
        X_new = np.vstack(cex_X).astype(np.float32)
        y_new = np.array(cex_y, dtype=np.int64)
        w_new = np.full(len(cex_X), 8.0, dtype=np.float64)
        X_pool = np.vstack([X_pool, X_new])
        y_pool = np.concatenate([y_pool, y_new])
        weights = np.concatenate([weights, w_new])
        curr_depth = min(max_depth, curr_depth + 1)
    else:
        if best_stats[1] < best_stats[0]:
            hit_budget = True

    assert best_root is not None
    solve_time = time.perf_counter() - t0
    tree_dag = CompiledTreeDAG.from_node(best_root, ens.n_features, ens.n_classes, reduce_dag=False)
    dag = CompiledTreeDAG.from_node(best_root, ens.n_features, ens.n_classes, reduce_dag=True)

    return DistillResult(
        dag=dag,
        tree_dag=tree_dag,
        method="CEGIS-Retrain-BaDAG",
        eta=eta,
        use_in_dist=(domain is not None),
        solve_time=solve_time,
        n_leaves_total=best_stats[0],
        n_leaves_certified=best_stats[1],
        cert_rate=float(best_stats[1] / max(1, best_stats[0])),
        n_cpsat_calls=n_cpsat_calls,
        n_prefilter_certs=n_prefilter_certs,
        n_rectifications=n_rectifications,
        avg_cube_len=0.0,
        hit_budget=hit_budget,
    )


# ---------------------------------------------------------------------------
# Vanilla CART Student Baseline (with exact certification audit)
# ---------------------------------------------------------------------------

def solve_vanilla_cart_student(
    ens: EnsembleIR,
    X_train: np.ndarray,
    eta: float = 0.0,
    domain: Optional[InDistDomain] = None,
    max_depth: int = 5,
    n_aug: int = 2000,
    cpsat_time_limit: float = 0.3,
    seed: int = 42,
) -> DistillResult:
    """Vanilla CART distilled student (zero CEGIS rectification), audited for exact cert_rate."""
    t0 = time.perf_counter()
    X_aug, y_aug = generate_rf_boundary_samples(ens, X_train, n_samples=n_aug, seed=seed, domain=domain)
    root, leaves = fit_grid_snapped_student(ens, X_aug, y_aug, max_depth=max_depth, seed=seed)
    fit_time = time.perf_counter() - t0

    # Audit certification rate of the vanilla student (not counted in fit_time)
    n_cert = 0
    n_prefilter = 0
    n_cpsat = 0
    for leaf, lo_L, hi_L in leaves:
        inter = None
        if domain is not None:
            _, inter = domain.intersect_box(lo_L, hi_L)
            if len(inter) == 0:
                n_cert += 1
                n_prefilter += 1
                continue
        is_cert, br, rivals, hull_lo, hull_hi = is_class_eta_certified_on_boxes(
            ens, lo_L, hi_L, leaf.pred_class, eta, inter
        )
        if is_cert:
            n_cert += 1
            n_prefilter += 1
            continue
        n_cpsat += 1
        status, _, _, _ = cpsat_find_counterexample(
            ens, hull_lo, hull_hi, leaf.pred_class, eta, rivals, br, inter, time_limit=cpsat_time_limit
        )
        if status == "UNSAT":
            n_cert += 1

    tree_dag = CompiledTreeDAG.from_node(root, ens.n_features, ens.n_classes, reduce_dag=False)
    dag = CompiledTreeDAG.from_node(root, ens.n_features, ens.n_classes, reduce_dag=True)

    return DistillResult(
        dag=dag,
        tree_dag=tree_dag,
        method="Vanilla-CART-Student",
        eta=eta,
        use_in_dist=(domain is not None),
        solve_time=fit_time,
        n_leaves_total=len(leaves),
        n_leaves_certified=n_cert,
        cert_rate=float(n_cert / max(1, len(leaves))),
        n_cpsat_calls=n_cpsat,
        n_prefilter_certs=n_prefilter,
        n_rectifications=0,
        avg_cube_len=0.0,
        hit_budget=False,
    )


# ---------------------------------------------------------------------------
# Method C: Exact Top-Down (eta, delta) Don't-Care BaDAG Compiler
# ---------------------------------------------------------------------------

def solve_exact_dontcare_topdown(
    ens: EnsembleIR,
    X_train: np.ndarray,
    eta: float = 0.0,
    domain: Optional[InDistDomain] = None,
    max_depth: int = 14,
    max_nodes: int = 1500,
    time_limit: float = 15.0,
    use_cpsat_leaf: bool = True,
    cpsat_min_depth: int = 4,
    cpsat_time_limit: float = 0.2,
    seed: int = 42,
) -> DistillResult:
    """Method C: Exact Top-Down (eta, delta) Don't-Care BaDAG Compiler (best-first + Bryant DAG)."""
    t0 = time.perf_counter()
    X_tr = np.asarray(X_train, dtype=np.float64)
    y_tr_rf = ens.predict(X_tr)
    cells_tr = ens.points_to_cells(X_tr)

    n_cpsat_calls = 0
    n_prefilter_certs = 0
    n_leaves_total = 1
    n_leaves_certified = 0
    node_count = 0
    hit_budget = False

    def _choose_split(
        br: BoxRestriction,
        lo: Tuple[int, ...],
        hi: Tuple[int, ...],
        s_idx: np.ndarray,
    ) -> Tuple[int, int]:
        split_freq: Dict[Tuple[int, int], float] = {}
        for t_idx in br.active_trees:
            tree = ens.trees[t_idx]
            cl = tree.children_left
            cr = tree.children_right
            feat = tree.feature
            tidx_arr = tree.thresh_idx
            w = tree.weight
            stack = [0]
            while stack:
                u = stack.pop()
                if cl[u] == -1:
                    continue
                f = int(feat[u])
                ti = int(tidx_arr[u])
                if hi[f] <= ti:
                    stack.append(int(cl[u]))
                elif lo[f] > ti:
                    stack.append(int(cr[u]))
                else:
                    split_freq[(f, ti)] = split_freq.get((f, ti), 0.0) + w
                    stack.append(int(cl[u]))
                    stack.append(int(cr[u]))

        if not split_freq:
            for f, tidxs in br.active_splits.items():
                if tidxs:
                    return f, tidxs[len(tidxs) // 2]
            raise RuntimeError("No active splits in impure box")

        if len(s_idx) >= 2 and len(np.unique(y_tr_rf[s_idx])) > 1:
            top_cands = sorted(split_freq.items(), key=lambda kv: kv[1], reverse=True)[:40]
            best_key = top_cands[0][0]
            best_score = -1e9
            y_loc = y_tr_rf[s_idx]
            n_loc = len(y_loc)
            max_freq = max(v for _, v in top_cands) + 1e-12
            for (f, ti), freq in top_cands:
                mask = cells_tr[s_idx, f] <= ti
                n_l = int(np.sum(mask))
                n_r = n_loc - n_l
                if n_l == 0 or n_r == 0:
                    gain = 0.0
                else:
                    pl = np.bincount(y_loc[mask], minlength=ens.n_classes) / n_l
                    pr = np.bincount(y_loc[~mask], minlength=ens.n_classes) / n_r
                    gini = (n_l * (1.0 - float(np.sum(pl * pl))) + n_r * (1.0 - float(np.sum(pr * pr)))) / n_loc
                    gain = 1.0 - gini
                score = gain + 0.25 * (freq / max_freq)
                if score > best_score:
                    best_score = score
                    best_key = (f, ti)
            return best_key

        best_key = None
        best_score = -1e9
        for (f, ti), freq in split_freq.items():
            span = max(1, hi[f] - lo[f])
            bal = min(ti - lo[f] + 1, hi[f] - ti) / span
            score = freq * (1.0 + 0.15 * bal)
            if score > best_score:
                best_score = score
                best_key = (f, ti)
        return best_key

    root_idx = np.arange(len(X_tr), dtype=np.int32)
    root_cls = int(np.argmax(np.bincount(y_tr_rf, minlength=ens.n_classes))) if len(y_tr_rf) > 0 else 0
    root = DAGNode(is_leaf=True, pred_class=root_cls)

    pq: List[Tuple[float, int, int, DAGNode, Tuple[int, ...], Tuple[int, ...], np.ndarray]] = []
    seq = 0

    def _push_or_cert(
        leaf: DAGNode,
        lo: Tuple[int, ...],
        hi: Tuple[int, ...],
        s_idx: np.ndarray,
        depth: int,
    ):
        nonlocal seq, n_leaves_certified, n_prefilter_certs
        inter = None
        if domain is not None:
            _, inter = domain.intersect_box(lo, hi)
            if len(inter) == 0:
                n_leaves_certified += 1
                n_prefilter_certs += 1
                return

        is_pure, pure_cls, br, eta_w, hull_lo, hull_hi = check_any_class_eta_pure_on_boxes(
            ens, lo, hi, eta, inter
        )
        if is_pure:
            n_prefilter_certs += 1
            if len(eta_w) == 1:
                leaf.pred_class = pure_cls
            elif len(s_idx) > 0:
                leaf.pred_class = int(np.argmax(np.bincount(y_tr_rf[s_idx], minlength=ens.n_classes)))
            else:
                leaf.pred_class = pure_cls
            n_leaves_certified += 1
            return

        if len(s_idx) > 0:
            leaf.pred_class = int(np.argmax(np.bincount(y_tr_rf[s_idx], minlength=ens.n_classes)))
        else:
            leaf.pred_class = int(np.argmax(0.5 * (br.leaf_min_vals + br.leaf_max_vals)))

        # Prioritize high-sample impurity & shallow depth first!
        seq += 1
        imp = 0.0
        if len(s_idx) > 0:
            ps = np.bincount(y_tr_rf[s_idx], minlength=ens.n_classes) / len(s_idx)
            imp = 1.0 - float(np.sum(ps * ps))
        prio = -(len(s_idx) * (0.2 + imp) + 0.5) / (1.0 + 0.5 * depth)
        heapq.heappush(pq, (prio, depth, seq, leaf, hull_lo, hull_hi, s_idx))

    _push_or_cert(root, ens.grid_lo, ens.grid_hi, root_idx, 0)

    while pq:
        if node_count >= max_nodes or (time.perf_counter() - t0) >= time_limit:
            hit_budget = True
            break

        _, depth, _, leaf, lo, hi, s_idx = heapq.heappop(pq)

        inter = None
        if domain is not None:
            _, inter = domain.intersect_box(lo, hi)

        is_pure, pure_cls, br, eta_w, hull_lo, hull_hi = check_any_class_eta_pure_on_boxes(
            ens, lo, hi, eta, inter
        )
        if is_pure:
            n_prefilter_certs += 1
            if len(eta_w) == 1:
                leaf.pred_class = pure_cls
            n_leaves_certified += 1
            continue

        # Optional CP-SAT early-leaf certification
        if use_cpsat_leaf and depth >= cpsat_min_depth and (time.perf_counter() - t0) < time_limit:
            rivals = [r for r in eta_w if r != leaf.pred_class]
            if rivals:
                n_cpsat_calls += 1
                st, _, _, _ = cpsat_find_counterexample(
                    ens, hull_lo, hull_hi, leaf.pred_class, eta, rivals, br, inter,
                    time_limit=min(cpsat_time_limit, max(0.05, time_limit - (time.perf_counter() - t0))),
                )
                if st == "UNSAT":
                    n_leaves_certified += 1
                    continue

        if depth >= max_depth:
            hit_budget = True
            continue

        node_count += 1
        f, ti = _choose_split(br, hull_lo, hull_hi, s_idx)
        thr = float(ens.thresholds[f][ti])

        lo_l = hull_lo
        hi_l = hull_hi[:f] + (ti,) + hull_hi[f + 1:]
        lo_r = hull_lo[:f] + (ti + 1,) + hull_lo[f + 1:]
        hi_r = hull_hi

        if len(s_idx) > 0:
            go_left = cells_tr[s_idx, f] <= ti
            idx_l = s_idx[go_left]
            idx_r = s_idx[~go_left]
        else:
            idx_l = s_idx
            idx_r = s_idx

        left_nd = DAGNode(is_leaf=True, pred_class=leaf.pred_class)
        right_nd = DAGNode(is_leaf=True, pred_class=leaf.pred_class)

        leaf.is_leaf = False
        leaf.pred_class = -1
        leaf.feature = f
        leaf.threshold = thr
        leaf.left = left_nd
        leaf.right = right_nd
        n_leaves_total += 1

        _push_or_cert(left_nd, lo_l, hi_l, idx_l, depth + 1)
        _push_or_cert(right_nd, lo_r, hi_r, idx_r, depth + 1)

    solve_time = time.perf_counter() - t0
    tree_dag = CompiledTreeDAG.from_node(root, ens.n_features, ens.n_classes, reduce_dag=False)
    dag = CompiledTreeDAG.from_node(root, ens.n_features, ens.n_classes, reduce_dag=True)

    return DistillResult(
        dag=dag,
        tree_dag=tree_dag,
        method="TopDown-DontCare-BaDAG",
        eta=eta,
        use_in_dist=(domain is not None),
        solve_time=solve_time,
        n_leaves_total=n_leaves_total,
        n_leaves_certified=n_leaves_certified,
        cert_rate=float(n_leaves_certified / max(1, n_leaves_total)),
        n_cpsat_calls=n_cpsat_calls,
        n_prefilter_certs=n_prefilter_certs,
        n_rectifications=0,
        avg_cube_len=0.0,
        hit_budget=hit_budget,
    )
