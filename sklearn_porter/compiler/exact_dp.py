"""Exact Dynamic Programming Solvers for Born-Again Trees (BaT) & Born-Again DAGs (BaDAG).

Implements exact optimization over the ensemble hyperplane grid for:
- objective='D'       : Minimum Depth (Vidal & Schiffer Theorem 4 binary search + monotonicity pruning + iterative deepening)
- objective='L'       : Minimum Leaves (linear scan OR divide-and-conquer Interval-Bound Monotonicity Pruning)
- objective='EPL'     : Minimum Expected Path Length weighted by empirical sample counts
- objective='pareto'  : Exact (depth, leaves) Pareto frontier sweeping depth budget d from D_opt upward
- objective='D_proba' : Minimum Depth with ε-faithful soft predict_proba preservation
- objective='L_proba' : Minimum Leaves with ε-faithful soft predict_proba preservation

Key algorithmic features:
- Canonical functional-state memoization vs geometric (lo, hi) box memoization (ablatable)
- Polynomial-time vote-interval purity certification (ablatable)
- 100% sound 1D-slice transition lower bounds: LB_L(B) >= max(|C_obs|, 1 + sum_j T_j), LB_D(B) >= ceil(log2(LB_L(B)))
- Exact O(m) 1D closed-form base case whenever only 1 active feature remains in a box
- Divide-and-conquer Interval-Bound Monotonicity Pruning: for threshold range [a, b], if LB(L_a) + LB(R_b) >= UB,
  prune the entire interval [a, b] soundly.
- Direct DAGNode sharing + Bryant bottom-up reduction yielding both the exact Born-Again Tree and exact BaDAG.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import time
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from sklearn_porter.compiler.ir import BoxRestriction, CompiledTreeDAG, DAGNode, EPS, EnsembleIR, TreeIR


INF = 10**12


class _DPTimeout(Exception):
    """Internal exception raised when a solver exceeds its time_limit_s."""


@dataclass
class ExactDPResult:
    """Result container for exact Born-Again Tree / DAG dynamic programming."""
    objective: str
    tree: Optional[CompiledTreeDAG]
    dag: CompiledTreeDAG
    optimal_value: float
    is_optimal: bool
    dp_calls: int
    cache_hits: int
    pruned_intervals: int
    pruned_splits: int
    purity_hits: int
    solve_time_s: float
    pareto_frontier: Optional[List[Dict]] = None


def build_majority_stumps_ensemble(M: int) -> EnsembleIR:
    """Construct a majority-vote ensemble of M independent binary feature stumps.

    Each tree m in 0..M-1 tests x[m] <= 0.5 -> class 0, x[m] > 0.5 -> class 1, with weight 1/M.
    For odd M = 2k - 1:
      - Exact Born-Again Tree has C(2k, k) = Theta(2^M / sqrt(M)) leaves (2*C(2k, k) - 1 total nodes)
      - Exact Born-Again Decision DAG (BaDAG) has only k^2 internal nodes + 2 leaf nodes = O(M^2) total nodes!
    """
    if M < 1:
        raise ValueError("M must be >= 1")
    trees: List[TreeIR] = []
    thresholds = [np.array([0.5], dtype=np.float64) for _ in range(M)]
    w = 1.0 / float(M)
    for m in range(M):
        trees.append(
            TreeIR(
                children_left=np.array([1, -1, -1], dtype=np.int32),
                children_right=np.array([2, -1, -1], dtype=np.int32),
                feature=np.array([m, -2, -2], dtype=np.int32),
                threshold=np.array([0.5, -2.0, -2.0], dtype=np.float64),
                thresh_idx=np.array([0, -1, -1], dtype=np.int32),
                values=np.array([[0.5, 0.5], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64),
                weight=w,
            )
        )
    return EnsembleIR(
        trees=trees,
        n_features=M,
        n_classes=2,
        thresholds=thresholds,
        weights=np.full(M, w, dtype=np.float64),
    )


def _ceil_log2(n: int) -> int:
    if n <= 1:
        return 0
    return (n - 1).bit_length()


def _huffman_wpl(counts: Sequence[int]) -> int:
    """Exact minimum weighted path length of a binary tree with given leaf weights."""
    active = [int(c) for c in counts if c > 0]
    if len(active) <= 1:
        return 0
    heapq.heapify(active)
    total = 0
    while len(active) > 1:
        a = heapq.heappop(active)
        b = heapq.heappop(active)
        s = a + b
        total += s
        heapq.heappush(active, s)
    return total


def _safe_proba_midpoint(vmin: np.ndarray, vmax: np.ndarray, eps: float) -> Tuple[float, ...]:
    """Compute a leaf probability vector p guaranteed to satisfy |p_c - F_c(x)| <= eps for all x in B.

    When feasible, projects onto the probability simplex intersected with [vmax - eps, vmin + eps].
    """
    mid = 0.5 * (vmin + vmax)
    lb = np.maximum(0.0, vmax - eps)
    ub = np.minimum(1.0, vmin + eps)
    if np.all(lb <= ub + 1e-12) and float(lb.sum()) <= 1.0 + 1e-12 and float(ub.sum()) >= 1.0 - 1e-12:
        p = np.clip(mid, lb, ub)
        diff = 1.0 - float(p.sum())
        if diff > 0.0:
            room = np.maximum(0.0, ub - p)
            total_room = float(room.sum())
            if total_room > 0.0:
                p = p + room * min(1.0, diff / total_room)
        elif diff < 0.0:
            room = np.maximum(0.0, p - lb)
            total_room = float(room.sum())
            if total_room > 0.0:
                p = p - room * min(1.0, (-diff) / total_room)
        return tuple(float(v) for v in p)
    return tuple(float(v) for v in mid)


def _node_depth_and_leaves(root: DAGNode) -> Tuple[int, int]:
    memo: Dict[int, Tuple[int, int]] = {}

    def _rec(nd: DAGNode) -> Tuple[int, int]:
        oid = id(nd)
        hit = memo.get(oid)
        if hit is not None:
            return hit
        if nd.is_leaf:
            val = (0, 1)
        else:
            dl, ll = _rec(nd.left)
            dr, lr = _rec(nd.right)
            val = (1 + (dl if dl >= dr else dr), ll + lr)
        memo[oid] = val
        return val

    return _rec(root)


class _ExactDPSolver:
    """Stateful exact DP engine supporting D, L, EPL, Pareto, and ε-Proba objectives."""

    def __init__(
        self,
        ens: EnsembleIR,
        proba_eps: Optional[float] = None,
        use_canonical_key: bool = True,
        use_vote_interval_purity: bool = True,
        use_interval_pruning: bool = True,
        use_1d_lb: bool = True,
        use_1d_closed_form: bool = True,
        use_warm_start: bool = True,
        time_limit_s: float = 30.0,
    ):
        self.ens = ens
        self.K = ens.n_classes
        self.proba_eps = proba_eps
        # Account for 7-decimal rounding in CompiledTreeDAG Bryant leaf deduplication
        if proba_eps is not None and proba_eps > 1e-5:
            self.eff_eps: Optional[float] = proba_eps - 2e-7
        else:
            self.eff_eps = proba_eps
        self.use_canonical_key = use_canonical_key
        self.use_vote_interval_purity = use_vote_interval_purity
        self.use_interval_pruning = use_interval_pruning
        self.use_1d_lb = use_1d_lb
        self.use_1d_closed_form = use_1d_closed_form
        self.use_warm_start = use_warm_start
        self.time_limit_s = time_limit_s

        # Pre-extract pure-Python tree structures for ~25x faster scalar cell evaluation
        self._py_trees = []
        for tr in ens.trees:
            w = tr.weight
            wvals = [(w * tr.values[u]).tolist() for u in range(tr.n_nodes)]
            self._py_trees.append(
                (
                    tr.children_left.tolist(),
                    tr.children_right.tolist(),
                    tr.feature.tolist(),
                    tr.thresh_idx.tolist(),
                    wvals,
                )
            )
        self._py_thresholds = [h.tolist() for h in ens.thresholds]

        # Telemetry
        self.t_start = time.perf_counter()
        self.dp_calls = 0
        self.cache_hits = 0
        self.pruned_intervals = 0
        self.pruned_splits = 0
        self.purity_hits = 0
        self._tick = 0

        # Shared caches
        self._box_cache: Dict[Tuple[Tuple[int, ...], Tuple[int, ...]], BoxRestriction] = {}
        self._lb_cache: Dict[Tuple, Tuple[int, int]] = {}  # state_key -> (lb_L, lb_D)
        self._leaf_minmax: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}  # id(leaf_node) -> (vmin, vmax)
        self._class_leaf_pool: Dict[int, DAGNode] = {}

    def _check_timeout(self):
        self._tick += 1
        if (self._tick & 255) == 0:
            if (time.perf_counter() - self.t_start) > self.time_limit_s:
                raise _DPTimeout()

    def _make_class_leaf(self, c: int, proba: Optional[np.ndarray] = None) -> DAGNode:
        if self.eff_eps is None:
            nd = self._class_leaf_pool.get(c)
            if nd is None:
                nd = DAGNode(is_leaf=True, pred_class=int(c))
                self._class_leaf_pool[c] = nd
            return nd
        assert proba is not None
        p_tup = tuple(float(v) for v in proba)
        return DAGNode(is_leaf=True, pred_class=int(np.argmax(proba)), proba=p_tup)

    def _make_proba_leaf(self, vmin: np.ndarray, vmax: np.ndarray) -> DAGNode:
        assert self.eff_eps is not None
        p_tup = _safe_proba_midpoint(vmin, vmax, self.eff_eps)
        nd = DAGNode(is_leaf=True, pred_class=int(np.argmax(p_tup)), proba=p_tup)
        self._leaf_minmax[id(nd)] = (vmin, vmax)
        return nd

    def _try_merge_leaves(self, node_l: DAGNode, node_r: DAGNode) -> Optional[DAGNode]:
        """If both children are leaves that collapse into a single valid leaf, return merged leaf."""
        if not (node_l.is_leaf and node_r.is_leaf):
            return None
        if self.eff_eps is None:
            if node_l.pred_class == node_r.pred_class:
                return node_l
            return None
        mm_l = self._leaf_minmax.get(id(node_l))
        mm_r = self._leaf_minmax.get(id(node_r))
        if mm_l is None or mm_r is None:
            return None
        bmin = np.minimum(mm_l[0], mm_r[0])
        bmax = np.maximum(mm_l[1], mm_r[1])
        if float(np.max(bmax - bmin)) <= 2.0 * self.eff_eps + EPS:
            return self._make_proba_leaf(bmin, bmax)
        return None

    def _restrict(self, lo: Tuple[int, ...], hi: Tuple[int, ...]) -> BoxRestriction:
        key = (lo, hi)
        cached = self._box_cache.get(key)
        if cached is not None:
            return cached

        if self.use_vote_interval_purity:
            res = self.ens.restrict_box(lo, hi, proba_eps=self.eff_eps)
        else:
            res = self._restrict_no_vote_purity(lo, hi)

        self._box_cache[key] = res
        return res

    def _restrict_no_vote_purity(self, lo: Tuple[int, ...], hi: Tuple[int, ...]) -> BoxRestriction:
        """Ablation variant: tree pruning & dead-tree folding WITHOUT vote-interval purity certification."""
        ens = self.ens
        K = self.K
        base_votes = np.zeros(K, dtype=np.float64)
        active_trees: List[int] = []
        active_sub_ids: List[int] = []
        active_splits_sets: Dict[int, set] = {}
        sum_min = np.zeros(K, dtype=np.float64)
        sum_max = np.zeros(K, dtype=np.float64)

        for t_idx, (cl, cr, feat, tidx_arr, _) in enumerate(self._py_trees):
            tree = ens.trees[t_idx]
            vals = tree.values
            w = tree.weight
            local_splits: List[Tuple[int, int]] = []

            def _walk(u: int) -> int:
                lu = cl[u]
                if lu == -1:
                    return ens._intern_leaf(t_idx, vals[u])
                f = feat[u]
                ti = tidx_arr[u]
                if hi[f] <= ti:
                    return _walk(lu)
                if lo[f] > ti:
                    return _walk(cr[u])
                lid = _walk(lu)
                rid = _walk(cr[u])
                if lid == rid:
                    return lid
                local_splits.append((f, ti))
                return ens._intern_node(t_idx, f, ti, lid, rid)

            root_sid = _walk(0)
            if root_sid in ens._sub_leaf_val:
                base_votes += w * ens._sub_leaf_val[root_sid]
            else:
                active_trees.append(t_idx)
                active_sub_ids.append(root_sid)
                tmin, tmax = ens._sub_minmax[root_sid]
                sum_min += w * tmin
                sum_max += w * tmax
                for f, ti in local_splits:
                    s = active_splits_sets.get(f)
                    if s is None:
                        active_splits_sets[f] = {ti}
                    else:
                        s.add(ti)

        total_min = base_votes + sum_min
        total_max = base_votes + sum_max
        proba_spread = float(np.max(total_max - total_min))

        if len(active_trees) == 0:
            pc = int(np.argmax(base_votes))
            ck = (
                ("PURE", pc)
                if self.eff_eps is None
                else ("PURE_PROBA", tuple(np.round(base_votes, 6).tolist()))
            )
            return BoxRestriction(
                is_pure=True,
                pure_class=pc,
                pure_proba=base_votes.copy(),
                alive_classes=(pc,),
                base_votes=base_votes,
                active_trees=(),
                active_sub_ids=(),
                active_splits={},
                leaf_min_vals=total_min,
                leaf_max_vals=total_max,
                canonical_key=ck,
                proba_spread=0.0,
            )

        if self.eff_eps is None:
            rel_offsets = tuple(round(float(base_votes[c] - base_votes[0]), 9) for c in range(1, K))
            ck = (tuple(range(K)), tuple(active_sub_ids), rel_offsets)
        else:
            ck = (tuple(active_sub_ids), tuple(np.round(base_votes, 7).tolist()))

        active_splits = {f: sorted(s) for f, s in active_splits_sets.items()}
        return BoxRestriction(
            is_pure=False,
            pure_class=-1,
            pure_proba=None,
            alive_classes=tuple(range(K)),
            base_votes=base_votes,
            active_trees=tuple(active_trees),
            active_sub_ids=tuple(active_sub_ids),
            active_splits=active_splits,
            leaf_min_vals=total_min,
            leaf_max_vals=total_max,
            canonical_key=ck,
            proba_spread=proba_spread,
        )

    def _state_key(self, lo: Tuple[int, ...], hi: Tuple[int, ...], res: BoxRestriction) -> Tuple:
        if self.use_canonical_key:
            return res.canonical_key
        return (lo, hi)

    def _eval_cell_proba_list(self, cell: List[int], res: BoxRestriction) -> List[float]:
        """Pure-Python fast ensemble probability evaluation at an integer grid cell."""
        K = self.K
        out = res.base_votes.tolist()
        py_trees = self._py_trees
        if K == 2:
            o0, o1 = out[0], out[1]
            for t_idx in res.active_trees:
                cl, cr, feat, tidx, wvals = py_trees[t_idx]
                u = 0
                lu = cl[0]
                while lu != -1:
                    u = lu if cell[feat[u]] <= tidx[u] else cr[u]
                    lu = cl[u]
                v = wvals[u]
                o0 += v[0]
                o1 += v[1]
            return [o0, o1]
        if K == 3:
            o0, o1, o2 = out[0], out[1], out[2]
            for t_idx in res.active_trees:
                cl, cr, feat, tidx, wvals = py_trees[t_idx]
                u = 0
                lu = cl[0]
                while lu != -1:
                    u = lu if cell[feat[u]] <= tidx[u] else cr[u]
                    lu = cl[u]
                v = wvals[u]
                o0 += v[0]
                o1 += v[1]
                o2 += v[2]
            return [o0, o1, o2]
        for t_idx in res.active_trees:
            cl, cr, feat, tidx, wvals = py_trees[t_idx]
            u = 0
            lu = cl[0]
            while lu != -1:
                u = lu if cell[feat[u]] <= tidx[u] else cr[u]
                lu = cl[u]
            v = wvals[u]
            for c in range(K):
                out[c] += v[c]
        return out

    def _eval_cell_class_exact(self, cell: List[int], res: BoxRestriction) -> int:
        p = self._eval_cell_proba_list(cell, res)
        K = self.K
        if K == 2:
            diff = p[0] - p[1]
            if diff > 1e-11:
                return 0
            if diff < -1e-11:
                return 1
            return self.ens.eval_cell_class(cell)
        best = 0
        best_v = p[0]
        second_v = -1e30
        for c in range(1, K):
            vc = p[c]
            if vc > best_v:
                second_v = best_v
                best_v = vc
                best = c
            elif vc > second_v:
                second_v = vc
        if best_v - second_v < 1e-11:
            return self.ens.eval_cell_class(cell)
        return best

    def _solve_1d_exact_dl(
        self, lo: Tuple[int, ...], res: BoxRestriction
    ) -> Tuple[int, int, DAGNode]:
        """Exact O(m) closed-form solver when len(res.active_splits) == 1.

        Returns (opt_depth, opt_leaves, balanced_node) which is SIMULTANEOUSLY optimal
        for both Minimum Depth and Minimum Leaves (and ε-Proba D/L)!
        """
        feat, splits = next(iter(res.active_splits.items()))
        cell = list(lo)
        pts = [splits[0]] + [t + 1 for t in splits]
        f_thresh = self._py_thresholds[feat]

        if self.eff_eps is None:
            ys = []
            for v in pts:
                cell[feat] = v
                ys.append(self._eval_cell_class_exact(cell, res))
            # Compress maximal constant runs: (class_label, end_split_idx)
            runs: List[Tuple[int, int]] = []
            cur_c = ys[0]
            for i in range(1, len(ys)):
                if ys[i] != cur_c:
                    runs.append((cur_c, splits[i - 1]))
                    cur_c = ys[i]
            runs.append((cur_c, -1))

            R = len(runs)
            if R == 1:
                return 0, 1, self._make_class_leaf(runs[0][0])

            def _build_bal(a: int, b: int) -> DAGNode:
                if a == b:
                    return self._make_class_leaf(runs[a][0])
                mid = (a + b) // 2
                return DAGNode(
                    is_leaf=False,
                    feature=feat,
                    threshold=f_thresh[runs[mid][1]],
                    left=_build_bal(a, mid),
                    right=_build_bal(mid + 1, b),
                )

            return _ceil_log2(R), R, _build_bal(0, R - 1)
        else:
            eps2 = 2.0 * self.eff_eps + EPS
            ps = []
            for v in pts:
                cell[feat] = v
                ps.append(np.array(self._eval_cell_proba_list(cell, res), dtype=np.float64))
            # Greedy left-to-right minimal ε-cover (provably optimal in 1D!)
            intervals: List[Tuple[np.ndarray, np.ndarray, int]] = []
            rmin = ps[0].copy()
            rmax = ps[0].copy()
            for i in range(1, len(ps)):
                cmin = np.minimum(rmin, ps[i])
                cmax = np.maximum(rmax, ps[i])
                if float(np.max(cmax - cmin)) > eps2:
                    intervals.append((rmin, rmax, splits[i - 1]))
                    rmin = ps[i].copy()
                    rmax = ps[i].copy()
                else:
                    rmin = cmin
                    rmax = cmax
            intervals.append((rmin, rmax, -1))

            M = len(intervals)
            if M == 1:
                return 0, 1, self._make_proba_leaf(intervals[0][0], intervals[0][1])

            def _build_bal_p(a: int, b: int) -> DAGNode:
                if a == b:
                    return self._make_proba_leaf(intervals[a][0], intervals[a][1])
                mid = (a + b) // 2
                return DAGNode(
                    is_leaf=False,
                    feature=feat,
                    threshold=f_thresh[intervals[mid][2]],
                    left=_build_bal_p(a, mid),
                    right=_build_bal_p(mid + 1, b),
                )

            return _ceil_log2(M), M, _build_bal_p(0, M - 1)

    def _get_lower_bounds(
        self,
        lo: Tuple[int, ...],
        hi: Tuple[int, ...],
        res: BoxRestriction,
    ) -> Tuple[int, int]:
        """Compute 100% sound lower bounds (LB_L, LB_D) via 1D-slice transition theorem.

        Theorem: For any feature j and any fixed anchor x_{-j} in B, restricting any exact tree T
        to the 1D line along j yields a 1D decision tree whose internal nodes are a subset of T's
        splits on feature j. If the 1D slice has T_j transitions, then I_j(T) >= T_j.
        Summing over disjoint feature sets gives:
            L(T) = 1 + sum_j I_j(T) >= 1 + sum_j T_j
            D(T) >= ceil(log2(L(T)))
        """
        if res.is_pure:
            return (1, 0)
        if not self.use_1d_lb:
            return (1, 0)

        skey = self._state_key(lo, hi, res)
        cached = self._lb_cache.get(skey)
        if cached is not None:
            return cached

        active_splits = res.active_splits
        if not active_splits:
            self._lb_cache[skey] = (1, 0)
            return (1, 0)

        lo_list = list(lo)
        hi_list = list(hi)
        total_transitions = 0

        if self.eff_eps is None:
            obs_classes = set()
            obs_classes.add(self._eval_cell_class_exact(lo_list, res))
            obs_classes.add(self._eval_cell_class_exact(hi_list, res))

            for f, splits in active_splits.items():
                best_tf = 0
                pts = [splits[0]] + [t + 1 for t in splits]
                for anchor in (lo_list, hi_list):
                    orig = anchor[f]
                    prev_c = -1
                    tf = 0
                    for v in pts:
                        anchor[f] = v
                        c = self._eval_cell_class_exact(anchor, res)
                        obs_classes.add(c)
                        if prev_c != -1 and c != prev_c:
                            tf += 1
                        prev_c = c
                    anchor[f] = orig
                    if tf > best_tf:
                        best_tf = tf
                total_transitions += best_tf

            lb_l = max(len(obs_classes), 1 + total_transitions)
            lb_d = _ceil_log2(lb_l)
        else:
            eps2 = 2.0 * self.eff_eps + EPS
            K = self.K
            for f, splits in active_splits.items():
                best_tf = 0
                pts = [splits[0]] + [t + 1 for t in splits]
                for anchor in (lo_list, hi_list):
                    orig = anchor[f]
                    rmin: Optional[List[float]] = None
                    rmax: Optional[List[float]] = None
                    tf = 0
                    for v in pts:
                        anchor[f] = v
                        p = self._eval_cell_proba_list(anchor, res)
                        if rmin is None:
                            rmin = list(p)
                            rmax = list(p)
                        else:
                            exceeded = False
                            for c in range(K):
                                lo_c = p[c] if p[c] < rmin[c] else rmin[c]
                                hi_c = p[c] if p[c] > rmax[c] else rmax[c]
                                if hi_c - lo_c > eps2:
                                    exceeded = True
                                    break
                            if exceeded:
                                tf += 1
                                rmin = list(p)
                                rmax = list(p)
                            else:
                                for c in range(K):
                                    if p[c] < rmin[c]:
                                        rmin[c] = p[c]
                                    if p[c] > rmax[c]:
                                        rmax[c] = p[c]
                    anchor[f] = orig
                    if tf > best_tf:
                        best_tf = tf
                total_transitions += best_tf

            lb_l = 1 + total_transitions
            lb_d = _ceil_log2(lb_l)

        out = (lb_l, lb_d)
        self._lb_cache[skey] = out
        return out

    def _ordered_features(self, res: BoxRestriction) -> List[Tuple[int, List[int]]]:
        """Order active features: most active splits first (ties broken by feature index)."""
        return sorted(res.active_splits.items(), key=lambda kv: (-len(kv[1]), kv[0]))

    def _split_box(
        self, lo: Tuple[int, ...], hi: Tuple[int, ...], feat: int, tidx: int
    ) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[int, ...], Tuple[int, ...]]:
        hi_l = hi[:feat] + (tidx,) + hi[feat + 1 :]
        lo_r = lo[:feat] + (tidx + 1,) + lo[feat + 1 :]
        return lo, hi_l, lo_r, hi

    def _pure_leaf_from_res(self, res: BoxRestriction) -> DAGNode:
        self.purity_hits += 1
        if self.eff_eps is None:
            return self._make_class_leaf(res.pure_class)
        return self._make_proba_leaf(res.leaf_min_vals, res.leaf_max_vals)

    def _build_greedy_warm_start(self) -> DAGNode:
        """Fast (< 2ms) exact greedy tree/DAG to initialize tight root UB for branch-and-bound."""
        memo: Dict[Tuple, DAGNode] = {}

        def _rec(lo: Tuple[int, ...], hi: Tuple[int, ...], res: BoxRestriction) -> DAGNode:
            self._check_timeout()
            if res.is_pure:
                return self._pure_leaf_from_res(res)
            if self.use_1d_closed_form and len(res.active_splits) == 1:
                _, _, nd1 = self._solve_1d_exact_dl(lo, res)
                return nd1
            skey = self._state_key(lo, hi, res)
            hit = memo.get(skey)
            if hit is not None:
                return hit

            # Choose split that minimizes sum of active splits in children (prefers immediate purity!)
            best_score = INF
            best_choice = None
            for feat, splits in self._ordered_features(res):
                # Test midpoint (and endpoints if small) for fast high-quality greedy choice
                cand_indices = {len(splits) // 2}
                if len(splits) >= 3:
                    cand_indices.add(len(splits) // 4)
                    cand_indices.add((3 * len(splits)) // 4)
                for k in cand_indices:
                    tidx = splits[k]
                    l_lo, l_hi, r_lo, r_hi = self._split_box(lo, hi, feat, tidx)
                    rl = self._restrict(l_lo, l_hi)
                    rr = self._restrict(r_lo, r_hi)
                    sc_l = 0 if rl.is_pure else sum(len(s) for s in rl.active_splits.values()) + len(rl.active_trees)
                    sc_r = 0 if rr.is_pure else sum(len(s) for s in rr.active_splits.values()) + len(rr.active_trees)
                    sc = sc_l + sc_r
                    if sc < best_score:
                        best_score = sc
                        best_choice = (feat, tidx, l_lo, l_hi, r_lo, r_hi, rl, rr)
                        if sc == 0:
                            break
                if best_score == 0:
                    break

            assert best_choice is not None
            feat, tidx, l_lo, l_hi, r_lo, r_hi, rl, rr = best_choice
            nd_l = _rec(l_lo, l_hi, rl)
            nd_r = _rec(r_lo, r_hi, rr)
            merged = self._try_merge_leaves(nd_l, nd_r)
            if merged is not None:
                memo[skey] = merged
                return merged
            nd = DAGNode(
                is_leaf=False,
                feature=feat,
                threshold=self._py_thresholds[feat][tidx],
                left=nd_l,
                right=nd_r,
            )
            memo[skey] = nd
            return nd

        root_res = self._restrict(self.ens.grid_lo, self.ens.grid_hi)
        return _rec(self.ens.grid_lo, self.ens.grid_hi, root_res)

    # -------------------------------------------------------------------------
    # Objective 1: Minimum Depth (Vidal & Schiffer Theorem 4 Binary Search + Iterative Deepening)
    # -------------------------------------------------------------------------
    def solve_depth(self) -> Tuple[int, DAGNode]:
        exact_memo: Dict[Tuple, Tuple[int, DAGNode]] = {}
        lb_memo: Dict[Tuple, int] = {}
        self._last_d_exact = exact_memo
        self._last_d_lb = lb_memo

        def _rec(lo: Tuple[int, ...], hi: Tuple[int, ...], res: BoxRestriction, cap: int) -> Tuple[int, Optional[DAGNode]]:
            self._check_timeout()
            self.dp_calls += 1

            if res.is_pure:
                return 0, self._pure_leaf_from_res(res)

            skey = self._state_key(lo, hi, res)
            cached = exact_memo.get(skey)
            if cached is not None:
                self.cache_hits += 1
                val, nd = cached
                if val < cap:
                    return val, nd
                return val, None

            known_lb = lb_memo.get(skey, 0)
            if known_lb >= cap:
                self.cache_hits += 1
                return known_lb, None

            if self.use_1d_closed_form and len(res.active_splits) == 1:
                d1, _, nd1 = self._solve_1d_exact_dl(lo, res)
                exact_memo[skey] = (d1, nd1)
                if d1 < cap:
                    return d1, nd1
                return d1, None

            _, lb_d = self._get_lower_bounds(lo, hi, res)
            if lb_d > known_lb:
                known_lb = lb_d
                lb_memo[skey] = known_lb
            if known_lb >= cap:
                return known_lb, None

            if cap <= 1:
                feat, splits = next(iter(res.active_splits.items()))
                tidx = splits[len(splits) // 2]
                l_lo, l_hi, r_lo, r_hi = self._split_box(lo, hi, feat, tidx)
                res_l = self._restrict(l_lo, l_hi)
                d_l, nd_l = _rec(l_lo, l_hi, res_l, 1)
                if nd_l is not None and d_l == 0:
                    res_r = self._restrict(r_lo, r_hi)
                    d_r, nd_r = _rec(r_lo, r_hi, res_r, 1)
                    if nd_r is not None and d_r == 0:
                        merged = self._try_merge_leaves(nd_l, nd_r)
                        if merged is not None:
                            exact_memo[skey] = (0, merged)
                            return 0, merged
                lb_memo[skey] = max(known_lb, 1)
                return 1, None

            ub = cap
            best_val = INF
            best_node: Optional[DAGNode] = None

            for feat, splits in self._ordered_features(res):
                m = len(splits)
                lo_idx = 0
                hi_idx = m - 1
                f_thresh = self._py_thresholds[feat]

                # Binary search on threshold index k in [lo_idx, hi_idx] (V&S Theorem 4)
                while lo_idx <= hi_idx:
                    mid = (lo_idx + hi_idx) // 2
                    tidx = splits[mid]
                    child_cap = ub - 1

                    l_lo, l_hi, r_lo, r_hi = self._split_box(lo, hi, feat, tidx)
                    res_l = self._restrict(l_lo, l_hi)
                    d_l, nd_l = _rec(l_lo, l_hi, res_l, child_cap)

                    if nd_l is None:
                        pruned_cnt = hi_idx - mid + 1
                        if pruned_cnt > 1:
                            self.pruned_intervals += 1
                            self.pruned_splits += pruned_cnt - 1
                        hi_idx = mid - 1
                        continue

                    res_r = self._restrict(r_lo, r_hi)
                    d_r, nd_r = _rec(r_lo, r_hi, res_r, child_cap)

                    if nd_r is None:
                        pruned_cnt = mid - lo_idx + 1
                        if pruned_cnt > 1:
                            self.pruned_intervals += 1
                            self.pruned_splits += pruned_cnt - 1
                        lo_idx = mid + 1
                        continue

                    if d_l == 0 and d_r == 0:
                        merged = self._try_merge_leaves(nd_l, nd_r)
                        if merged is not None:
                            exact_memo[skey] = (0, merged)
                            return 0, merged

                    cand = 1 + (d_l if d_l >= d_r else d_r)
                    if cand < ub:
                        ub = cand
                        best_val = cand
                        best_node = DAGNode(
                            is_leaf=False,
                            feature=feat,
                            threshold=f_thresh[tidx],
                            left=nd_l,
                            right=nd_r,
                        )
                        if best_val <= known_lb:
                            break

                    if d_l == d_r:
                        rem = hi_idx - lo_idx
                        if rem > 0:
                            self.pruned_intervals += 1
                            self.pruned_splits += rem
                        break
                    elif d_l < d_r:
                        pruned_cnt = mid - lo_idx + 1
                        if pruned_cnt > 1:
                            self.pruned_intervals += 1
                            self.pruned_splits += pruned_cnt - 1
                        lo_idx = mid + 1
                    else:
                        pruned_cnt = hi_idx - mid + 1
                        if pruned_cnt > 1:
                            self.pruned_intervals += 1
                            self.pruned_splits += pruned_cnt - 1
                        hi_idx = mid - 1

                if best_node is not None and best_val <= known_lb:
                    break

            if best_node is not None:
                exact_memo[skey] = (best_val, best_node)
                return best_val, best_node

            lb_memo[skey] = max(known_lb, cap)
            return cap, None

        root_res = self._restrict(self.ens.grid_lo, self.ens.grid_hi)
        if root_res.is_pure:
            return 0, self._pure_leaf_from_res(root_res)

        if self.use_warm_start:
            greedy_node = self._build_greedy_warm_start()
            greedy_d, _ = _node_depth_and_leaves(greedy_node)
            _, root_lb_d = self._get_lower_bounds(self.ens.grid_lo, self.ens.grid_hi, root_res)
            if greedy_d <= root_lb_d:
                return greedy_d, greedy_node
            for d_try in range(max(0, root_lb_d), greedy_d):
                val, nd = _rec(self.ens.grid_lo, self.ens.grid_hi, root_res, d_try + 1)
                if nd is not None:
                    return val, nd
            return greedy_d, greedy_node

        opt_d, root_node = _rec(self.ens.grid_lo, self.ens.grid_hi, root_res, INF)
        assert root_node is not None
        return opt_d, root_node

    # -------------------------------------------------------------------------
    # Objective 2: Minimum Leaves (Linear Scan OR Interval-Bound Monotonicity Pruning)
    # -------------------------------------------------------------------------
    def solve_leaves(self) -> Tuple[int, DAGNode]:
        exact_memo: Dict[Tuple, Tuple[int, DAGNode]] = {}
        lb_memo: Dict[Tuple, int] = {}
        self._last_l_exact = exact_memo
        self._last_l_lb = lb_memo

        def _fast_lb(lo: Tuple[int, ...], hi: Tuple[int, ...], res: BoxRestriction) -> int:
            if res.is_pure:
                return 1
            skey = self._state_key(lo, hi, res)
            cached = exact_memo.get(skey)
            if cached is not None:
                return cached[0]
            if self.use_1d_closed_form and len(res.active_splits) == 1:
                _, l1, nd1 = self._solve_1d_exact_dl(lo, res)
                exact_memo[skey] = (l1, nd1)
                return l1
            lb = lb_memo.get(skey, 1)
            lb_l, _ = self._get_lower_bounds(lo, hi, res)
            if lb_l > lb:
                lb = lb_l
                lb_memo[skey] = lb
            return lb

        def _rec(lo: Tuple[int, ...], hi: Tuple[int, ...], res: BoxRestriction, cap: int) -> Tuple[int, Optional[DAGNode]]:
            self._check_timeout()
            self.dp_calls += 1

            if res.is_pure:
                return 1, self._pure_leaf_from_res(res)

            skey = self._state_key(lo, hi, res)
            cached = exact_memo.get(skey)
            if cached is not None:
                self.cache_hits += 1
                val, nd = cached
                if val < cap:
                    return val, nd
                return val, None

            known_lb = lb_memo.get(skey, 1)
            if known_lb >= cap:
                self.cache_hits += 1
                return known_lb, None

            if self.use_1d_closed_form and len(res.active_splits) == 1:
                _, l1, nd1 = self._solve_1d_exact_dl(lo, res)
                exact_memo[skey] = (l1, nd1)
                if l1 < cap:
                    return l1, nd1
                return l1, None

            lb_l, _ = self._get_lower_bounds(lo, hi, res)
            if lb_l > known_lb:
                known_lb = lb_l
                lb_memo[skey] = known_lb
            if known_lb >= cap:
                return known_lb, None

            # Fast path when cap <= 2: ONLY testing whether B is pure (1 leaf)!
            if cap <= 2:
                feat, splits = next(iter(res.active_splits.items()))
                tidx = splits[len(splits) // 2]
                l_lo, l_hi, r_lo, r_hi = self._split_box(lo, hi, feat, tidx)
                res_l = self._restrict(l_lo, l_hi)
                v_l, nd_l = _rec(l_lo, l_hi, res_l, 2)
                if nd_l is not None and v_l == 1:
                    res_r = self._restrict(r_lo, r_hi)
                    v_r, nd_r = _rec(r_lo, r_hi, res_r, 2)
                    if nd_r is not None and v_r == 1:
                        merged = self._try_merge_leaves(nd_l, nd_r)
                        if merged is not None:
                            exact_memo[skey] = (1, merged)
                            return 1, merged
                lb_memo[skey] = max(known_lb, 2)
                return 2, None

            ub = cap
            best_val = INF
            best_node: Optional[DAGNode] = None
            collapsed_leaf: Optional[DAGNode] = None

            for feat, splits in self._ordered_features(res):
                m = len(splits)
                f_thresh = self._py_thresholds[feat]

                if not self.use_interval_pruning or m <= 1:
                    # Standard linear threshold scan (lazy right restriction!)
                    for k in range(m):
                        tidx = splits[k]
                        l_lo, l_hi, r_lo, r_hi = self._split_box(lo, hi, feat, tidx)
                        res_l = self._restrict(l_lo, l_hi)
                        cap_l = ub - 1
                        if cap_l <= 1 and known_lb >= 2:
                            continue
                        v_l, nd_l = _rec(l_lo, l_hi, res_l, max(cap_l, 2) if known_lb < 2 else cap_l)
                        if nd_l is None:
                            continue
                        cap_r = ub - v_l
                        if cap_r <= 1 and not (v_l == 1 and known_lb < 2):
                            continue
                        res_r = self._restrict(r_lo, r_hi)
                        v_r, nd_r = _rec(r_lo, r_hi, res_r, max(cap_r, 2) if (v_l == 1 and known_lb < 2) else cap_r)
                        if nd_r is None:
                            continue
                        if v_l == 1 and v_r == 1:
                            merged = self._try_merge_leaves(nd_l, nd_r)
                            if merged is not None:
                                exact_memo[skey] = (1, merged)
                                return 1, merged
                        cand = v_l + v_r
                        if cand < ub:
                            ub = cand
                            best_val = cand
                            best_node = DAGNode(
                                is_leaf=False,
                                feature=feat,
                                threshold=f_thresh[tidx],
                                left=nd_l,
                                right=nd_r,
                            )
                            if best_val <= known_lb:
                                break
                else:
                    # Divide-and-Conquer Interval-Bound Monotonicity Pruning!
                    l0_lo, l0_hi, _, _ = self._split_box(lo, hi, feat, splits[0])
                    _, _, rl_lo, rl_hi = self._split_box(lo, hi, feat, splits[m - 1])
                    lb_l0 = _fast_lb(l0_lo, l0_hi, self._restrict(l0_lo, l0_hi))
                    lb_rl = _fast_lb(rl_lo, rl_hi, self._restrict(rl_lo, rl_hi))

                    def _search_range(a: int, b: int, lb_la: int, lb_rb: int):
                        nonlocal ub, best_val, best_node, collapsed_leaf
                        if collapsed_leaf is not None or a > b:
                            return
                        if best_node is not None and best_val <= known_lb:
                            return
                        if lb_la + lb_rb >= ub and (ub > 2 or lb_la + lb_rb > 2):
                            self.pruned_intervals += 1
                            self.pruned_splits += (b - a + 1)
                            return

                        mid = (a + b) // 2
                        tidx = splits[mid]
                        l_lo, l_hi, r_lo, r_hi = self._split_box(lo, hi, feat, tidx)
                        res_l = self._restrict(l_lo, l_hi)

                        if a == b:
                            # Single threshold: avoid restricting right child if left already exceeds cap!
                            cap_l = ub - lb_rb
                            v_l, nd_l = _rec(l_lo, l_hi, res_l, max(cap_l, 2) if known_lb < 2 else cap_l)
                            if nd_l is not None:
                                cap_r = ub - v_l
                                if cap_r > lb_rb or (v_l == 1 and known_lb < 2):
                                    res_r = self._restrict(r_lo, r_hi)
                                    v_r, nd_r = _rec(
                                        r_lo, r_hi, res_r,
                                        max(cap_r, 2) if (v_l == 1 and known_lb < 2) else cap_r,
                                    )
                                    if nd_r is not None:
                                        if v_l == 1 and v_r == 1:
                                            merged = self._try_merge_leaves(nd_l, nd_r)
                                            if merged is not None:
                                                collapsed_leaf = merged
                                                return
                                        cand = v_l + v_r
                                        if cand < ub:
                                            ub = cand
                                            best_val = cand
                                            best_node = DAGNode(
                                                is_leaf=False,
                                                feature=feat,
                                                threshold=f_thresh[tidx],
                                                left=nd_l,
                                                right=nd_r,
                                            )
                            return

                        res_r = self._restrict(r_lo, r_hi)
                        lb_lm = max(lb_la, _fast_lb(l_lo, l_hi, res_l))
                        lb_rm = max(lb_rb, _fast_lb(r_lo, r_hi, res_r))

                        if lb_lm + lb_rm < ub or (ub <= 2 and lb_lm + lb_rm <= 2):
                            cap_l = ub - lb_rm
                            v_l, nd_l = _rec(l_lo, l_hi, res_l, max(cap_l, 2) if known_lb < 2 else cap_l)
                            if v_l > lb_lm:
                                lb_lm = v_l
                            if nd_l is not None:
                                cap_r = ub - v_l
                                if cap_r > lb_rm or (v_l == 1 and known_lb < 2):
                                    v_r, nd_r = _rec(
                                        r_lo, r_hi, res_r,
                                        max(cap_r, 2) if (v_l == 1 and known_lb < 2) else cap_r,
                                    )
                                    if v_r > lb_rm:
                                        lb_rm = v_r
                                    if nd_r is not None:
                                        if v_l == 1 and v_r == 1:
                                            merged = self._try_merge_leaves(nd_l, nd_r)
                                            if merged is not None:
                                                collapsed_leaf = merged
                                                return
                                        cand = v_l + v_r
                                        if cand < ub:
                                            ub = cand
                                            best_val = cand
                                            best_node = DAGNode(
                                                is_leaf=False,
                                                feature=feat,
                                                threshold=f_thresh[tidx],
                                                left=nd_l,
                                                right=nd_r,
                                            )
                                            if best_val <= known_lb:
                                                return

                        if collapsed_leaf is not None or (best_node is not None and best_val <= known_lb):
                            return

                        left_lb = lb_la + lb_rm
                        right_lb = lb_lm + lb_rb
                        if left_lb <= right_lb:
                            if a <= mid - 1:
                                _search_range(a, mid - 1, lb_la, lb_rm)
                            if mid + 1 <= b:
                                _search_range(mid + 1, b, lb_lm, lb_rb)
                        else:
                            if mid + 1 <= b:
                                _search_range(mid + 1, b, lb_lm, lb_rb)
                            if a <= mid - 1:
                                _search_range(a, mid - 1, lb_la, lb_rm)

                    _search_range(0, m - 1, lb_l0, lb_rl)

                    if collapsed_leaf is not None:
                        exact_memo[skey] = (1, collapsed_leaf)
                        return 1, collapsed_leaf

                if best_node is not None and best_val <= known_lb:
                    break

            if best_node is not None:
                exact_memo[skey] = (best_val, best_node)
                return best_val, best_node

            lb_memo[skey] = max(known_lb, cap)
            return cap, None

        root_res = self._restrict(self.ens.grid_lo, self.ens.grid_hi)
        if root_res.is_pure:
            return 1, self._pure_leaf_from_res(root_res)

        if self.use_warm_start:
            greedy_node = self._build_greedy_warm_start()
            _, greedy_l = _node_depth_and_leaves(greedy_node)
            root_lb_l, _ = self._get_lower_bounds(self.ens.grid_lo, self.ens.grid_hi, root_res)
            if greedy_l <= root_lb_l:
                return greedy_l, greedy_node
            opt_l, root_node = _rec(self.ens.grid_lo, self.ens.grid_hi, root_res, greedy_l)
            if root_node is not None:
                return opt_l, root_node
            return greedy_l, greedy_node

        opt_l, root_node = _rec(self.ens.grid_lo, self.ens.grid_hi, root_res, INF)
        assert root_node is not None
        return opt_l, root_node

    # -------------------------------------------------------------------------
    # Objective 3: Minimum Expected Path Length (EPL)
    # -------------------------------------------------------------------------
    def solve_epl(self, X_weight: np.ndarray) -> Tuple[float, DAGNode]:
        cells = self.ens.points_to_cells(X_weight)
        y_ens = self.ens.predict(X_weight)
        n_samples = int(cells.shape[0])
        if n_samples == 0:
            _, nd = self.solve_leaves()
            return 0.0, nd

        uniq_cells, inv, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
        n_uniq = int(uniq_cells.shape[0])
        uniq_cls = np.empty(n_uniq, dtype=np.int32)
        for idx_s, u_idx in enumerate(inv):
            uniq_cls[u_idx] = int(y_ens[idx_s])
        uniq_counts = counts.astype(np.int64)
        K = self.K

        zero_wt_memo: Dict[Tuple, DAGNode] = {}

        def _build_zero_weight_exact(lo: Tuple[int, ...], hi: Tuple[int, ...], res: BoxRestriction) -> DAGNode:
            self._check_timeout()
            if res.is_pure:
                return self._pure_leaf_from_res(res)
            if self.use_1d_closed_form and len(res.active_splits) == 1:
                _, _, nd1 = self._solve_1d_exact_dl(lo, res)
                return nd1
            skey = self._state_key(lo, hi, res)
            nd = zero_wt_memo.get(skey)
            if nd is not None:
                self.cache_hits += 1
                return nd
            feat, splits = self._ordered_features(res)[0]
            tidx = splits[len(splits) // 2]
            l_lo, l_hi, r_lo, r_hi = self._split_box(lo, hi, feat, tidx)
            nd_l = _build_zero_weight_exact(l_lo, l_hi, self._restrict(l_lo, l_hi))
            nd_r = _build_zero_weight_exact(r_lo, r_hi, self._restrict(r_lo, r_hi))
            if nd_l is nd_r:
                zero_wt_memo[skey] = nd_l
                return nd_l
            merged = self._try_merge_leaves(nd_l, nd_r)
            if merged is not None:
                zero_wt_memo[skey] = merged
                return merged
            nd = DAGNode(
                is_leaf=False,
                feature=feat,
                threshold=self._py_thresholds[feat][tidx],
                left=nd_l,
                right=nd_r,
            )
            zero_wt_memo[skey] = nd
            return nd

        def _solve_1d_exact_epl(
            lo: Tuple[int, ...], res: BoxRestriction, u_idx: np.ndarray
        ) -> Tuple[int, DAGNode]:
            """Exact O(R^2) optimal BST solver when len(res.active_splits) == 1."""
            feat, splits = next(iter(res.active_splits.items()))
            cell = list(lo)
            pts = [splits[0]] + [t + 1 for t in splits]
            f_thresh = self._py_thresholds[feat]
            ys = []
            for v in pts:
                cell[feat] = v
                ys.append(self._eval_cell_class_exact(cell, res))

            # Build maximal runs: (cls, end_tidx)
            runs: List[Tuple[int, int]] = []
            cur_c = ys[0]
            for i in range(1, len(ys)):
                if ys[i] != cur_c:
                    runs.append((cur_c, splits[i - 1]))
                    cur_c = ys[i]
            runs.append((cur_c, -1))

            R = len(runs)
            if R == 1:
                return 0, self._make_class_leaf(runs[0][0])

            # Assign sample weights to each run using searchsorted on boundary tidx
            col = uniq_cells[u_idx, feat]
            bounds = np.array([r[1] for r in runs[:-1]], dtype=np.int32)
            run_ids = np.searchsorted(bounds, col, side="left")
            rw = np.bincount(run_ids, weights=uniq_counts[u_idx], minlength=R).astype(np.int64).tolist()

            # Prefix sums for O(1) range weights
            pref = [0] * (R + 1)
            for i in range(R):
                pref[i + 1] = pref[i] + rw[i]

            dp = [[0] * R for _ in range(R)]
            root_k = [[0] * R for _ in range(R)]
            for length in range(2, R + 1):
                for i in range(R - length + 1):
                    j = i + length - 1
                    w_ij = pref[j + 1] - pref[i]
                    best_c = INF
                    best_k = i
                    for k in range(i, j):
                        c = dp[i][k] + dp[k + 1][j]
                        if c < best_c:
                            best_c = c
                            best_k = k
                    dp[i][j] = w_ij + best_c
                    root_k[i][j] = best_k

            def _build_obst(i: int, j: int) -> DAGNode:
                if i == j:
                    return self._make_class_leaf(runs[i][0])
                k = root_k[i][j]
                return DAGNode(
                    is_leaf=False,
                    feature=feat,
                    threshold=f_thresh[runs[k][1]],
                    left=_build_obst(i, k),
                    right=_build_obst(k + 1, j),
                )

            return int(dp[0][R - 1]), _build_obst(0, R - 1)

        exact_memo: Dict[Tuple, Tuple[int, DAGNode]] = {}
        lb_memo: Dict[Tuple, int] = {}

        def _epl_key(lo: Tuple[int, ...], hi: Tuple[int, ...], res: BoxRestriction, u_idx: np.ndarray) -> Tuple:
            if self.use_canonical_key:
                return (res.canonical_key, u_idx.tobytes())
            return (lo, hi)

        def _epl_lb(
            lo: Tuple[int, ...],
            hi: Tuple[int, ...],
            res: BoxRestriction,
            u_idx: np.ndarray,
            w_b: int,
        ) -> Tuple[int, bool]:
            if res.is_pure or w_b == 0:
                return 0, False
            cls_counts = np.bincount(uniq_cls[u_idx], weights=uniq_counts[u_idx], minlength=K)
            n_present = int(np.count_nonzero(cls_counts))
            if n_present >= 2:
                return _huffman_wpl(cls_counts.astype(int).tolist()), True
            lb_l, _ = self._get_lower_bounds(lo, hi, res)
            if lb_l >= 2:
                return w_b, True
            return 0, False

        def _rec(
            lo: Tuple[int, ...],
            hi: Tuple[int, ...],
            res: BoxRestriction,
            u_idx: np.ndarray,
            w_b: int,
            cap: int,
        ) -> Tuple[int, Optional[DAGNode]]:
            self._check_timeout()
            self.dp_calls += 1

            if res.is_pure:
                return 0, self._pure_leaf_from_res(res)
            if w_b == 0:
                return 0, _build_zero_weight_exact(lo, hi, res)

            ekey = _epl_key(lo, hi, res, u_idx)
            cached = exact_memo.get(ekey)
            if cached is not None:
                self.cache_hits += 1
                val, nd = cached
                if val < cap:
                    return val, nd
                return val, None

            known_lb = lb_memo.get(ekey, 0)
            if known_lb >= cap:
                self.cache_hits += 1
                return known_lb, None

            if self.use_1d_closed_form and len(res.active_splits) == 1:
                wpl1, nd1 = _solve_1d_exact_epl(lo, res, u_idx)
                exact_memo[ekey] = (wpl1, nd1)
                if wpl1 < cap:
                    return wpl1, nd1
                return wpl1, None

            h_lb, def_impure = _epl_lb(lo, hi, res, u_idx, w_b)
            if h_lb > known_lb:
                known_lb = h_lb
                lb_memo[ekey] = known_lb
            if known_lb >= cap:
                return known_lb, None

            if cap <= w_b:
                if def_impure:
                    lb_memo[ekey] = max(known_lb, w_b)
                    return max(known_lb, w_b), None
                feat, splits = next(iter(res.active_splits.items()))
                tidx = splits[len(splits) // 2]
                l_lo, l_hi, r_lo, r_hi = self._split_box(lo, hi, feat, tidx)
                mask_l = uniq_cells[u_idx, feat] <= tidx
                u_l = u_idx[mask_l]
                u_r = u_idx[~mask_l]
                w_l = int(uniq_counts[u_l].sum()) if len(u_l) else 0
                w_r = w_b - w_l
                v_l, nd_l = _rec(l_lo, l_hi, self._restrict(l_lo, l_hi), u_l, w_l, 1)
                if nd_l is not None and nd_l.is_leaf:
                    v_r, nd_r = _rec(r_lo, r_hi, self._restrict(r_lo, r_hi), u_r, w_r, 1)
                    if nd_r is not None and nd_r.is_leaf:
                        merged = self._try_merge_leaves(nd_l, nd_r)
                        if merged is not None:
                            exact_memo[ekey] = (0, merged)
                            return 0, merged
                lb_memo[ekey] = max(known_lb, w_b)
                return max(known_lb, w_b), None

            ub = cap
            best_val = INF
            best_node: Optional[DAGNode] = None
            collapsed_leaf: Optional[DAGNode] = None

            for feat, splits in self._ordered_features(res):
                m = len(splits)
                col_vals = uniq_cells[u_idx, feat]
                f_thresh = self._py_thresholds[feat]

                def _eval_idx(k: int):
                    tidx = splits[k]
                    l_lo, l_hi, r_lo, r_hi = self._split_box(lo, hi, feat, tidx)
                    mask_l = col_vals <= tidx
                    u_l = u_idx[mask_l]
                    u_r = u_idx[~mask_l]
                    w_l = int(uniq_counts[u_l].sum()) if len(u_l) else 0
                    w_r = w_b - w_l
                    res_l = self._restrict(l_lo, l_hi)
                    res_r = self._restrict(r_lo, r_hi)
                    return tidx, l_lo, l_hi, r_lo, r_hi, u_l, u_r, w_l, w_r, res_l, res_r

                def _fast_epl_lb(lo_c, hi_c, res_c, u_c, w_c) -> int:
                    if res_c.is_pure or w_c == 0:
                        return 0
                    ek = _epl_key(lo_c, hi_c, res_c, u_c)
                    c_hit = exact_memo.get(ek)
                    if c_hit is not None:
                        return c_hit[0]
                    lb_c = lb_memo.get(ek, 0)
                    h_c, _ = _epl_lb(lo_c, hi_c, res_c, u_c, w_c)
                    return h_c if h_c > lb_c else lb_c

                if not self.use_interval_pruning or m <= 1:
                    for k in range(m):
                        tidx, l_lo, l_hi, r_lo, r_hi, u_l, u_r, w_l, w_r, res_l, res_r = _eval_idx(k)
                        lb_r = _fast_epl_lb(r_lo, r_hi, res_r, u_r, w_r)
                        cap_l = ub - w_b - lb_r
                        if cap_l <= 0 and def_impure:
                            continue
                        v_l, nd_l = _rec(l_lo, l_hi, res_l, u_l, w_l, max(cap_l, 1) if not def_impure else cap_l)
                        if nd_l is None:
                            continue
                        cap_r = ub - w_b - v_l
                        if cap_r <= 0 and not (nd_l.is_leaf and not def_impure):
                            continue
                        v_r, nd_r = _rec(
                            r_lo, r_hi, res_r, u_r, w_r,
                            max(cap_r, 1) if (nd_l.is_leaf and not def_impure) else cap_r,
                        )
                        if nd_r is None:
                            continue
                        if nd_l.is_leaf and nd_r.is_leaf:
                            merged = self._try_merge_leaves(nd_l, nd_r)
                            if merged is not None:
                                exact_memo[ekey] = (0, merged)
                                return 0, merged
                        cand = w_b + v_l + v_r
                        if cand < ub:
                            ub = cand
                            best_val = cand
                            best_node = DAGNode(
                                is_leaf=False,
                                feature=feat,
                                threshold=f_thresh[tidx],
                                left=nd_l,
                                right=nd_r,
                            )
                            if best_val <= known_lb:
                                break
                else:
                    _, l0_lo, l0_hi, _, _, u_l0, _, w_l0, _, res_l0, _ = _eval_idx(0)
                    _, _, _, rl_lo, rl_hi, _, u_rl, _, w_rl, _, res_rl = _eval_idx(m - 1)
                    lb_l0 = _fast_epl_lb(l0_lo, l0_hi, res_l0, u_l0, w_l0)
                    lb_rl = _fast_epl_lb(rl_lo, rl_hi, res_rl, u_rl, w_rl)

                    def _search_epl_range(a: int, b: int, lb_la: int, lb_rb: int):
                        nonlocal ub, best_val, best_node, collapsed_leaf
                        if collapsed_leaf is not None or a > b:
                            return
                        if best_node is not None and best_val <= known_lb:
                            return
                        if w_b + lb_la + lb_rb >= ub and (def_impure or ub > w_b or lb_la + lb_rb > 0):
                            self.pruned_intervals += 1
                            self.pruned_splits += (b - a + 1)
                            return

                        mid = (a + b) // 2
                        tidx, l_lo, l_hi, r_lo, r_hi, u_l, u_r, w_l, w_r, res_l, res_r = _eval_idx(mid)
                        lb_lm = max(lb_la, _fast_epl_lb(l_lo, l_hi, res_l, u_l, w_l))
                        lb_rm = max(lb_rb, _fast_epl_lb(r_lo, r_hi, res_r, u_r, w_r))

                        if w_b + lb_lm + lb_rm < ub or (not def_impure and lb_lm + lb_rm == 0):
                            cap_l = ub - w_b - lb_rm
                            v_l, nd_l = _rec(l_lo, l_hi, res_l, u_l, w_l, max(cap_l, 1) if not def_impure else cap_l)
                            if v_l > lb_lm:
                                lb_lm = v_l
                            if nd_l is not None:
                                cap_r = ub - w_b - v_l
                                if cap_r > lb_rm or (nd_l.is_leaf and not def_impure):
                                    v_r, nd_r = _rec(
                                        r_lo, r_hi, res_r, u_r, w_r,
                                        max(cap_r, 1) if (nd_l.is_leaf and not def_impure) else cap_r,
                                    )
                                    if v_r > lb_rm:
                                        lb_rm = v_r
                                    if nd_r is not None:
                                        if nd_l.is_leaf and nd_r.is_leaf:
                                            merged = self._try_merge_leaves(nd_l, nd_r)
                                            if merged is not None:
                                                collapsed_leaf = merged
                                                return
                                        cand = w_b + v_l + v_r
                                        if cand < ub:
                                            ub = cand
                                            best_val = cand
                                            best_node = DAGNode(
                                                is_leaf=False,
                                                feature=feat,
                                                threshold=f_thresh[tidx],
                                                left=nd_l,
                                                right=nd_r,
                                            )
                                            if best_val <= known_lb:
                                                return

                        if collapsed_leaf is not None or (best_node is not None and best_val <= known_lb):
                            return

                        if lb_la + lb_rm <= lb_lm + lb_rb:
                            if a <= mid - 1:
                                _search_epl_range(a, mid - 1, lb_la, lb_rm)
                            if mid + 1 <= b:
                                _search_epl_range(mid + 1, b, lb_lm, lb_rb)
                        else:
                            if mid + 1 <= b:
                                _search_epl_range(mid + 1, b, lb_lm, lb_rb)
                            if a <= mid - 1:
                                _search_epl_range(a, mid - 1, lb_la, lb_rm)

                    _search_epl_range(0, m - 1, lb_l0, lb_rl)

                    if collapsed_leaf is not None:
                        exact_memo[ekey] = (0, collapsed_leaf)
                        return 0, collapsed_leaf

                if best_node is not None and best_val <= known_lb:
                    break

            if best_node is not None:
                exact_memo[ekey] = (best_val, best_node)
                return best_val, best_node

            lb_memo[ekey] = max(known_lb, cap)
            return cap, None

        root_res = self._restrict(self.ens.grid_lo, self.ens.grid_hi)
        if root_res.is_pure:
            return 0.0, self._pure_leaf_from_res(root_res)

        all_u = np.arange(n_uniq, dtype=np.int32)
        if self.use_warm_start:
            greedy_node = self._build_greedy_warm_start()
            # Measure exact integer WPL of greedy_node on X_weight
            greedy_dag = CompiledTreeDAG.from_node(
                greedy_node, self.ens.n_features, self.K, reduce_dag=True, preserve_proba=False
            )
            greedy_wpl = int(round(greedy_dag.expected_path_length(X_weight) * n_samples))
            root_lb_wpl, _ = _epl_lb(self.ens.grid_lo, self.ens.grid_hi, root_res, all_u, n_samples)
            if greedy_wpl <= root_lb_wpl:
                return float(greedy_wpl) / float(n_samples), greedy_node
            opt_wpl, root_node = _rec(self.ens.grid_lo, self.ens.grid_hi, root_res, all_u, n_samples, greedy_wpl)
            if root_node is not None:
                return float(opt_wpl) / float(n_samples), root_node
            return float(greedy_wpl) / float(n_samples), greedy_node

        opt_wpl, root_node = _rec(self.ens.grid_lo, self.ens.grid_hi, root_res, all_u, n_samples, INF)
        assert root_node is not None
        return float(opt_wpl) / float(n_samples), root_node

    # -------------------------------------------------------------------------
    # Objective 4: Exact (Depth, Leaves) Pareto Frontier
    # -------------------------------------------------------------------------
    def solve_pareto(
        self, max_depth_budget: Optional[int] = None
    ) -> Tuple[List[Tuple[int, int, DAGNode]], DAGNode]:
        """Trace the exact (depth, leaves) Pareto frontier sweeping d from D_opt upward."""
        d_opt, _ = self.solve_depth()
        l_opt, l_opt_node = self.solve_leaves()
        d_at_l_opt, _ = _node_depth_and_leaves(l_opt_node)

        if max_depth_budget is None:
            d_hi = d_at_l_opt
        else:
            d_hi = min(int(max_depth_budget), d_at_l_opt)
            if d_hi < d_opt:
                d_hi = d_opt

        if d_at_l_opt <= d_opt:
            return [(d_opt, l_opt, l_opt_node)], l_opt_node

        exact_memo: Dict[Tuple[Tuple, int], Tuple[int, DAGNode]] = {}
        lb_memo: Dict[Tuple[Tuple, int], int] = {}
        unc_l_exact = getattr(self, "_last_l_exact", {})
        unc_l_lb = getattr(self, "_last_l_lb", {})
        unc_d_exact = getattr(self, "_last_d_exact", {})
        unc_d_lb = getattr(self, "_last_d_lb", {})
        nd_depth_cache: Dict[int, int] = {}

        def _cached_depth(nd: DAGNode) -> int:
            oid = id(nd)
            d = nd_depth_cache.get(oid)
            if d is None:
                d, _ = _node_depth_and_leaves(nd)
                nd_depth_cache[oid] = d
            return d

        def _fast_lb_d(lo: Tuple[int, ...], hi: Tuple[int, ...], res: BoxRestriction, d_rem: int) -> int:
            if res.is_pure:
                return 1
            skey = self._state_key(lo, hi, res)
            cached = exact_memo.get((skey, d_rem))
            if cached is not None:
                return cached[0]
            # Check unconstrained exact D / LB D
            de = unc_d_exact.get(skey)
            if de is not None and de[0] > d_rem:
                lb_memo[(skey, d_rem)] = INF
                return INF
            if unc_d_lb.get(skey, 0) > d_rem:
                lb_memo[(skey, d_rem)] = INF
                return INF
            # Check unconstrained exact L (if its depth <= d_rem, it's immediately exact!)
            le = unc_l_exact.get(skey)
            if le is not None:
                l_val, l_nd = le
                if _cached_depth(l_nd) <= d_rem:
                    exact_memo[(skey, d_rem)] = (l_val, l_nd)
                    return l_val
                lb = max(lb_memo.get((skey, d_rem), 1), l_val)
            else:
                lb = max(lb_memo.get((skey, d_rem), 1), unc_l_lb.get(skey, 1))
            if self.use_1d_closed_form and len(res.active_splits) == 1:
                d1, l1, nd1 = self._solve_1d_exact_dl(lo, res)
                if d1 <= d_rem:
                    exact_memo[(skey, d_rem)] = (l1, nd1)
                    return l1
                lb_memo[(skey, d_rem)] = INF
                return INF
            lb_l, lb_d = self._get_lower_bounds(lo, hi, res)
            if lb_d > d_rem:
                lb_memo[(skey, d_rem)] = INF
                return INF
            if lb_l > lb:
                lb = lb_l
            return lb

        def _rec_d(
            lo: Tuple[int, ...],
            hi: Tuple[int, ...],
            res: BoxRestriction,
            d_rem: int,
            cap: int,
        ) -> Tuple[int, Optional[DAGNode]]:
            self._check_timeout()
            self.dp_calls += 1

            if res.is_pure:
                return 1, self._pure_leaf_from_res(res)

            skey = self._state_key(lo, hi, res)
            mkey = (skey, d_rem)
            cached = exact_memo.get(mkey)
            if cached is not None:
                self.cache_hits += 1
                val, nd = cached
                if val < cap:
                    return val, nd
                return val, None

            known_lb = lb_memo.get(mkey, 1)
            if known_lb >= cap:
                self.cache_hits += 1
                return known_lb, None

            # Reuse unconstrained exact D / LB D
            de = unc_d_exact.get(skey)
            if de is not None and de[0] > d_rem:
                lb_memo[mkey] = INF
                return INF, None
            if unc_d_lb.get(skey, 0) > d_rem:
                lb_memo[mkey] = INF
                return INF, None

            # Reuse unconstrained exact L if its depth <= d_rem (provably optimal!)
            le = unc_l_exact.get(skey)
            if le is not None:
                l_val, l_nd = le
                if _cached_depth(l_nd) <= d_rem:
                    exact_memo[mkey] = (l_val, l_nd)
                    self.cache_hits += 1
                    if l_val < cap:
                        return l_val, l_nd
                    return l_val, None
                if l_val > known_lb:
                    known_lb = l_val
                    lb_memo[mkey] = known_lb
                    if known_lb >= cap:
                        return known_lb, None
            else:
                ulb = unc_l_lb.get(skey, 1)
                if ulb > known_lb:
                    known_lb = ulb
                    lb_memo[mkey] = known_lb
                    if known_lb >= cap:
                        return known_lb, None

            if self.use_1d_closed_form and len(res.active_splits) == 1:
                d1, l1, nd1 = self._solve_1d_exact_dl(lo, res)
                if d1 > d_rem:
                    lb_memo[mkey] = INF
                    return INF, None
                exact_memo[mkey] = (l1, nd1)
                if l1 < cap:
                    return l1, nd1
                return l1, None

            lb_l, lb_d = self._get_lower_bounds(lo, hi, res)
            if lb_d > d_rem:
                lb_memo[mkey] = INF
                return INF, None
            if lb_l > known_lb:
                known_lb = lb_l
                lb_memo[mkey] = known_lb
            if known_lb >= cap:
                return known_lb, None

            if d_rem == 0 or cap <= 2:
                feat, splits = next(iter(res.active_splits.items()))
                tidx = splits[len(splits) // 2]
                l_lo, l_hi, r_lo, r_hi = self._split_box(lo, hi, feat, tidx)
                v_l, nd_l = _rec_d(l_lo, l_hi, self._restrict(l_lo, l_hi), 0, 2)
                if nd_l is not None and v_l == 1:
                    v_r, nd_r = _rec_d(r_lo, r_hi, self._restrict(r_lo, r_hi), 0, 2)
                    if nd_r is not None and v_r == 1:
                        merged = self._try_merge_leaves(nd_l, nd_r)
                        if merged is not None:
                            exact_memo[mkey] = (1, merged)
                            return 1, merged
                fail_lb = INF if d_rem == 0 else max(known_lb, 2)
                lb_memo[mkey] = fail_lb
                return fail_lb, None

            max_possible = (1 << d_rem) + 1 if d_rem < 25 else INF
            ub = cap if cap < max_possible else max_possible
            best_val = INF
            best_node: Optional[DAGNode] = None
            collapsed_leaf: Optional[DAGNode] = None
            cd = d_rem - 1

            for feat, splits in self._ordered_features(res):
                m = len(splits)
                f_thresh = self._py_thresholds[feat]

                if not self.use_interval_pruning or m <= 1:
                    for k in range(m):
                        tidx = splits[k]
                        l_lo, l_hi, r_lo, r_hi = self._split_box(lo, hi, feat, tidx)
                        res_l = self._restrict(l_lo, l_hi)
                        cap_l = ub - 1
                        if cap_l <= 1 and known_lb >= 2:
                            continue
                        v_l, nd_l = _rec_d(l_lo, l_hi, res_l, cd, max(cap_l, 2) if known_lb < 2 else cap_l)
                        if nd_l is None:
                            continue
                        cap_r = ub - v_l
                        if cap_r <= 1 and not (v_l == 1 and known_lb < 2):
                            continue
                        res_r = self._restrict(r_lo, r_hi)
                        v_r, nd_r = _rec_d(r_lo, r_hi, res_r, cd, max(cap_r, 2) if (v_l == 1 and known_lb < 2) else cap_r)
                        if nd_r is None:
                            continue
                        if v_l == 1 and v_r == 1:
                            merged = self._try_merge_leaves(nd_l, nd_r)
                            if merged is not None:
                                exact_memo[mkey] = (1, merged)
                                return 1, merged
                        cand = v_l + v_r
                        if cand < ub:
                            ub = cand
                            best_val = cand
                            best_node = DAGNode(
                                is_leaf=False,
                                feature=feat,
                                threshold=f_thresh[tidx],
                                left=nd_l,
                                right=nd_r,
                            )
                            if best_val <= known_lb:
                                break
                else:
                    l0_lo, l0_hi, _, _ = self._split_box(lo, hi, feat, splits[0])
                    _, _, rl_lo, rl_hi = self._split_box(lo, hi, feat, splits[m - 1])
                    lb_l0 = _fast_lb_d(l0_lo, l0_hi, self._restrict(l0_lo, l0_hi), cd)
                    lb_rl = _fast_lb_d(rl_lo, rl_hi, self._restrict(rl_lo, rl_hi), cd)

                    def _search_d_range(a: int, b: int, lb_la: int, lb_rb: int):
                        nonlocal ub, best_val, best_node, collapsed_leaf
                        if collapsed_leaf is not None or a > b:
                            return
                        if best_node is not None and best_val <= known_lb:
                            return
                        if lb_la + lb_rb >= ub and (ub > 2 or lb_la + lb_rb > 2):
                            self.pruned_intervals += 1
                            self.pruned_splits += (b - a + 1)
                            return

                        mid = (a + b) // 2
                        tidx = splits[mid]
                        l_lo, l_hi, r_lo, r_hi = self._split_box(lo, hi, feat, tidx)
                        res_l = self._restrict(l_lo, l_hi)
                        res_r = self._restrict(r_lo, r_hi)
                        lb_lm = max(lb_la, _fast_lb_d(l_lo, l_hi, res_l, cd))
                        lb_rm = max(lb_rb, _fast_lb_d(r_lo, r_hi, res_r, cd))

                        if lb_lm + lb_rm < ub or (ub <= 2 and lb_lm + lb_rm <= 2):
                            cap_l = ub - lb_rm
                            v_l, nd_l = _rec_d(l_lo, l_hi, res_l, cd, max(cap_l, 2) if known_lb < 2 else cap_l)
                            if v_l > lb_lm:
                                lb_lm = v_l
                            if nd_l is not None:
                                cap_r = ub - v_l
                                if cap_r > lb_rm or (v_l == 1 and known_lb < 2):
                                    v_r, nd_r = _rec_d(
                                        r_lo, r_hi, res_r, cd,
                                        max(cap_r, 2) if (v_l == 1 and known_lb < 2) else cap_r,
                                    )
                                    if v_r > lb_rm:
                                        lb_rm = v_r
                                    if nd_r is not None:
                                        if v_l == 1 and v_r == 1:
                                            merged = self._try_merge_leaves(nd_l, nd_r)
                                            if merged is not None:
                                                collapsed_leaf = merged
                                                return
                                        cand = v_l + v_r
                                        if cand < ub:
                                            ub = cand
                                            best_val = cand
                                            best_node = DAGNode(
                                                is_leaf=False,
                                                feature=feat,
                                                threshold=f_thresh[tidx],
                                                left=nd_l,
                                                right=nd_r,
                                            )
                                            if best_val <= known_lb:
                                                return

                        if collapsed_leaf is not None or (best_node is not None and best_val <= known_lb):
                            return

                        if lb_la + lb_rm <= lb_lm + lb_rb:
                            if a <= mid - 1:
                                _search_d_range(a, mid - 1, lb_la, lb_rm)
                            if mid + 1 <= b:
                                _search_d_range(mid + 1, b, lb_lm, lb_rb)
                        else:
                            if mid + 1 <= b:
                                _search_d_range(mid + 1, b, lb_lm, lb_rb)
                            if a <= mid - 1:
                                _search_d_range(a, mid - 1, lb_la, lb_rm)

                    _search_d_range(0, m - 1, lb_l0, lb_rl)

                    if collapsed_leaf is not None:
                        exact_memo[mkey] = (1, collapsed_leaf)
                        return 1, collapsed_leaf

                if best_node is not None and best_val <= known_lb:
                    break

            if best_node is not None:
                exact_memo[mkey] = (best_val, best_node)
                return best_val, best_node

            fail_lb = INF if cap >= max_possible else max(known_lb, cap)
            lb_memo[mkey] = fail_lb
            return fail_lb, None

        root_res = self._restrict(self.ens.grid_lo, self.ens.grid_hi)
        frontier: List[Tuple[int, int, DAGNode]] = []
        prev_l = INF

        for d in range(d_opt, d_hi + 1):
            if d == d_at_l_opt:
                if l_opt < prev_l:
                    frontier.append((d, l_opt, l_opt_node))
                break
            cap_d = prev_l if prev_l < INF else INF
            val_l, nd = _rec_d(self.ens.grid_lo, self.ens.grid_hi, root_res, d, cap_d)
            if nd is not None and val_l < prev_l:
                frontier.append((d, val_l, nd))
                prev_l = val_l
                if val_l <= l_opt:
                    break

        primary_node = frontier[-1][2] if frontier else l_opt_node
        return frontier, primary_node

    # -------------------------------------------------------------------------
    # Fast Exact Fallback (if time_limit_s is hit)
    # -------------------------------------------------------------------------
    def build_fast_exact_fallback(self) -> DAGNode:
        memo: Dict[Tuple, DAGNode] = {}

        def _fb(lo: Tuple[int, ...], hi: Tuple[int, ...]) -> DAGNode:
            res = self.ens.restrict_box(lo, hi, proba_eps=self.eff_eps)
            if res.is_pure:
                return self._pure_leaf_from_res(res)
            ck = res.canonical_key
            nd = memo.get(ck)
            if nd is not None:
                return nd
            feat, splits = self._ordered_features(res)[0]
            tidx = splits[len(splits) // 2]
            l_lo, l_hi, r_lo, r_hi = self._split_box(lo, hi, feat, tidx)
            nd_l = _fb(l_lo, l_hi)
            nd_r = _fb(r_lo, r_hi)
            merged = self._try_merge_leaves(nd_l, nd_r)
            if merged is not None:
                memo[ck] = merged
                return merged
            nd = DAGNode(
                is_leaf=False,
                feature=feat,
                threshold=self._py_thresholds[feat][tidx],
                left=nd_l,
                right=nd_r,
            )
            memo[ck] = nd
            return nd

        return _fb(self.ens.grid_lo, self.ens.grid_hi)


def solve_exact_dp(
    ens: EnsembleIR,
    objective: str = "L",
    *,
    X_weight: Optional[np.ndarray] = None,
    max_depth_budget: Optional[int] = None,
    proba_eps: Optional[float] = None,
    use_canonical_key: bool = True,
    use_vote_interval_purity: bool = True,
    use_interval_pruning: bool = True,
    use_1d_lb: bool = True,
    use_1d_closed_form: bool = True,
    use_warm_start: bool = True,
    build_tree: bool = True,
    max_unroll_leaves: int = 200_000,
    time_limit_s: float = 30.0,
) -> ExactDPResult:
    """Solve for an exact optimal Born-Again Tree & Born-Again DAG."""
    valid_objectives = {"D", "L", "EPL", "pareto", "D_proba", "L_proba"}
    if objective not in valid_objectives:
        raise ValueError(f"Unknown objective {objective!r}; expected one of {sorted(valid_objectives)}")

    preserve_proba = objective in {"D_proba", "L_proba"}
    if preserve_proba:
        if proba_eps is None:
            raise ValueError(f"proba_eps must be provided for objective={objective!r}")
    else:
        proba_eps = None

    if objective == "EPL" and X_weight is None:
        raise ValueError("X_weight must be provided for objective='EPL'")

    solver = _ExactDPSolver(
        ens=ens,
        proba_eps=proba_eps,
        use_canonical_key=use_canonical_key,
        use_vote_interval_purity=use_vote_interval_purity,
        use_interval_pruning=use_interval_pruning,
        use_1d_lb=use_1d_lb,
        use_1d_closed_form=use_1d_closed_form,
        use_warm_start=use_warm_start,
        time_limit_s=time_limit_s,
    )

    is_optimal = True
    pareto_entries: Optional[List[Dict]] = None
    opt_val: float = 0.0

    try:
        if objective in {"D", "D_proba"}:
            opt_val, root_node = solver.solve_depth()
        elif objective in {"L", "L_proba"}:
            opt_val, root_node = solver.solve_leaves()
        elif objective == "EPL":
            opt_val, root_node = solver.solve_epl(X_weight)
        elif objective == "pareto":
            frontier, root_node = solver.solve_pareto(max_depth_budget=max_depth_budget)
            pareto_entries = []
            for d_val, l_val, nd in frontier:
                dag_i = CompiledTreeDAG.from_node(
                    nd, ens.n_features, ens.n_classes, reduce_dag=True, preserve_proba=False
                )
                tree_i = (
                    CompiledTreeDAG.from_node(
                        nd, ens.n_features, ens.n_classes, reduce_dag=False, preserve_proba=False
                    )
                    if build_tree and dag_i.n_tree_leaves <= max_unroll_leaves
                    else None
                )
                pareto_entries.append(
                    {
                        "depth_budget": int(d_val),
                        "actual_depth": int(dag_i.max_depth),
                        "tree_leaves": int(dag_i.n_tree_leaves),
                        "dag_nodes": int(dag_i.n_nodes),
                        "dag_internal_nodes": int(dag_i.n_internal_nodes),
                        "dag": dag_i,
                        "tree": tree_i,
                    }
                )
            opt_val = float(pareto_entries[-1]["tree_leaves"]) if pareto_entries else 0.0
    except _DPTimeout:
        is_optimal = False
        root_node = solver.build_fast_exact_fallback()
        opt_val = float("nan")

    solve_time_s = time.perf_counter() - solver.t_start

    dag = CompiledTreeDAG.from_node(
        root_node,
        n_features=ens.n_features,
        n_classes=ens.n_classes,
        reduce_dag=True,
        preserve_proba=preserve_proba,
    )
    tree: Optional[CompiledTreeDAG] = None
    if build_tree and dag.n_tree_leaves <= max_unroll_leaves:
        tree = CompiledTreeDAG.from_node(
            root_node,
            n_features=ens.n_features,
            n_classes=ens.n_classes,
            reduce_dag=False,
            preserve_proba=preserve_proba,
        )

    return ExactDPResult(
        objective=objective,
        tree=tree,
        dag=dag,
        optimal_value=float(opt_val),
        is_optimal=is_optimal,
        dp_calls=solver.dp_calls,
        cache_hits=solver.cache_hits,
        pruned_intervals=solver.pruned_intervals,
        pruned_splits=solver.pruned_splits,
        purity_hits=solver.purity_hits,
        solve_time_s=solve_time_s,
        pareto_frontier=pareto_entries,
    )
