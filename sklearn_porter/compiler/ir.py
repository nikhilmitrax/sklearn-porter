"""Unified Ensemble & Decision DAG Intermediate Representation (IR) for sklearn-porter.

Provides:
- TreeIR & EnsembleIR: exact float32-aligned soft-probability ensemble representation
  with pre-indexed hyperplane grid, O(tree_size) box restriction, polynomial-time
  vote-interval purity certification, dead-threshold pruning, canonical functional-state
  memoization keys, and ε-envelope predict_proba purity checks.
- DAGNode, CompiledTreeDAG, FactoredEnsembleDAG: flat-array Tree/DAG representations
  with bottom-up Bryant DAG reduction (sub-DAG deduplication + redundant split removal)
  and drop-in serialization to sklearn-porter's DecisionTreeClassifier / RandomForestClassifier
  `model_data` format across all 6 target languages.
- CompilationReport: structured telemetry returned after ensemble compilation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np


EPS = 1e-11


@dataclass
class CompilationReport:
    """Structured summary of an ensemble compilation pass."""
    mode: str
    strategy: str
    original_n_trees: int
    original_total_nodes: int
    compiled_n_models: int
    compiled_total_nodes: int
    compiled_tree_leaves: int
    max_depth: int
    expected_path_length: Optional[float]
    certified: bool
    preserve_proba: bool
    proba_eps: Optional[float]
    fidelity_calib: Optional[float]
    proba_mae_calib: Optional[float]
    solve_time_s: float


@dataclass
class TreeIR:
    """Compact array representation of a single decision tree with pre-indexed thresholds."""
    children_left: np.ndarray    # int32, -1 for leaf
    children_right: np.ndarray   # int32, -1 for leaf
    feature: np.ndarray          # int32, -2 for leaf
    threshold: np.ndarray        # float64, -2.0 for leaf
    thresh_idx: np.ndarray       # int32, index into EnsembleIR.thresholds[feat], -1 for leaf
    values: np.ndarray           # float64 shape (n_nodes, n_classes): normalized class probs per node
    weight: float = 1.0

    @property
    def n_nodes(self) -> int:
        return int(len(self.children_left))

    @property
    def n_leaves(self) -> int:
        return int(np.sum(self.children_left == -1))

    @property
    def max_depth(self) -> int:
        def _depth(u: int) -> int:
            if self.children_left[u] == -1:
                return 0
            return 1 + max(_depth(int(self.children_left[u])), _depth(int(self.children_right[u])))
        return _depth(0)

    def predict_proba_single(self, x: np.ndarray) -> np.ndarray:
        u = 0
        while self.children_left[u] != -1:
            if float(np.float32(x[self.feature[u]])) <= self.threshold[u]:
                u = int(self.children_left[u])
            else:
                u = int(self.children_right[u])
        return self.values[u]

    def predict_proba_batch(self, X: np.ndarray) -> np.ndarray:
        X32 = np.asarray(X, dtype=np.float32)
        n = X32.shape[0]
        nodes = np.zeros(n, dtype=np.int32)
        cl = self.children_left
        cr = self.children_right
        feat = self.feature
        thr = self.threshold
        while True:
            internal = cl[nodes] != -1
            if not np.any(internal):
                break
            idx = np.nonzero(internal)[0]
            u = nodes[idx]
            go_left = X32[idx, feat[u]] <= thr[u]
            nodes[idx] = np.where(go_left, cl[u], cr[u])
        return self.values[nodes]


@dataclass
class BoxRestriction:
    """Result of restricting an entire ensemble to an axis-aligned grid box B = (lo, hi)."""
    is_pure: bool
    pure_class: int
    pure_proba: Optional[np.ndarray]
    alive_classes: Tuple[int, ...]
    base_votes: np.ndarray
    active_trees: Tuple[int, ...]
    active_sub_ids: Tuple[int, ...]
    active_splits: Dict[int, List[int]]
    leaf_min_vals: np.ndarray
    leaf_max_vals: np.ndarray
    canonical_key: Tuple
    proba_spread: float


class EnsembleIR:
    """Unified IR for a weighted tree ensemble over an axis-aligned hyperplane grid."""

    def __init__(
        self,
        trees: List[TreeIR],
        n_features: int,
        n_classes: int,
        thresholds: List[np.ndarray],
        weights: Optional[np.ndarray] = None,
    ):
        self.trees = trees
        self.n_features = int(n_features)
        self.n_classes = int(n_classes)
        self.thresholds = thresholds
        if weights is None:
            self.weights = np.array([t.weight for t in trees], dtype=np.float64)
        else:
            self.weights = np.asarray(weights, dtype=np.float64)
            for t, w in zip(self.trees, self.weights):
                t.weight = float(w)

        self.grid_hi = tuple(int(len(h)) for h in self.thresholds)
        self.grid_lo = tuple(0 for _ in range(self.n_features))

        self.cell_reps: List[np.ndarray] = []
        for h in self.thresholds:
            if len(h) == 0:
                self.cell_reps.append(np.array([0.0], dtype=np.float64))
            else:
                reps = np.empty(len(h) + 1, dtype=np.float64)
                reps[0] = h[0] - 1.0
                for k in range(1, len(h)):
                    reps[k] = 0.5 * (h[k - 1] + h[k])
                reps[-1] = h[-1] + 1.0
                self.cell_reps.append(reps)

        self._sub_table: Dict[Tuple, int] = {}
        self._sub_leaf_val: Dict[int, np.ndarray] = {}
        self._sub_minmax: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        self._sub_pair_min: Dict[int, np.ndarray] = {}
        self._next_sub_id = 1

    @classmethod
    def from_sklearn_ensemble(cls, rf, weights: Optional[np.ndarray] = None) -> "EnsembleIR":
        """Build exact EnsembleIR from a fitted RandomForestClassifier or ExtraTreesClassifier."""
        estimators = list(rf.estimators_)
        n_estimators = len(estimators)
        n_features = getattr(rf, "n_features_in_", None)
        if n_features is None:
            n_features = getattr(estimators[0], "n_features_in_", None)
        if n_features is None:
            n_features = getattr(estimators[0], "n_features_", estimators[0].tree_.n_features)
        n_features = int(n_features)
        n_classes = int(rf.n_classes_)

        if weights is None:
            w_arr = np.full(n_estimators, 1.0 / n_estimators, dtype=np.float64)
        else:
            w_arr = np.asarray(weights, dtype=np.float64)

        raw_thresh: List[set] = [set() for _ in range(n_features)]
        for idx, est in enumerate(estimators):
            if w_arr[idx] == 0.0:
                continue
            tr = est.tree_
            for u in range(tr.node_count):
                if tr.children_left[u] != -1:
                    raw_thresh[int(tr.feature[u])].add(float(tr.threshold[u]))

        thresholds = [np.array(sorted(s), dtype=np.float64) for s in raw_thresh]
        thresh_maps = [{float(val): i for i, val in enumerate(h)} for h in thresholds]

        trees: List[TreeIR] = []
        active_weights: List[float] = []
        for idx, est in enumerate(estimators):
            if w_arr[idx] == 0.0:
                continue
            tr = est.tree_
            cl = tr.children_left.astype(np.int32).copy()
            cr = tr.children_right.astype(np.int32).copy()
            feat = tr.feature.astype(np.int32).copy()
            thr = tr.threshold.astype(np.float64).copy()
            tidx = np.full(tr.node_count, -1, dtype=np.int32)
            for u in range(tr.node_count):
                if cl[u] != -1:
                    tidx[u] = thresh_maps[int(feat[u])][float(thr[u])]

            raw_vals = tr.value[:, 0, :].astype(np.float64)
            row_sums = raw_vals.sum(axis=1, keepdims=True)
            row_sums = np.where(row_sums == 0.0, 1.0, row_sums)
            probs = raw_vals / row_sums

            trees.append(TreeIR(
                children_left=cl,
                children_right=cr,
                feature=feat,
                threshold=thr,
                thresh_idx=tidx,
                values=probs,
                weight=float(w_arr[idx]),
            ))
            active_weights.append(float(w_arr[idx]))

        return cls(
            trees=trees,
            n_features=n_features,
            n_classes=n_classes,
            thresholds=thresholds,
            weights=np.array(active_weights, dtype=np.float64),
        )

    from_sklearn_rf = from_sklearn_ensemble

    def subset(self, tree_indices: Sequence[int], weights: Optional[Sequence[float]] = None) -> "EnsembleIR":
        """Create a compact sub-ensemble IR containing only the specified trees."""
        selected_trees = [self.trees[i] for i in tree_indices]
        if weights is None:
            w_arr = np.array([self.weights[i] for i in tree_indices], dtype=np.float64)
        else:
            w_arr = np.asarray(weights, dtype=np.float64)

        raw_thresh: List[set] = [set() for _ in range(self.n_features)]
        for t, w in zip(selected_trees, w_arr):
            if w == 0.0:
                continue
            for u in range(t.n_nodes):
                if t.children_left[u] != -1:
                    raw_thresh[int(t.feature[u])].add(float(t.threshold[u]))

        thresholds = [np.array(sorted(s), dtype=np.float64) for s in raw_thresh]
        thresh_maps = [{float(val): i for i, val in enumerate(h)} for h in thresholds]

        new_trees: List[TreeIR] = []
        new_weights: List[float] = []
        for t, w in zip(selected_trees, w_arr):
            if w == 0.0:
                continue
            tidx = np.full(t.n_nodes, -1, dtype=np.int32)
            for u in range(t.n_nodes):
                if t.children_left[u] != -1:
                    tidx[u] = thresh_maps[int(t.feature[u])][float(t.threshold[u])]
            new_trees.append(TreeIR(
                children_left=t.children_left.copy(),
                children_right=t.children_right.copy(),
                feature=t.feature.copy(),
                threshold=t.threshold.copy(),
                thresh_idx=tidx,
                values=t.values.copy(),
                weight=float(w),
            ))
            new_weights.append(float(w))

        return EnsembleIR(
            trees=new_trees,
            n_features=self.n_features,
            n_classes=self.n_classes,
            thresholds=thresholds,
            weights=np.array(new_weights, dtype=np.float64),
        )

    @property
    def n_trees(self) -> int:
        return len(self.trees)

    @property
    def total_nodes(self) -> int:
        return sum(t.n_nodes for t in self.trees)

    @property
    def total_leaves(self) -> int:
        return sum(t.n_leaves for t in self.trees)

    @property
    def total_hyperplanes(self) -> int:
        return sum(len(h) for h in self.thresholds)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X32 = np.asarray(X, dtype=np.float32)
        out = np.zeros((X32.shape[0], self.n_classes), dtype=np.float64)
        for t in self.trees:
            out += t.weight * t.predict_proba_batch(X32)
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def eval_cell_proba(self, cell: Sequence[int]) -> np.ndarray:
        x = np.array([self.cell_reps[j][cell[j]] for j in range(self.n_features)], dtype=np.float64)
        out = np.zeros(self.n_classes, dtype=np.float64)
        for t in self.trees:
            u = 0
            while t.children_left[u] != -1:
                if x[t.feature[u]] <= t.threshold[u]:
                    u = int(t.children_left[u])
                else:
                    u = int(t.children_right[u])
            out += t.weight * t.values[u]
        return out

    def eval_cell_class(self, cell: Sequence[int]) -> int:
        return int(np.argmax(self.eval_cell_proba(cell)))

    def points_to_cells(self, X: np.ndarray) -> np.ndarray:
        X32 = np.asarray(X, dtype=np.float32)
        cells = np.zeros((X32.shape[0], self.n_features), dtype=np.int32)
        for j in range(self.n_features):
            h = self.thresholds[j]
            if len(h) > 0:
                cells[:, j] = np.searchsorted(h, X32[:, j], side="left")
        return cells

    def _intern_leaf(self, tree_idx: int, val: np.ndarray) -> int:
        key = ("L", tree_idx, tuple(np.round(val, 12).tolist()))
        sid = self._sub_table.get(key)
        if sid is None:
            sid = self._next_sub_id
            self._next_sub_id += 1
            self._sub_table[key] = sid
            self._sub_leaf_val[sid] = val
            self._sub_minmax[sid] = (val, val)
            self._sub_pair_min[sid] = val[:, None] - val[None, :]
        return sid

    def _intern_node(self, tree_idx: int, feat: int, tidx: int, left_id: int, right_id: int) -> int:
        if left_id == right_id:
            return left_id
        key = ("N", tree_idx, feat, tidx, left_id, right_id)
        sid = self._sub_table.get(key)
        if sid is None:
            sid = self._next_sub_id
            self._next_sub_id += 1
            self._sub_table[key] = sid
            lmin, lmax = self._sub_minmax[left_id]
            rmin, rmax = self._sub_minmax[right_id]
            self._sub_minmax[sid] = (np.minimum(lmin, rmin), np.maximum(lmax, rmax))
            self._sub_pair_min[sid] = np.minimum(
                self._sub_pair_min[left_id],
                self._sub_pair_min[right_id],
            )
        return sid

    def restrict_box(
        self,
        lo: Tuple[int, ...],
        hi: Tuple[int, ...],
        proba_eps: Optional[float] = None,
    ) -> BoxRestriction:
        """Restrict ensemble to axis-aligned grid box [lo, hi]."""
        K = self.n_classes
        base_votes = np.zeros(K, dtype=np.float64)
        active_trees: List[int] = []
        active_sub_ids: List[int] = []
        active_splits_sets: Dict[int, set] = {}

        sum_min = np.zeros(K, dtype=np.float64)
        sum_max = np.zeros(K, dtype=np.float64)
        sum_pair_min = np.zeros((K, K), dtype=np.float64)

        for t_idx, tree in enumerate(self.trees):
            cl = tree.children_left
            cr = tree.children_right
            feat = tree.feature
            tidx_arr = tree.thresh_idx
            vals = tree.values
            w = tree.weight

            local_splits: List[Tuple[int, int]] = []

            def _walk(u: int) -> int:
                if cl[u] == -1:
                    return self._intern_leaf(t_idx, vals[u])
                f = int(feat[u])
                ti = int(tidx_arr[u])
                if hi[f] <= ti:
                    return _walk(int(cl[u]))
                if lo[f] > ti:
                    return _walk(int(cr[u]))
                lid = _walk(int(cl[u]))
                rid = _walk(int(cr[u]))
                if lid == rid:
                    return lid
                local_splits.append((f, ti))
                return self._intern_node(t_idx, f, ti, lid, rid)

            root_sid = _walk(0)
            if root_sid in self._sub_leaf_val:
                base_votes += w * self._sub_leaf_val[root_sid]
            else:
                active_trees.append(t_idx)
                active_sub_ids.append(root_sid)
                tmin, tmax = self._sub_minmax[root_sid]
                sum_min += w * tmin
                sum_max += w * tmax
                sum_pair_min += w * self._sub_pair_min[root_sid]
                for f, ti in local_splits:
                    s = active_splits_sets.get(f)
                    if s is None:
                        active_splits_sets[f] = {ti}
                    else:
                        s.add(ti)

        total_min = base_votes + sum_min
        total_max = base_votes + sum_max
        proba_spread = float(np.max(total_max - total_min))

        if proba_eps is not None:
            if proba_spread <= 2.0 * proba_eps + EPS:
                mid = 0.5 * (total_min + total_max)
                s = mid.sum()
                if s > 0:
                    mid = mid / s
                return BoxRestriction(
                    is_pure=True,
                    pure_class=int(np.argmax(mid)),
                    pure_proba=mid,
                    alive_classes=(int(np.argmax(mid)),),
                    base_votes=base_votes,
                    active_trees=(),
                    active_sub_ids=(),
                    active_splits={},
                    leaf_min_vals=total_min,
                    leaf_max_vals=total_max,
                    canonical_key=("PURE_PROBA", tuple(np.round(mid, 6).tolist())),
                    proba_spread=proba_spread,
                )

        pair_lb = (base_votes[:, None] - base_votes[None, :]) + sum_pair_min

        alive: List[int] = []
        for c in range(K):
            dominated = False
            for cp in range(K):
                if cp == c:
                    continue
                if cp < c:
                    if pair_lb[cp, c] >= -EPS and (pair_lb[cp, c] > EPS or len(active_trees) == 0):
                        dominated = True
                        break
                else:
                    if pair_lb[cp, c] > EPS:
                        dominated = True
                        break
            if not dominated:
                alive.append(c)

        if not alive:
            alive = [int(np.argmax(0.5 * (total_min + total_max)))]

        is_pure = (len(alive) == 1) and (proba_eps is None)
        pure_class = alive[0] if len(alive) == 1 else -1

        if is_pure:
            mid = 0.5 * (total_min + total_max)
            s = mid.sum()
            if s > 0:
                mid = mid / s
            return BoxRestriction(
                is_pure=True,
                pure_class=pure_class,
                pure_proba=mid,
                alive_classes=(pure_class,),
                base_votes=base_votes,
                active_trees=(),
                active_sub_ids=(),
                active_splits={},
                leaf_min_vals=total_min,
                leaf_max_vals=total_max,
                canonical_key=("PURE", pure_class),
                proba_spread=proba_spread,
            )

        c0 = alive[0]
        if proba_eps is None:
            rel_offsets = []
            for c in alive[1:]:
                diff = float(base_votes[c] - base_votes[c0])
                max_swing = float(
                    np.max(np.abs(sum_pair_min[c, c0]))
                    + np.max(np.abs(sum_pair_min[c0, c]))
                    + 1e-6
                )
                if diff > max_swing:
                    rel_offsets.append(1e9)
                elif diff < -max_swing:
                    rel_offsets.append(-1e9)
                else:
                    rel_offsets.append(round(diff, 9))
            canonical_key = (tuple(alive), tuple(active_sub_ids), tuple(rel_offsets))
        else:
            canonical_key = (
                tuple(active_sub_ids),
                tuple(np.round(base_votes, 7).tolist()),
            )

        active_splits = {f: sorted(s) for f, s in active_splits_sets.items()}
        return BoxRestriction(
            is_pure=False,
            pure_class=-1,
            pure_proba=None,
            alive_classes=tuple(alive),
            base_votes=base_votes,
            active_trees=tuple(active_trees),
            active_sub_ids=tuple(active_sub_ids),
            active_splits=active_splits,
            leaf_min_vals=total_min,
            leaf_max_vals=total_max,
            canonical_key=canonical_key,
            proba_spread=proba_spread,
        )


@dataclass
class DAGNode:
    """Mutable builder node (either leaf or internal test x[feature] <= threshold)."""
    is_leaf: bool
    pred_class: int = -1
    proba: Optional[Tuple[float, ...]] = None
    feature: int = -2
    threshold: float = -2.0
    left: Optional["DAGNode"] = None
    right: Optional["DAGNode"] = None


class CompiledTreeDAG:
    """Flat-array Decision Tree or Reduced Decision DAG (drop-in for sklearn-porter)."""

    def __init__(
        self,
        lefts: np.ndarray,
        rights: np.ndarray,
        features: np.ndarray,
        thresholds: np.ndarray,
        classes: np.ndarray,
        pred_classes: np.ndarray,
        n_features: int,
        n_classes: int,
        is_dag: bool = False,
    ):
        self.lefts = np.asarray(lefts, dtype=np.int32)
        self.rights = np.asarray(rights, dtype=np.int32)
        self.features = np.asarray(features, dtype=np.int32)
        self.thresholds = np.asarray(thresholds, dtype=np.float64)
        self.classes = np.asarray(classes, dtype=np.float64)
        self.pred_classes = np.asarray(pred_classes, dtype=np.int32)
        self.n_features = int(n_features)
        self.n_classes = int(n_classes)
        self.is_dag = bool(is_dag)

    @classmethod
    def from_node(
        cls,
        root: DAGNode,
        n_features: int,
        n_classes: int,
        reduce_dag: bool = True,
        preserve_proba: bool = False,
    ) -> "CompiledTreeDAG":
        """Compile a DAGNode graph into flat arrays with optional Bryant DAG reduction."""
        lefts: List[int] = []
        rights: List[int] = []
        features: List[int] = []
        thresholds: List[float] = []
        classes: List[List[float]] = []
        pred_classes: List[int] = []

        if reduce_dag:
            intern_table: Dict[Tuple, int] = {}
            visited_obj: Dict[int, int] = {}

            def _build_dag(node: DAGNode) -> int:
                oid = id(node)
                if oid in visited_obj:
                    return visited_obj[oid]
                if node.is_leaf:
                    if preserve_proba and node.proba is not None:
                        cvec = [max(0.0, float(v)) for v in node.proba]
                        s = sum(cvec)
                        if s > 0:
                            cvec = [v / s for v in cvec]
                        pc = int(node.pred_class) if node.pred_class >= 0 else int(np.argmax(cvec))
                        key = ("L", pc, tuple(round(v, 6) for v in cvec))
                    else:
                        pc = int(node.pred_class)
                        key = ("L", pc)
                        cvec = [0.0] * n_classes
                        cvec[pc] = 1.0
                    nid = intern_table.get(key)
                    if nid is None:
                        nid = len(lefts)
                        lefts.append(-1)
                        rights.append(-1)
                        features.append(-2)
                        thresholds.append(-2.0)
                        classes.append(cvec)
                        pred_classes.append(pc)
                        intern_table[key] = nid
                    visited_obj[oid] = nid
                    return nid

                lid = _build_dag(node.left)
                rid = _build_dag(node.right)
                if lid == rid:
                    visited_obj[oid] = lid
                    return lid

                key = ("N", int(node.feature), round(float(node.threshold), 12), lid, rid)
                nid = intern_table.get(key)
                if nid is None:
                    nid = len(lefts)
                    lefts.append(lid)
                    rights.append(rid)
                    features.append(int(node.feature))
                    thresholds.append(float(node.threshold))
                    classes.append([0.0] * n_classes)
                    pred_classes.append(-1)
                    intern_table[key] = nid
                visited_obj[oid] = nid
                return nid

            root_id = _build_dag(root)
            return cls._reindex_from_root(
                root_id, lefts, rights, features, thresholds, classes, pred_classes,
                n_features, n_classes, is_dag=True,
            )

        def _build_tree(node: DAGNode) -> int:
            if node.is_leaf:
                if preserve_proba and node.proba is not None:
                    cvec = [max(0.0, float(v)) for v in node.proba]
                    s = sum(cvec)
                    if s > 0:
                        cvec = [v / s for v in cvec]
                    pc = int(node.pred_class) if node.pred_class >= 0 else int(np.argmax(cvec))
                else:
                    pc = int(node.pred_class)
                    cvec = [0.0] * n_classes
                    cvec[pc] = 1.0
                nid = len(lefts)
                lefts.append(-1)
                rights.append(-1)
                features.append(-2)
                thresholds.append(-2.0)
                classes.append(cvec)
                pred_classes.append(pc)
                return nid

            nid = len(lefts)
            lefts.append(-1)
            rights.append(-1)
            features.append(int(node.feature))
            thresholds.append(float(node.threshold))
            classes.append([0.0] * n_classes)
            pred_classes.append(-1)

            lid = _build_tree(node.left)
            rid = _build_tree(node.right)
            lefts[nid] = lid
            rights[nid] = rid
            return nid

        _build_tree(root)
        return cls(
            lefts=np.array(lefts, dtype=np.int32),
            rights=np.array(rights, dtype=np.int32),
            features=np.array(features, dtype=np.int32),
            thresholds=np.array(thresholds, dtype=np.float64),
            classes=np.array(classes, dtype=np.float64),
            pred_classes=np.array(pred_classes, dtype=np.int32),
            n_features=n_features,
            n_classes=n_classes,
            is_dag=False,
        )

    @classmethod
    def _reindex_from_root(
        cls,
        root_id: int,
        lefts: List[int],
        rights: List[int],
        features: List[int],
        thresholds: List[float],
        classes: List[List[float]],
        pred_classes: List[int],
        n_features: int,
        n_classes: int,
        is_dag: bool,
    ) -> "CompiledTreeDAG":
        mapping: Dict[int, int] = {}
        new_lefts: List[int] = []
        new_rights: List[int] = []
        new_features: List[int] = []
        new_thresholds: List[float] = []
        new_classes: List[List[float]] = []
        new_pred: List[int] = []

        def _dfs(old_id: int) -> int:
            if old_id in mapping:
                return mapping[old_id]
            new_id = len(new_lefts)
            mapping[old_id] = new_id
            new_lefts.append(-1)
            new_rights.append(-1)
            new_features.append(features[old_id])
            new_thresholds.append(thresholds[old_id])
            new_classes.append(classes[old_id])
            new_pred.append(pred_classes[old_id])
            if lefts[old_id] != -1:
                new_lefts[new_id] = _dfs(lefts[old_id])
                new_rights[new_id] = _dfs(rights[old_id])
            return new_id

        _dfs(root_id)
        return cls(
            lefts=np.array(new_lefts, dtype=np.int32),
            rights=np.array(new_rights, dtype=np.int32),
            features=np.array(new_features, dtype=np.int32),
            thresholds=np.array(new_thresholds, dtype=np.float64),
            classes=np.array(new_classes, dtype=np.float64),
            pred_classes=np.array(new_pred, dtype=np.int32),
            n_features=n_features,
            n_classes=n_classes,
            is_dag=is_dag,
        )

    @classmethod
    def from_tree_ir(cls, tree: TreeIR, n_features: int, n_classes: int, reduce_dag: bool = True) -> "CompiledTreeDAG":
        """Convert a single TreeIR directly into a CompiledTreeDAG."""
        def _build(u: int) -> DAGNode:
            if tree.children_left[u] == -1:
                p = tuple(float(v) for v in tree.values[u])
                return DAGNode(is_leaf=True, pred_class=int(np.argmax(tree.values[u])), proba=p)
            return DAGNode(
                is_leaf=False,
                feature=int(tree.feature[u]),
                threshold=float(tree.threshold[u]),
                left=_build(int(tree.children_left[u])),
                right=_build(int(tree.children_right[u])),
            )
        return cls.from_node(_build(0), n_features, n_classes, reduce_dag=reduce_dag, preserve_proba=True)

    @property
    def n_nodes(self) -> int:
        return int(len(self.lefts))

    @property
    def n_internal_nodes(self) -> int:
        return int(np.sum(self.lefts != -1))

    @property
    def n_unique_leaves(self) -> int:
        return int(np.sum(self.lefts == -1))

    @property
    def n_tree_leaves(self) -> int:
        memo: Dict[int, int] = {}

        def _paths(u: int) -> int:
            if u in memo:
                return memo[u]
            val = 1 if self.lefts[u] == -1 else (_paths(int(self.lefts[u])) + _paths(int(self.rights[u])))
            memo[u] = val
            return val

        return _paths(0)

    @property
    def max_depth(self) -> int:
        memo: Dict[int, int] = {}

        def _depth(u: int) -> int:
            if u in memo:
                return memo[u]
            val = 0 if self.lefts[u] == -1 else (1 + max(_depth(int(self.lefts[u])), _depth(int(self.rights[u]))))
            memo[u] = val
            return val

        return _depth(0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        X32 = np.asarray(X, dtype=np.float32)
        n = X32.shape[0]
        nodes = np.zeros(n, dtype=np.int32)
        while True:
            internal = self.lefts[nodes] != -1
            if not np.any(internal):
                break
            idx = np.nonzero(internal)[0]
            u = nodes[idx]
            go_left = X32[idx, self.features[u]] <= self.thresholds[u]
            nodes[idx] = np.where(go_left, self.lefts[u], self.rights[u])
        return self.pred_classes[nodes]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X32 = np.asarray(X, dtype=np.float32)
        n = X32.shape[0]
        nodes = np.zeros(n, dtype=np.int32)
        while True:
            internal = self.lefts[nodes] != -1
            if not np.any(internal):
                break
            idx = np.nonzero(internal)[0]
            u = nodes[idx]
            go_left = X32[idx, self.features[u]] <= self.thresholds[u]
            nodes[idx] = np.where(go_left, self.lefts[u], self.rights[u])
        return self.classes[nodes]

    def expected_path_length(self, X: np.ndarray) -> float:
        X32 = np.asarray(X, dtype=np.float32)
        n = X32.shape[0]
        nodes = np.zeros(n, dtype=np.int32)
        steps = np.zeros(n, dtype=np.int32)
        while True:
            internal = self.lefts[nodes] != -1
            if not np.any(internal):
                break
            idx = np.nonzero(internal)[0]
            steps[idx] += 1
            u = nodes[idx]
            go_left = X32[idx, self.features[u]] <= self.thresholds[u]
            nodes[idx] = np.where(go_left, self.lefts[u], self.rights[u])
        return float(np.mean(steps))

    def to_porter_dict(self, scale: int = 10000) -> Dict:
        """Export arrays directly compatible with sklearn-porter DecisionTreeClassifier templates.

        Guarantees:
        - thresholds[leaf] == -2.0, lefts[leaf] == rights[leaf] == -1, indices[leaf] == -2
        - Every leaf row in `classes` has strictly positive sum and strictly preserves
          `pred_classes[u]` under `findMax` tie-breaking (`nums[i] > nums[idx]`).
        """
        int_classes: List[List[int]] = []
        for u in range(self.n_nodes):
            if self.lefts[u] != -1:
                int_classes.append([0] * self.n_classes)
            else:
                row = np.rint(np.clip(self.classes[u], 0.0, None) * scale).astype(int)
                pc = int(self.pred_classes[u])
                if int(row.sum()) <= 0:
                    row = np.zeros(self.n_classes, dtype=int)
                    row[pc] = scale
                else:
                    # Enforce exact argmax preservation under strict `>` tie-breaking
                    other_vals = [int(row[c]) for c in range(self.n_classes) if c != pc]
                    max_other = max(other_vals) if other_vals else 0
                    if pc > 0 and int(row[pc]) <= max_other:
                        row[pc] = max_other + 1
                    elif pc == 0 and int(row[0]) < max_other:
                        row[0] = max_other + 1
                int_classes.append(row.tolist())

        return dict(
            lefts=self.lefts.tolist(),
            rights=self.rights.tolist(),
            thresholds=self.thresholds.tolist(),
            indices=self.features.tolist(),
            classes=int_classes,
        )


class FactoredEnsembleDAG:
    """Compact uniform-weight ensemble of K simplex-leaf BaDAGs (drop-in for RandomForestClassifier templates)."""

    def __init__(self, models: List[CompiledTreeDAG], n_classes: int, weights: Optional[np.ndarray] = None):
        self.models = models
        self.n_classes = int(n_classes)
        if weights is None:
            self.weights = np.full(len(models), 1.0 / max(len(models), 1), dtype=np.float64)
        else:
            self.weights = np.asarray(weights, dtype=np.float64)

    @property
    def n_features(self) -> int:
        return self.models[0].n_features if self.models else 0

    @property
    def n_models(self) -> int:
        return len(self.models)

    @property
    def total_nodes(self) -> int:
        return sum(m.n_nodes for m in self.models)

    @property
    def total_tree_leaves(self) -> int:
        return sum(m.n_tree_leaves for m in self.models)

    @property
    def max_depth(self) -> int:
        return max((m.max_depth for m in self.models), default=0)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        out = np.zeros((X.shape[0], self.n_classes), dtype=np.float64)
        for m, w in zip(self.models, self.weights):
            out += w * m.predict_proba(X)
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def expected_path_length(self, X: np.ndarray) -> float:
        return sum(m.expected_path_length(X) for m in self.models)

    def to_porter_forest_dicts(self, scale: int = 10000) -> List[Dict]:
        return [m.to_porter_dict(scale=scale) for m in self.models]
