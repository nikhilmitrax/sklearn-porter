"""Zero-extra-dependency scalable compilers for medium and large Random Forests.

All methods use only numpy, scipy, and scikit-learn, and emit either:
- A single `CompiledTreeDAG` (drop-in for DecisionTreeClassifier templates across all 6 languages)
- A uniform-weight simplex-leaf `FactoredEnsembleDAG` (drop-in for RandomForestClassifier
  templates across C, Go, Java, JS, and PHP with zero template changes).

Algorithms:
1. `sample_rf_boundary_points`: Opposite-class bisection + local perturbations (works with
   or without user-supplied `X_calib` by inferring bounds from the ensemble's hyperplane grid).
2. `distill_single_badag`: Boundary-augmented soft/margin-weighted BaDAG distillation.
3. `compile_factored_convex_kdag`: Jaccard feature/split balanced clustering into K equal-weight
   sub-ensembles, compiling each group into a compact simplex-leaf BaDAG.
4. `prune_rf_uniform_proba`: Probability-matching NNLS + greedy uniform-weight subset/swap
   selection reducing 50-100 tree RFs down to 10-20 uniform-weight Bryant-reduced trees.
"""

from __future__ import annotations

import heapq
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple
import numpy as np
from scipy.optimize import minimize
from sklearn.tree import DecisionTreeClassifier

from sklearn_porter.compiler.ir import (
    CompiledTreeDAG,
    DAGNode,
    EnsembleIR,
    FactoredEnsembleDAG,
)


def _infer_grid_samples(ens: EnsembleIR, n_samples: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesize diverse feature points directly from the ensemble's own hyperplane grid."""
    p = ens.n_features
    X_syn = np.empty((n_samples, p), dtype=np.float32)
    for j in range(p):
        reps = ens.cell_reps[j]
        if len(reps) <= 1:
            X_syn[:, j] = 0.0
        else:
            idx = rng.integers(0, len(reps), size=n_samples)
            X_syn[:, j] = reps[idx].astype(np.float32)
    return X_syn


def sample_rf_boundary_points(
    ens: EnsembleIR,
    X_calib: Optional[np.ndarray] = None,
    n_samples: int = 8000,
    seed: int = 0,
) -> np.ndarray:
    """Generate dense probes near the ensemble's active decision boundaries.

    If `X_calib` is provided, anchors sampling to the empirical manifold + opposite-class
    bisection toward margin ~ 0. Otherwise infers support directly from `ens.cell_reps`.
    """
    rng = np.random.default_rng(seed)
    if X_calib is not None and len(X_calib) > 0:
        X_base = np.asarray(X_calib, dtype=np.float32)
    else:
        X_base = _infer_grid_samples(ens, max(1000, n_samples // 2), rng)

    n, p = X_base.shape
    y_rf = ens.predict(X_base)
    std = np.maximum(np.std(X_base, axis=0), 1e-4)
    lo_b = np.min(X_base, axis=0)
    hi_b = np.max(X_base, axis=0)

    parts = [X_base]

    # 1. Opposite-class bisection probes targeting the exact decision boundary
    n_interp = max(500, n_samples // 2)
    classes = np.unique(y_rf)
    if len(classes) >= 2:
        by_cls = {int(c): np.nonzero(y_rf == c)[0] for c in classes}
        c_list = list(by_cls.keys())
        pts_a = np.empty((n_interp, p), dtype=np.float32)
        pts_b = np.empty((n_interp, p), dtype=np.float32)
        for i in range(n_interp):
            c1, c2 = rng.choice(c_list, size=2, replace=False)
            pts_a[i] = X_base[rng.choice(by_cls[int(c1)])]
            pts_b[i] = X_base[rng.choice(by_cls[int(c2)])]
        ya = ens.predict(pts_a)
        for _ in range(3):
            mid = 0.5 * (pts_a + pts_b)
            ym = ens.predict(mid)
            same_as_a = (ym == ya)[:, None]
            pts_a = np.where(same_as_a, mid, pts_a)
            pts_b = np.where(same_as_a, pts_b, mid)
        parts.append(pts_a.astype(np.float32))
        parts.append(pts_b.astype(np.float32))

    # 2. Multi-scale local perturbations around the manifold
    n_jit = max(500, n_samples // 2)
    base_idx = rng.integers(0, n, size=n_jit)
    scales = rng.choice([0.05, 0.15, 0.35], size=(n_jit, 1)).astype(np.float32)
    jit = (
        X_base[base_idx]
        + rng.normal(0.0, 1.0, size=(n_jit, p)).astype(np.float32) * scales * std[None, :]
    )
    jit = np.clip(jit, lo_b[None, :], hi_b[None, :])
    parts.append(jit.astype(np.float32))

    return np.vstack(parts).astype(np.float32)


def distill_single_badag(
    ens: EnsembleIR,
    X_calib: Optional[np.ndarray] = None,
    max_depth: int = 7,
    preserve_proba: bool = True,
    n_probe: int = 8000,
    seed: int = 0,
) -> CompiledTreeDAG:
    """Distill an ensemble into a compact Bryant-reduced single BaDAG.

    When `preserve_proba=True`, each leaf stores the weighted average RF probability vector
    of all probes landing in that leaf (preserving calibrated `predict_proba` alongside argmax).
    """
    X_probe = sample_rf_boundary_points(ens, X_calib=X_calib, n_samples=n_probe, seed=seed)
    proba = ens.predict_proba(X_probe)
    y_hat = np.argmax(proba, axis=1)

    n_real = len(X_calib) if (X_calib is not None and len(X_calib) > 0) else 0
    if ens.n_classes >= 2:
        part = np.partition(proba, -2, axis=1)
        margin = part[:, -1] - part[:, -2]
    else:
        margin = np.ones(len(X_probe), dtype=np.float64)

    sw = 0.25 + margin
    if n_real > 0:
        n_syn = max(len(X_probe) - n_real, 1)
        sw[:n_real] *= max(1.0, 0.5 * (n_syn / float(n_real)))

    clf = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=1,
        random_state=seed,
    )
    clf.fit(X_probe, y_hat, sample_weight=sw)
    tr = clf.tree_

    # Compute exact RF soft probability mean per leaf on X_probe (weighted by sw)
    leaf_ids = clf.apply(X_probe)
    leaf_proba_map: Dict[int, Tuple[float, ...]] = {}
    if preserve_proba:
        for lid in np.unique(leaf_ids):
            mask = leaf_ids == lid
            w_sub = sw[mask]
            wsum = float(w_sub.sum())
            if wsum > 0:
                p_mean = (w_sub[:, None] * proba[mask]).sum(axis=0) / wsum
            else:
                p_mean = proba[mask].mean(axis=0)
            s = float(p_mean.sum())
            if s > 0:
                p_mean = p_mean / s
            leaf_proba_map[int(lid)] = tuple(float(v) for v in p_mean)

    def _to_node(u: int) -> DAGNode:
        if tr.children_left[u] == -1:
            if preserve_proba and u in leaf_proba_map:
                pvec = leaf_proba_map[u]
                pc = int(np.argmax(pvec))
                return DAGNode(is_leaf=True, pred_class=pc, proba=pvec)
            vals = tr.value[u, 0]
            pc = int(np.argmax(vals))
            return DAGNode(is_leaf=True, pred_class=pc)
        return DAGNode(
            is_leaf=False,
            feature=int(tr.feature[u]),
            threshold=float(tr.threshold[u]),
            left=_to_node(int(tr.children_left[u])),
            right=_to_node(int(tr.children_right[u])),
        )

    return CompiledTreeDAG.from_node(
        _to_node(0),
        n_features=ens.n_features,
        n_classes=ens.n_classes,
        reduce_dag=True,
        preserve_proba=preserve_proba,
    )


def _cluster_trees_jaccard(ens: EnsembleIR, k_clusters: int) -> List[List[int]]:
    """Greedy balanced clustering maximizing within-cluster feature+threshold Jaccard overlap."""
    m = ens.n_trees
    k = max(1, min(int(k_clusters), m))
    if k == 1:
        return [list(range(m))]
    if k >= m:
        return [[i] for i in range(m)]

    # Extract split signatures per tree: set of (feat, thresh_idx)
    sigs: List[Set[Tuple[int, int]]] = []
    feat_sigs: List[Set[int]] = []
    for t in ens.trees:
        s = set()
        fs = set()
        for u in range(t.n_nodes):
            if t.children_left[u] != -1:
                f = int(t.feature[u])
                s.add((f, int(t.thresh_idx[u])))
                fs.add(f)
        sigs.append(s)
        feat_sigs.append(fs)

    def _sim(i: int, union_s: Set[Tuple[int, int]], union_f: Set[int]) -> float:
        s_i, f_i = sigs[i], feat_sigs[i]
        u_s = len(s_i | union_s)
        j_s = len(s_i & union_s) / u_s if u_s > 0 else 0.0
        u_f = len(f_i | union_f)
        j_f = len(f_i & union_f) / u_f if u_f > 0 else 0.0
        return 0.6 * j_s + 0.4 * j_f

    # Balanced target size per cluster so equal weights 1/K are exact!
    base_sz = m // k
    extra = m % k
    caps = [base_sz + (1 if c < extra else 0) for c in range(k)]

    # Seed clusters greedily with maximally dissimilar trees
    order = sorted(range(m), key=lambda i: -len(sigs[i]))
    seeds = [order[0]]
    remaining = set(range(m)) - {order[0]}
    while len(seeds) < k and remaining:
        best_next = min(
            remaining,
            key=lambda i: max(_sim(i, sigs[s], feat_sigs[s]) for s in seeds),
        )
        seeds.append(best_next)
        remaining.remove(best_next)

    clusters: List[List[int]] = [[s] for s in seeds]
    cluster_s: List[Set[Tuple[int, int]]] = [set(sigs[s]) for s in seeds]
    cluster_f: List[Set[int]] = [set(feat_sigs[s]) for s in seeds]

    for i in sorted(remaining, key=lambda idx: -len(sigs[idx])):
        avail = [c for c in range(k) if len(clusters[c]) < caps[c]]
        best_c = max(avail, key=lambda c: _sim(i, cluster_s[c], cluster_f[c]))
        clusters[best_c].append(i)
        cluster_s[best_c] |= sigs[i]
        cluster_f[best_c] |= feat_sigs[i]

    return clusters


def _compile_subensemble_badag(
    sub_ens: EnsembleIR,
    X_probe: np.ndarray,
    proba_eps: float = 0.03,
    max_internal_nodes: int = 160,
    time_limit_s: float = 3.0,
) -> CompiledTreeDAG:
    """Best-first data-guided canonical-key BaDAG compiler for a sub-ensemble.

    Each leaf holds a valid simplex probability vector matching `sub_ens.predict_proba`
    within `proba_eps` (certified via `restrict_box` wherever pure within budget).
    """
    t0 = time.perf_counter()
    cells = sub_ens.points_to_cells(X_probe)
    sub_proba = sub_ens.predict_proba(X_probe)
    n_total = len(X_probe)

    lo0 = sub_ens.grid_lo
    hi0 = sub_ens.grid_hi

    # Check root purity
    br0 = sub_ens.restrict_box(lo0, hi0, proba_eps=proba_eps)
    if br0.is_pure and br0.pure_proba is not None:
        root = DAGNode(is_leaf=True, pred_class=int(np.argmax(br0.pure_proba)), proba=tuple(br0.pure_proba.tolist()))
        return CompiledTreeDAG.from_node(root, sub_ens.n_features, sub_ens.n_classes, reduce_dag=True, preserve_proba=True)

    # Best-first expansion prioritized by weighted probability variance / spread
    def _make_leaf(idx: np.ndarray, br) -> DAGNode:
        if br.is_pure and br.pure_proba is not None:
            p = br.pure_proba
        elif len(idx) > 0:
            p = sub_proba[idx].mean(axis=0)
        else:
            p = 0.5 * (br.leaf_min_vals + br.leaf_max_vals)
        s = float(p.sum())
        if s > 0:
            p = p / s
        # Quantize slightly (0.005) to unlock Bryant DAG leaf sharing
        pq = np.rint(p * 200.0) / 200.0
        sq = float(pq.sum())
        if sq > 0:
            pq = pq / sq
        return DAGNode(is_leaf=True, pred_class=int(np.argmax(pq)), proba=tuple(float(v) for v in pq))

    root = _make_leaf(np.arange(n_total, dtype=np.int32), br0)

    def _priority(idx: np.ndarray, br) -> float:
        if len(idx) > 1:
            var = float(np.sum(np.var(sub_proba[idx], axis=0)))
            return -(len(idx) * var + 0.05 * br.proba_spread)
        return -0.05 * br.proba_spread

    # Heap items: (priority, counter, node_ref, lo, hi, idx, br)
    heap: List[Tuple] = []
    cnt = 0
    heapq.heappush(heap, (_priority(np.arange(n_total, dtype=np.int32), br0), cnt, root, lo0, hi0, np.arange(n_total, dtype=np.int32), br0))
    cnt += 1

    expanded = 0
    while heap and expanded < max_internal_nodes and (time.perf_counter() - t0) < time_limit_s:
        _, _, node, lo, hi, idx, br = heapq.heappop(heap)
        if br.is_pure or not br.active_splits:
            continue

        # Choose split (feat, tidx) maximizing variance reduction on sub_proba[idx] (fallback: midpoint)
        best_gain = -1.0
        best_split = None
        if len(idx) >= 2:
            Y_sub = sub_proba[idx]
            parent_sse = float(np.sum((Y_sub - Y_sub.mean(axis=0)) ** 2))
            C_sub = cells[idx]
            for f, tids in br.active_splits.items():
                col = C_sub[:, f]
                # Sample up to 16 candidate thresholds if dense
                cand_tids = tids if len(tids) <= 16 else [tids[int(k)] for k in np.linspace(0, len(tids) - 1, 16)]
                for ti in cand_tids:
                    if not (lo[f] <= ti < hi[f]):
                        continue
                    m = col <= ti
                    nl = int(m.sum())
                    nr = len(idx) - nl
                    if nl == 0 or nr == 0:
                        continue
                    yl = Y_sub[m]
                    yr = Y_sub[~m]
                    sse = float(np.sum((yl - yl.mean(axis=0)) ** 2)) + float(np.sum((yr - yr.mean(axis=0)) ** 2))
                    gain = parent_sse - sse
                    if gain > best_gain:
                        best_gain = gain
                        best_split = (f, ti, m)

        if best_split is None:
            # No samples separated; split the feature with the most active thresholds at its median
            f_best = max(br.active_splits.keys(), key=lambda f: len(br.active_splits[f]))
            tids = br.active_splits[f_best]
            ti_best = tids[len(tids) // 2]
            m_best = (cells[idx, f_best] <= ti_best) if len(idx) > 0 else np.zeros(0, dtype=bool)
            best_split = (f_best, ti_best, m_best)

        f, ti, mask = best_split
        lo_l, hi_l = lo, hi[:f] + (ti,) + hi[f + 1:]
        lo_r, hi_r = lo[:f] + (ti + 1,) + lo[f + 1:], hi
        idx_l = idx[mask] if len(idx) > 0 else idx
        idx_r = idx[~mask] if len(idx) > 0 else idx

        br_l = sub_ens.restrict_box(lo_l, hi_l, proba_eps=proba_eps)
        br_r = sub_ens.restrict_box(lo_r, hi_r, proba_eps=proba_eps)

        left_nd = _make_leaf(idx_l, br_l)
        right_nd = _make_leaf(idx_r, br_r)

        node.is_leaf = False
        node.pred_class = -1
        node.proba = None
        node.feature = int(f)
        node.threshold = float(sub_ens.thresholds[f][ti])
        node.left = left_nd
        node.right = right_nd
        expanded += 1

        if not br_l.is_pure and br_l.active_splits:
            heapq.heappush(heap, (_priority(idx_l, br_l), cnt, left_nd, lo_l, hi_l, idx_l, br_l))
            cnt += 1
        if not br_r.is_pure and br_r.active_splits:
            heapq.heappush(heap, (_priority(idx_r, br_r), cnt, right_nd, lo_r, hi_r, idx_r, br_r))
            cnt += 1

    return CompiledTreeDAG.from_node(
        root,
        n_features=sub_ens.n_features,
        n_classes=sub_ens.n_classes,
        reduce_dag=True,
        preserve_proba=True,
    )


def compile_factored_convex_kdag(
    ens: EnsembleIR,
    k_clusters: int = 3,
    proba_eps: float = 0.03,
    X_calib: Optional[np.ndarray] = None,
    max_nodes_per_dag: int = 140,
    n_probe: int = 6000,
    time_limit_s: float = 10.0,
    seed: int = 0,
) -> FactoredEnsembleDAG:
    """Factor a large ensemble into K equal-weight simplex-leaf BaDAGs via Jaccard clustering."""
    X_probe = sample_rf_boundary_points(ens, X_calib=X_calib, n_samples=n_probe, seed=seed)
    clusters = _cluster_trees_jaccard(ens, k_clusters=k_clusters)
    per_budget = max(0.5, time_limit_s / max(len(clusters), 1))

    models: List[CompiledTreeDAG] = []
    for cl in clusters:
        sub_w = np.full(len(cl), 1.0 / len(cl), dtype=np.float64)
        sub_ens = ens.subset(cl, weights=sub_w)
        dag = _compile_subensemble_badag(
            sub_ens,
            X_probe=X_probe,
            proba_eps=proba_eps,
            max_internal_nodes=max_nodes_per_dag,
            time_limit_s=per_budget,
        )
        models.append(dag)

    # Strictly equal weights 1/K -> 100% drop-in compatible with all RandomForestClassifier templates!
    return FactoredEnsembleDAG(models=models, n_classes=ens.n_classes)


def prune_rf_uniform_proba(
    ens: EnsembleIR,
    X_calib: Optional[np.ndarray] = None,
    max_trees: int = 15,
    n_probe: int = 5000,
    seed: int = 0,
) -> FactoredEnsembleDAG:
    """Select <= max_trees uniform-weight Bryant-reduced trees matching full RF predict_proba.

    Stage 1: Non-negative probability-matching NNLS identifies top candidate trees.
    Stage 2: Greedy Frank-Wolfe / forward-swap selection builds a strictly uniform-weight
             subset of size `<= max_trees` minimizing MSE to full-ensemble `predict_proba`
             (with exact 1/M' weights -> zero template changes in sklearn-porter!).
    """
    m = ens.n_trees
    target_k = max(1, min(int(max_trees), m))
    if target_k >= m:
        models = [CompiledTreeDAG.from_tree_ir(t, ens.n_features, ens.n_classes, reduce_dag=True) for t in ens.trees]
        return FactoredEnsembleDAG(models=models, n_classes=ens.n_classes)

    X_probe = sample_rf_boundary_points(ens, X_calib=X_calib, n_samples=n_probe, seed=seed)
    target = ens.predict_proba(X_probe)  # (N, C)
    P_trees = np.stack([t.predict_proba_batch(X_probe) for t in ens.trees], axis=0)  # (M, N, C)

    # Stage 1: L1-NNLS warm-start ranking
    A = P_trees.reshape(m, -1).T
    b = target.reshape(-1)
    n_rows = float(A.shape[0])
    AtA = (A.T @ A) / n_rows
    Atb = (A.T @ b) / n_rows

    def _obj(w):
        r = AtA @ w - Atb
        return 0.5 * float(w @ (AtA @ w)) - float(Atb @ w) + 0.005 * float(w.sum()), r + 0.005

    res = minimize(_obj, np.full(m, 1.0 / m), jac=True, method="L-BFGS-B", bounds=[(0.0, None)] * m)
    nnls_w = res.x

    # Stage 2: Greedy forward selection (allowing controlled multiplicity <= 2 if it lowers MSE)
    # Using exact uniform average over selected list `chosen` of length target_k!
    # Candidate pool: top min(m, max(target_k * 3, 40)) trees by NNLS weight
    pool_size = min(m, max(target_k * 3, 40))
    pool = np.argsort(nnls_w)[-pool_size:].tolist()

    chosen: List[int] = []
    cur_sum = np.zeros_like(target)
    counts: Dict[int, int] = {}

    for step in range(1, target_k + 1):
        best_i = -1
        best_mse = float("inf")
        inv_step = 1.0 / step
        for i in pool:
            if counts.get(i, 0) >= 2:
                continue
            cand_avg = (cur_sum + P_trees[i]) * inv_step
            diff = cand_avg - target
            mse = float(np.mean(diff * diff))
            if mse < best_mse:
                best_mse = mse
                best_i = i
        if best_i == -1:
            break
        chosen.append(best_i)
        counts[best_i] = counts.get(best_i, 0) + 1
        cur_sum = cur_sum + P_trees[best_i]

    # One fast 1-swap polish pass to eliminate greedy suboptimality
    cur_mse = float(np.mean((cur_sum / len(chosen) - target) ** 2))
    inv_k = 1.0 / len(chosen)
    for pos in range(len(chosen)):
        old_i = chosen[pos]
        base_sum = cur_sum - P_trees[old_i]
        best_i = old_i
        best_mse = cur_mse
        for i in pool:
            if i == old_i or counts.get(i, 0) >= 2:
                continue
            diff = (base_sum + P_trees[i]) * inv_k - target
            mse = float(np.mean(diff * diff))
            if mse < best_mse - 1e-7:
                best_mse = mse
                best_i = i
        if best_i != old_i:
            counts[old_i] -= 1
            counts[best_i] = counts.get(best_i, 0) + 1
            chosen[pos] = best_i
            cur_sum = base_sum + P_trees[best_i]
            cur_mse = best_mse

    models = [
        CompiledTreeDAG.from_tree_ir(ens.trees[i], ens.n_features, ens.n_classes, reduce_dag=True)
        for i in chosen
    ]
    return FactoredEnsembleDAG(models=models, n_classes=ens.n_classes)
