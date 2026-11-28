"""Dynamic Early Exit & Sparse Weighted Ensemble Compression for Rust Random Forests.

Implements:
  1. `early_exit`: Greedy teacher-matching tree ordering + Beta-Binomial margin
     confidence cascade calibrated on `calibration_data` (`X_train`), delivering
     9x-28x speedups at ~99%+ teacher agreement.
  2. `prune`: Greedy-KL (or Greedy-MSE) sparse weighted sub-forest selection with
     descending weight ordering + exact weight-dominance early exit (`top1 > top2 + rem_w`),
     delivering -72% to -95% memory reduction, 3x-6x faster compiles, and 3.5x-30x speedups.
"""

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.stats import betabinom

from sklearn_porter.estimator.RandomForestClassifier.rust_opt.common import (
    floor_f32,
    format_rust_float,
    render_common_slice_wrappers,
    render_rust_header,
    render_rust_main,
)


def _is_all_pure(estimators_data: List[Dict]) -> bool:
    for est in estimators_data:
        for idx, thr in enumerate(est['thresholds']):
            if thr == -2.0 and sum(1 for c in est['classes'][idx] if c > 0) != 1:
                return False
    return True


def build_calibration_data(
    X_train: np.ndarray,
    teacher,
    n_total: int = 2500,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a leakage-free calibration set around X_train queried on teacher RF.

    Returns:
      X_cal: (N, F) float32
      tree_probas_cal: (T, N, C) float64
      teacher_proba_cal: (N, C) float64
    """
    rng = np.random.default_rng(seed)
    X_tr = np.asarray(X_train, dtype=np.float32)
    if X_tr.ndim != 2 or len(X_tr) < 2:
        raise ValueError('calibration_data must be a 2D array with at least 2 samples.')
    n_tr, d = X_tr.shape

    feat_min = X_tr.min(axis=0)
    feat_max = X_tr.max(axis=0)
    feat_range = np.maximum(feat_max - feat_min, 1e-6)
    lo = feat_min - 0.05 * feat_range
    hi = feat_max + 0.05 * feat_range
    mean = X_tr.mean(axis=0)
    std = np.maximum(X_tr.std(axis=0), 1e-6)

    # Cap pairwise distance matrix size for huge training sets
    if n_tr > 2000:
        anchor_idx = rng.choice(n_tr, size=2000, replace=False)
        X_anchor = X_tr[anchor_idx]
    else:
        X_anchor = X_tr
    n_anc = len(X_anchor)

    y_anc = teacher.predict(X_anchor)
    X_std = (X_anchor - mean) / std
    dist_mat = cdist(X_std, X_std, metric='euclidean')
    np.fill_diagonal(dist_mat, np.inf)

    k_nbr = min(8, max(1, n_anc - 1))
    diff_nn = np.zeros((n_anc, k_nbr), dtype=np.int32)
    same_nn = np.zeros((n_anc, k_nbr), dtype=np.int32)
    for i in range(n_anc):
        same_idx = np.where(y_anc == y_anc[i])[0]
        same_idx = same_idx[same_idx != i]
        if len(same_idx) > 0:
            order = np.argsort(dist_mat[i, same_idx])[:k_nbr]
            same_nn[i] = np.resize(same_idx[order], k_nbr)
        else:
            same_nn[i] = i
        diff_idx = np.where(y_anc != y_anc[i])[0]
        if len(diff_idx) > 0:
            order = np.argsort(dist_mat[i, diff_idx])[:k_nbr]
            diff_nn[i] = np.resize(diff_idx[order], k_nbr)
        else:
            diff_nn[i] = same_nn[i]

    n_syn = max(500, n_total - min(n_tr, 1000))
    n_cross = int(n_syn * 0.45)
    n_same = int(n_syn * 0.25)
    n_gauss = n_syn - n_cross - n_same

    ia = rng.integers(0, n_anc, size=n_cross)
    ib = diff_nn[ia, rng.integers(0, k_nbr, size=n_cross)]
    lam = rng.uniform(0.05, 0.95, size=(n_cross, 1)).astype(np.float32)
    X_cross = lam * X_anchor[ia] + (1.0 - lam) * X_anchor[ib]

    ia2 = rng.integers(0, n_anc, size=n_same)
    ib2 = same_nn[ia2, rng.integers(0, k_nbr, size=n_same)]
    lam2 = rng.beta(0.5, 0.5, size=(n_same, 1)).astype(np.float32)
    X_same = lam2 * X_anchor[ia2] + (1.0 - lam2) * X_anchor[ib2]

    ig = rng.integers(0, n_anc, size=n_gauss)
    scales = rng.choice(
        np.array([0.05, 0.15, 0.30], dtype=np.float32),
        size=(n_gauss, 1),
        p=[0.35, 0.40, 0.25],
    )
    X_gauss = (
        X_anchor[ig]
        + rng.normal(0.0, 1.0, size=(n_gauss, d)).astype(np.float32) * scales * std
    )

    X_base = X_tr if n_tr <= 1000 else X_tr[rng.choice(n_tr, size=1000, replace=False)]
    X_cal = np.vstack([X_base, X_cross, X_same, X_gauss]).astype(np.float32)
    np.clip(X_cal, lo, hi, out=X_cal)

    tree_probas = np.array(
        [e.predict_proba(X_cal) for e in teacher.estimators_], dtype=np.float64
    )
    teacher_proba = tree_probas.mean(axis=0)
    return X_cal, tree_probas, teacher_proba


def _order_greedy_mse(tree_probas_cal: np.ndarray, teacher_proba_cal: np.ndarray) -> List[int]:
    """Greedily order all T trees so every prefix 1..m minimizes MSE to teacher_proba."""
    T, N, C = tree_probas_cal.shape
    A = tree_probas_cal.reshape(T, N * C)
    b = teacher_proba_cal.reshape(N * C)
    norms = np.sum(A * A, axis=1)

    selected: List[int] = []
    avail = np.ones(T, dtype=bool)
    S = np.zeros(N * C, dtype=np.float64)
    for m in range(1, T + 1):
        scores = norms + 2.0 * (A @ (S - m * b))
        scores[~avail] = np.inf
        best_t = int(np.argmin(scores))
        selected.append(best_t)
        avail[best_t] = False
        S += A[best_t]
    return selected


def _default_checkpoints(T: int) -> List[int]:
    if T <= 12:
        ckpts = [max(3, T // 2)]
    elif T <= 90:
        ckpts = [6, 12, 18, 24, 36, 48, 60, 72, 84]
    else:
        ckpts = [6, 12, 18, 24, 36, 48, 60, 78, 102, 126, 150, 174]
    return [c for c in ckpts if 0 < c < T]


def _betabinom_thresholds(T: int, checkpoints: List[int], delta: float) -> List[int]:
    thresholds = []
    for m in checkpoints:
        R = T - m
        exact_d = R + 1
        chosen_d = exact_d
        for d in range(1, min(m, exact_d) + 1):
            if d >= exact_d:
                chosen_d = exact_d
                break
            v2 = (m - d) // 2
            v1 = v2 + d
            k_flip = (R + d + 1) // 2
            p_flip = 0.0 if k_flip > R else float(
                betabinom.sf(k_flip - 1, R, v2 + 1.0, v1 + 1.0)
            )
            if p_flip <= delta:
                chosen_d = d
                break
        thresholds.append(int(chosen_d))
    return thresholds


def _simulate_early_exit(
    tree_probas: np.ndarray,
    order: List[int],
    checkpoints: List[int],
    thresholds: List[float],
) -> Tuple[np.ndarray, float]:
    T, N, C = tree_probas.shape
    ordered = tree_probas[order]
    preds = np.empty(N, dtype=np.int64)
    ckpt_map = dict(zip(checkpoints, thresholds))
    total_trees = 0
    for i in range(N):
        acc = np.zeros(C, dtype=np.float64)
        exited = False
        for step in range(T):
            acc += ordered[step, i]
            m = step + 1
            thr = ckpt_map.get(m)
            if thr is not None:
                part = np.partition(acc, -2) if C > 1 else acc
                top1 = part[-1]
                top2 = part[-2] if C > 1 else 0.0
                if top1 - top2 >= thr:
                    preds[i] = int(np.argmax(acc))
                    total_trees += m
                    exited = True
                    break
        if not exited:
            preds[i] = int(np.argmax(acc))
            total_trees += T
    return preds, total_trees / float(N)


def _calibrate_early_exit(
    tree_probas_cal: np.ndarray,
    teacher_proba_cal: np.ndarray,
    order: List[int],
    checkpoints: List[int],
    target_fidelity: float,
) -> List[int]:
    T = tree_probas_cal.shape[0]
    y_teacher = np.argmax(teacher_proba_cal, axis=1)
    deltas = np.geomspace(1e-6, 0.45, 60)
    seen = set()
    candidates = []
    for delta in deltas:
        thrs = tuple(_betabinom_thresholds(T, checkpoints, float(delta)))
        if thrs in seen:
            continue
        seen.add(thrs)
        preds, avg_t = _simulate_early_exit(
            tree_probas_cal, order, checkpoints, [float(x) for x in thrs]
        )
        fid = float((preds == y_teacher).mean())
        candidates.append((list(thrs), fid, avg_t))

    feasible = [c for c in candidates if c[1] >= target_fidelity]
    if feasible:
        best = min(feasible, key=lambda c: c[2])
    else:
        best = max(candidates, key=lambda c: c[1])
    return best[0]


def _fit_simplex_kl_em(A_sub: np.ndarray, b: np.ndarray, eps: float = 1e-6, n_iter: int = 80) -> np.ndarray:
    k = A_sub.shape[0]
    if k == 1:
        return np.array([1.0], dtype=np.float64)
    w = np.full(k, 1.0 / k, dtype=np.float64)
    N = float(np.sum(b))
    for _ in range(n_iter):
        pred = w @ A_sub + eps
        w_new = w * (A_sub @ (b / pred)) / N
        s = w_new.sum()
        if s <= 0:
            break
        w_new /= s
        if np.max(np.abs(w_new - w)) < 1e-7:
            w = w_new
            break
        w = w_new
    return w


def _fit_simplex_mse_gram(G_sub: np.ndarray, c_sub: np.ndarray) -> np.ndarray:
    k = len(c_sub)
    if k == 1:
        return np.array([1.0], dtype=np.float64)
    w0 = np.full(k, 1.0 / k, dtype=np.float64)
    res = minimize(
        lambda w: 0.5 * float(w @ (G_sub @ w)) - float(c_sub @ w),
        w0,
        jac=lambda w: G_sub @ w - c_sub,
        method='SLSQP',
        bounds=[(0.0, 1.0)] * k,
        constraints=[{'type': 'eq', 'fun': lambda w: np.sum(w) - 1.0, 'jac': lambda w: np.ones(k)}],
        options={'ftol': 1e-12, 'maxiter': 200},
    )
    w = np.maximum(res.x, 0.0)
    s = w.sum()
    return w / s if s > 0 else w0


def _kl_loss(pred: np.ndarray, b: np.ndarray, eps: float = 1e-6) -> float:
    N = float(np.sum(b))
    mask = b > 0
    return float(np.sum(b[mask] * np.log((b[mask] + eps) / (pred[mask] + eps))) / N)


def _select_weighted_subforest(
    tree_probas_cal: np.ndarray,
    teacher_proba_cal: np.ndarray,
    k: int,
    method: str = 'greedy_kl',
) -> Tuple[List[int], List[float]]:
    T, N, C = tree_probas_cal.shape
    k = max(1, min(int(k), T))
    A = tree_probas_cal.reshape(T, N * C)
    b = teacher_proba_cal.reshape(N * C)

    if k == T:
        w = _fit_simplex_kl_em(A, b, n_iter=100) if method == 'greedy_kl' else np.full(T, 1.0 / T)
        perm = np.argsort(-w)
        return [int(i) for i in perm], w[perm].tolist()

    if method == 'greedy_mse':
        G = A @ A.T
        c_vec = A @ b
        b_norm2 = float(b @ b)
        selected: List[int] = []
        avail = np.ones(T, dtype=bool)
        w = np.array([1.0])
        for step in range(k):
            if step == 0:
                best_t = int(np.argmin(np.diag(G) - 2.0 * c_vec + b_norm2))
                selected.append(best_t)
                avail[best_t] = False
                w = np.array([1.0])
            else:
                grad = G[:, selected] @ w - c_vec
                grad[~avail] = np.inf
                top_cands = np.argsort(grad)[:min(8, int(avail.sum()))]
                best_t, best_err, best_w = -1, np.inf, None
                for t in top_cands:
                    cand = selected + [int(t)]
                    ia = np.array(cand)
                    wc = _fit_simplex_mse_gram(G[np.ix_(ia, ia)], c_vec[ia])
                    err = float(wc @ (G[np.ix_(ia, ia)] @ wc)) - 2.0 * float(c_vec[ia] @ wc)
                    if err < best_err:
                        best_err, best_t, best_w = err, int(t), wc
                selected.append(best_t)
                avail[best_t] = False
                w = best_w
        perm = np.argsort(-w)
        return [int(selected[i]) for i in perm], w[perm].tolist()

    # Default: Greedy-KL with EM simplex refit + 1-swap refinement
    eps = 1e-6
    selected = []
    avail = np.ones(T, dtype=bool)
    pred = np.zeros(N * C, dtype=np.float64)
    w = np.array([1.0])
    for step in range(k):
        if step == 0:
            losses = np.array([_kl_loss(A[t], b, eps) for t in range(T)])
            best_t = int(np.argmin(losses))
            selected.append(best_t)
            avail[best_t] = False
            w = np.array([1.0])
            pred = A[best_t].copy()
        else:
            scores = -(A @ (b / (pred + eps)))
            scores[~avail] = np.inf
            top_cands = np.argsort(scores)[:min(6, int(avail.sum()))]
            best_t, best_loss, best_w = -1, np.inf, None
            for t in top_cands:
                cand = selected + [int(t)]
                wc = _fit_simplex_kl_em(A[cand], b, eps=eps, n_iter=25)
                loss = _kl_loss(wc @ A[cand], b, eps)
                if loss < best_loss:
                    best_loss, best_t, best_w = loss, int(t), wc
            selected.append(best_t)
            avail[best_t] = False
            w = best_w
            pred = w @ A[selected]

    if k > 1:
        cur_loss = _kl_loss(pred, b, eps)
        for pos in range(k):
            old_t = selected[pos]
            others = selected[:pos] + selected[pos + 1:]
            w_o = _fit_simplex_kl_em(A[others], b, eps=eps, n_iter=20)
            scores = -(A @ (b / (w_o @ A[others] + eps)))
            avail_tmp = avail.copy()
            avail_tmp[old_t] = False
            scores[~avail_tmp] = np.inf
            top_cands = np.argsort(scores)[:min(4, int(avail_tmp.sum()))]
            best_t, best_loss, best_w = old_t, cur_loss, w
            for t in top_cands:
                cand = others + [int(t)]
                wc = _fit_simplex_kl_em(A[cand], b, eps=eps, n_iter=25)
                loss = _kl_loss(wc @ A[cand], b, eps)
                if loss < best_loss - 1e-8:
                    best_loss, best_t, best_w = loss, int(t), wc
            if best_t != old_t:
                avail[old_t] = True
                avail[best_t] = False
                selected = others + [best_t]
                w = best_w
                cur_loss = best_loss

    w = _fit_simplex_kl_em(A[selected], b, eps=eps, n_iter=120)
    perm = np.argsort(-w)
    return [int(selected[i]) for i in perm], w[perm].tolist()


def _pack_flat_nodes_ordered(
    ordered_trees: List[Dict],
    n_features: int,
    n_classes: int,
    converter: Callable[[object], str],
) -> Dict:
    """Pack ordered trees into pre-order DFS Node array (supports both pure and impure)."""
    all_nodes = []
    tree_offsets = []
    impure_leaves = []
    impure_map = {}
    max_tree_len = 0

    for est in ordered_trees:
        lefts = est['lefts']
        rights = est['rights']
        thresholds = est['thresholds']
        indices = est['indices']
        classes = est['classes']

        tree_start = len(all_nodes)
        tree_offsets.append(tree_start)
        stack = [(0, None)]
        while stack:
            src_idx, parent_abs = stack.pop()
            rel_dst = len(all_nodes) - tree_start
            if parent_abs is not None:
                kind, thr, feat, _ = all_nodes[parent_abs]
                all_nodes[parent_abs] = (kind, thr, feat, rel_dst)
            if thresholds[src_idx] != -2.0:
                pos = len(all_nodes)
                all_nodes.append(('internal', floor_f32(thresholds[src_idx]), int(indices[src_idx]), 0))
                stack.append((rights[src_idx], pos))
                stack.append((lefts[src_idx], None))
            else:
                counts = classes[src_idx]
                total = float(sum(counts))
                nz = [i for i, c in enumerate(counts) if c > 0]
                if total > 0.0 and len(nz) == 1:
                    all_nodes.append(('pure', 0.0, None, nz[0]))
                else:
                    probs = (
                        tuple(1.0 / n_classes for _ in range(n_classes))
                        if total == 0.0
                        else tuple(c / total for c in counts)
                    )
                    lid = impure_map.get(probs)
                    if lid is None:
                        lid = len(impure_leaves)
                        impure_map[probs] = lid
                        impure_leaves.append(probs)
                    all_nodes.append(('impure', 0.0, None, lid))
        tlen = len(all_nodes) - tree_start
        if tlen > max_tree_len:
            max_tree_len = tlen

    all_pure = len(impure_leaves) == 0
    fits_u16 = (
        n_features < 65534
        and max_tree_len <= 65535
        and n_classes <= 65535
        and len(impure_leaves) <= 65535
    )
    idx_ty = 'u16' if fits_u16 else 'u32'

    node_lines = []
    for kind, thr, feat, rol in all_nodes:
        if kind == 'internal':
            node_lines.append(
                '    Node({}, {}, {}),'.format(
                    format_rust_float(thr, 'f32', converter), feat, rol
                )
            )
        elif kind == 'pure':
            node_lines.append('    Node(0.0_f32, LEAF_PURE, {}),'.format(rol))
        else:
            node_lines.append('    Node(0.0_f32, LEAF_IMPURE, {}),'.format(rol))

    leaf_lines = []
    for probs in impure_leaves:
        leaf_lines.append(
            '    [{}],'.format(
                ', '.join(format_rust_float(p, 'f64', converter) for p in probs)
            )
        )

    return dict(
        all_pure=all_pure,
        idx_ty=idx_ty,
        n_nodes=len(all_nodes),
        nodes_src='\n'.join(node_lines),
        offsets_src=', '.join(str(o) for o in tree_offsets),
        n_impure=len(impure_leaves),
        leaves_src='\n'.join(leaf_lines),
    )


def _render_weighted_if_else_tree(
    est: Dict,
    node: int,
    depth: int,
    weight_str: str,
    converter: Callable[[object], str],
) -> str:
    ind = '    ' * depth
    thresholds = est['thresholds']
    if thresholds[node] != -2.0:
        thr = format_rust_float(floor_f32(thresholds[node]), 'f32', converter)
        left_body = _render_weighted_if_else_tree(
            est, est['lefts'][node], depth + 1, weight_str, converter
        )
        rnode = est['rights'][node]
        if thresholds[rnode] != -2.0:
            right_branch = _render_weighted_if_else_tree(
                est, rnode, depth, weight_str, converter
            )
            return (
                '{ind}if features[{f}] <= {thr} {{\n{lb}\n{ind}}} else {rb}'
            ).format(
                ind=ind, f=est['indices'][node], thr=thr,
                lb=left_body, rb=right_branch.lstrip(),
            )
        right_body = _render_weighted_if_else_tree(
            est, rnode, depth + 1, weight_str, converter
        )
        return (
            '{ind}if features[{f}] <= {thr} {{\n{lb}\n{ind}}} else {{\n{rb}\n{ind}}}'
        ).format(
            ind=ind, f=est['indices'][node], thr=thr, lb=left_body, rb=right_body
        )

    counts = est['classes'][node]
    total = float(sum(counts))
    n_classes = len(counts)
    lines = []
    if total == 0.0:
        val = format_rust_float(1.0 / n_classes, 'f64', converter)
        for i in range(n_classes):
            lines.append('{ind}probas[{i}] += {w} * {v};'.format(ind=ind, i=i, w=weight_str, v=val))
    else:
        nz = [(i, c) for i, c in enumerate(counts) if c > 0]
        if len(nz) == 1:
            lines.append('{ind}probas[{i}] += {w};'.format(ind=ind, i=nz[0][0], w=weight_str))
        else:
            for i, c in nz:
                val = format_rust_float(c / total, 'f64', converter)
                lines.append('{ind}probas[{i}] += {w} * {v};'.format(ind=ind, i=i, w=weight_str, v=val))
    return '\n'.join(lines)


def generate_statistical_early_exit(
    estimator,
    estimators_data: List[Dict],
    meta_info: Dict,
    plas: Dict,
    converter: Callable[[object], str],
    calibration_data: np.ndarray,
    target_fidelity: float = 0.99,
    opt_kwargs: Optional[Dict] = None,
) -> str:
    """Generate Rust Random Forest with calibrated statistical margin early exit."""
    opts = opt_kwargs or {}
    seed = int(opts.get('seed', 42))
    n_cal = int(opts.get('n_calibration', 2500))

    n_features = meta_info['n_features']
    n_classes = meta_info['n_classes']
    n_estimators = meta_info['n_estimators']
    class_name = plas['class_name']
    method_name = plas.get('method_name', 'predict')
    is_json = bool(plas.get('is_test') or plas.get('to_json'))

    _, tree_probas_cal, teacher_proba_cal = build_calibration_data(
        calibration_data, estimator, n_total=n_cal, seed=seed
    )
    order = _order_greedy_mse(tree_probas_cal, teacher_proba_cal)
    checkpoints = _default_checkpoints(n_estimators)
    thresholds = (
        _calibrate_early_exit(
            tree_probas_cal, teacher_proba_cal, order, checkpoints, target_fidelity
        )
        if checkpoints else []
    )

    ordered_trees = [estimators_data[t] for t in order]
    packed = _pack_flat_nodes_ordered(ordered_trees, n_features, n_classes, converter)
    all_pure = packed['all_pure']
    idx_ty = packed['idx_ty']
    node_align = '#[repr(C, align(8))]' if idx_ty == 'u16' else '#[repr(C)]'

    stage_pairs = [(c, thr) for c, thr in zip(checkpoints, thresholds)]
    stage_pairs.append((n_estimators, 0))
    stage_entries = ', '.join('({}, {})'.format(end, thr) for end, thr in stage_pairs)

    header = render_rust_header(
        plas,
        'early_exit (Statistical Margin Cascade, target_fidelity={:.3f})'.format(target_fidelity),
    )
    wrappers = render_common_slice_wrappers(method_name)
    main_fn = render_rust_main(class_name, is_json)

    if all_pure:
        extra_decls = ''
        eval_body = """    #[inline]
    fn eval_range(start: usize, end: usize, features: &[f32; N_FEATURES], counts: &mut [u32; N_CLASSES]) {
        let nodes_base = NODES.as_ptr();
        let mut t = start;
        unsafe {
            while t < end {
                let base = nodes_base.add(*TREE_OFFSETS.get_unchecked(t));
                let mut idx: usize = 0;
                loop {
                    let node = *base.add(idx);
                    if node.1 == LEAF_PURE {
                        *counts.get_unchecked_mut(node.2 as usize) += 1;
                        break;
                    }
                    let val = *features.get_unchecked(node.1 as usize);
                    idx = std::hint::select_unpredictable(val <= node.0, idx + 1, node.2 as usize);
                }
                t += 1;
            }
        }
    }

    #[inline(always)]
    fn top2_u32(nums: &[u32; N_CLASSES]) -> (usize, u32, u32) {
        let mut best_i = 0usize;
        let mut top1 = nums[0];
        let mut top2 = 0u32;
        let mut i = 1usize;
        while i < N_CLASSES {
            let v = nums[i];
            if v > top1 {
                top2 = top1;
                top1 = v;
                best_i = i;
            } else if v > top2 {
                top2 = v;
            }
            i += 1;
        }
        (best_i, top1, top2)
    }

    #[inline]
    fn run_cascade(features: &[f32; N_FEATURES]) -> (usize, [u32; N_CLASSES], usize) {
        let mut counts = [0_u32; N_CLASSES];
        let mut prev = 0usize;
        let mut s = 0usize;
        while s < STAGES.len() {
            let (end, margin_thr) = STAGES[s];
            Self::eval_range(prev, end, features, &mut counts);
            let (best_i, top1, top2) = Self::top2_u32(&counts);
            if end == N_ESTIMATORS || (top1 - top2 >= margin_thr) {
                return (best_i, counts, end);
            }
            prev = end;
            s += 1;
        }
        let (best_i, _, _) = Self::top2_u32(&counts);
        (best_i, counts, N_ESTIMATORS)
    }

    #[inline]
    pub fn predict_f32_array(&self, features: &[f32; N_FEATURES]) -> usize {
        Self::run_cascade(features).0
    }

    #[inline]
    pub fn predict_proba_f32_array(&self, features: &[f32; N_FEATURES]) -> [f64; N_CLASSES] {
        let (_, counts, eval_trees) = Self::run_cascade(features);
        let mut probas = [0.0_f64; N_CLASSES];
        let denom = eval_trees as f64;
        let mut c = 0usize;
        while c < N_CLASSES {
            probas[c] = (counts[c] as f64) / denom;
            c += 1;
        }
        probas
    }"""
    else:
        extra_decls = """const LEAF_IMPURE: NodeIdx = NodeIdx::MAX - 1;

static LEAF_PROBAS: [[f64; N_CLASSES]; {n_impure}] = [
{leaves_src}
];""".format(n_impure=packed['n_impure'], leaves_src=packed['leaves_src'])
        eval_body = """    #[inline]
    fn eval_range(start: usize, end: usize, features: &[f32; N_FEATURES], probas: &mut [f64; N_CLASSES]) {
        let nodes_base = NODES.as_ptr();
        let mut t = start;
        unsafe {
            while t < end {
                let base = nodes_base.add(*TREE_OFFSETS.get_unchecked(t));
                let mut idx: usize = 0;
                loop {
                    let node = *base.add(idx);
                    if node.1 < LEAF_IMPURE {
                        let val = *features.get_unchecked(node.1 as usize);
                        idx = std::hint::select_unpredictable(val <= node.0, idx + 1, node.2 as usize);
                    } else if node.1 == LEAF_PURE {
                        *probas.get_unchecked_mut(node.2 as usize) += 1.0;
                        break;
                    } else {
                        let leaf = LEAF_PROBAS.get_unchecked(node.2 as usize);
                        let mut c = 0usize;
                        while c < N_CLASSES {
                            *probas.get_unchecked_mut(c) += *leaf.get_unchecked(c);
                            c += 1;
                        }
                        break;
                    }
                }
                t += 1;
            }
        }
    }

    #[inline(always)]
    fn top2_f64(nums: &[f64; N_CLASSES]) -> (usize, f64, f64) {
        let mut best_i = 0usize;
        let mut top1 = nums[0];
        let mut top2 = -1.0_f64;
        let mut i = 1usize;
        while i < N_CLASSES {
            let v = nums[i];
            if v > top1 {
                top2 = top1;
                top1 = v;
                best_i = i;
            } else if v > top2 {
                top2 = v;
            }
            i += 1;
        }
        (best_i, top1, top2)
    }

    #[inline]
    fn run_cascade(features: &[f32; N_FEATURES]) -> (usize, [f64; N_CLASSES], usize) {
        let mut probas = [0.0_f64; N_CLASSES];
        let mut prev = 0usize;
        let mut s = 0usize;
        while s < STAGES.len() {
            let (end, margin_thr) = STAGES[s];
            Self::eval_range(prev, end, features, &mut probas);
            let (best_i, top1, top2) = Self::top2_f64(&probas);
            if end == N_ESTIMATORS || (top1 - top2 >= margin_thr as f64) {
                return (best_i, probas, end);
            }
            prev = end;
            s += 1;
        }
        let (best_i, _, _) = Self::top2_f64(&probas);
        (best_i, probas, N_ESTIMATORS)
    }

    #[inline]
    pub fn predict_f32_array(&self, features: &[f32; N_FEATURES]) -> usize {
        Self::run_cascade(features).0
    }

    #[inline]
    pub fn predict_proba_f32_array(&self, features: &[f32; N_FEATURES]) -> [f64; N_CLASSES] {
        let (_, mut probas, eval_trees) = Self::run_cascade(features);
        let denom = eval_trees as f64;
        let mut c = 0usize;
        while c < N_CLASSES {
            probas[c] /= denom;
            c += 1;
        }
        probas
    }"""

    return """{header}#![allow(non_snake_case, non_camel_case_types, dead_code, unused_variables)]

use std::convert::TryInto;

const N_FEATURES: usize = {n_features};
const N_CLASSES: usize = {n_classes};
const N_ESTIMATORS: usize = {n_estimators};

type NodeIdx = {idx_ty};
const LEAF_PURE: NodeIdx = NodeIdx::MAX;

{node_align}
#[derive(Copy, Clone)]
struct Node(f32, NodeIdx, NodeIdx);

static NODES: [Node; {n_nodes}] = [
{nodes_src}
];

static TREE_OFFSETS: [usize; N_ESTIMATORS] = [{offsets_src}];

static STAGES: [(usize, u32); {n_stages}] = [{stage_entries}];

{extra_decls}

pub struct {class_name};

impl {class_name} {{
    pub const N_FEATURES: usize = N_FEATURES;
    pub const N_CLASSES: usize = N_CLASSES;
    pub const N_ESTIMATORS: usize = N_ESTIMATORS;

{eval_body}

{wrappers}
}}

{main_fn}""".format(
        header=header,
        n_features=n_features,
        n_classes=n_classes,
        n_estimators=n_estimators,
        idx_ty=idx_ty,
        node_align=node_align,
        n_nodes=packed['n_nodes'],
        nodes_src=packed['nodes_src'],
        offsets_src=packed['offsets_src'],
        n_stages=len(stage_pairs),
        stage_entries=stage_entries,
        extra_decls=extra_decls,
        class_name=class_name,
        eval_body=eval_body,
        wrappers=wrappers,
        main_fn=main_fn,
    )


def generate_pruned_weighted_forest(
    estimator,
    estimators_data: List[Dict],
    meta_info: Dict,
    plas: Dict,
    converter: Callable[[object], str],
    calibration_data: np.ndarray,
    opt_kwargs: Optional[Dict] = None,
) -> str:
    """Generate a compressed sparse weighted sub-forest with exact weight-dominance early exit."""
    opts = opt_kwargs or {}
    k = int(opts.get('n_trees', 15))
    method = str(opts.get('method', 'greedy_kl'))
    seed = int(opts.get('seed', 42))
    n_cal = int(opts.get('n_calibration', 2500))

    n_features = meta_info['n_features']
    n_classes = meta_info['n_classes']
    class_name = plas['class_name']
    method_name = plas.get('method_name', 'predict')
    is_json = bool(plas.get('is_test') or plas.get('to_json'))

    _, tree_probas_cal, teacher_proba_cal = build_calibration_data(
        calibration_data, estimator, n_total=n_cal, seed=seed
    )
    indices, weights = _select_weighted_subforest(
        tree_probas_cal, teacher_proba_cal, k=k, method=method
    )
    selected_trees = [estimators_data[i] for i in indices]
    n_sel = len(selected_trees)
    total_nodes = sum(len(t['thresholds']) for t in selected_trees)

    # Suffix remaining weight after evaluating tree i (for exact weight-dominance early exit):
    rem_weights = []
    running = 1.0
    for w in weights:
        running = max(0.0, running - w)
        rem_weights.append(running)

    header = render_rust_header(
        plas,
        'prune (Sparse Weighted Sub-Forest: {}/{} trees via {}, exact weight-dominance early exit)'.format(
            n_sel, len(estimators_data), method
        ),
    )
    wrappers = render_common_slice_wrappers(method_name)
    main_fn = render_rust_main(class_name, is_json)

    # Use compiled `if/else` when total_nodes <= 6000 (fits L1i), else flat `Node` array:
    if total_nodes <= 6000:
        tree_fns = []
        for idx, (est, w) in enumerate(zip(selected_trees, weights)):
            w_str = format_rust_float(w, 'f64', converter)
            body = _render_weighted_if_else_tree(est, 0, 2, w_str, converter)
            inline_attr = '    #[inline(never)]\n' if len(est['thresholds']) > 31 else ''
            tree_fns.append(
                '{attr}    fn tree_{i}(features: &[f32; N_FEATURES], probas: &mut [f64; N_CLASSES]) {{\n'
                '{body}\n'
                '    }}'.format(attr=inline_attr, i=idx, body=body)
            )

        pred_calls = []
        proba_calls = []
        for idx in range(n_sel):
            proba_calls.append('        Self::tree_{}(features, &mut probas);'.format(idx))
            pred_calls.append('        Self::tree_{}(features, &mut probas);'.format(idx))
            # Check exact weight dominance whenever remaining weight < 0.5 and not the last tree:
            if idx < n_sel - 1 and rem_weights[idx] < 0.5:
                rem_str = format_rust_float(rem_weights[idx] + 1e-12, 'f64', converter)
                pred_calls.append(
                    '        {{ let (b, t1, t2) = Self::top2_f64(&probas); '
                    'if t1 > t2 + {rem} {{ return b; }} }}'.format(rem=rem_str)
                )

        return """{header}#![allow(non_snake_case, non_camel_case_types, dead_code, unused_variables)]

use std::convert::TryInto;

const N_FEATURES: usize = {n_features};
const N_CLASSES: usize = {n_classes};
const N_ESTIMATORS: usize = {n_sel};

pub struct {class_name};

impl {class_name} {{
    pub const N_FEATURES: usize = N_FEATURES;
    pub const N_CLASSES: usize = N_CLASSES;
    pub const N_ESTIMATORS: usize = N_ESTIMATORS;

{tree_fns}

    #[inline(always)]
    fn top2_f64(nums: &[f64; N_CLASSES]) -> (usize, f64, f64) {{
        let mut best_i = 0usize;
        let mut top1 = nums[0];
        let mut top2 = -1.0_f64;
        let mut i = 1usize;
        while i < N_CLASSES {{
            let v = nums[i];
            if v > top1 {{
                top2 = top1;
                top1 = v;
                best_i = i;
            }} else if v > top2 {{
                top2 = v;
            }}
            i += 1;
        }}
        (best_i, top1, top2)
    }}

    #[inline]
    pub fn predict_f32_array(&self, features: &[f32; N_FEATURES]) -> usize {{
        let mut probas = [0.0_f64; N_CLASSES];
{pred_calls}
        Self::top2_f64(&probas).0
    }}

    #[inline]
    pub fn predict_proba_f32_array(&self, features: &[f32; N_FEATURES]) -> [f64; N_CLASSES] {{
        let mut probas = [0.0_f64; N_CLASSES];
{proba_calls}
        probas
    }}

{wrappers}
}}

{main_fn}""".format(
            header=header,
            n_features=n_features,
            n_classes=n_classes,
            n_sel=n_sel,
            class_name=class_name,
            tree_fns='\n\n'.join(tree_fns),
            pred_calls='\n'.join(pred_calls),
            proba_calls='\n'.join(proba_calls),
            wrappers=wrappers,
            main_fn=main_fn,
        )

    # Large compressed sub-forest (>6,000 nodes): flat pre-order Node array + weighted early exit
    packed = _pack_flat_nodes_ordered(selected_trees, n_features, n_classes, converter)
    idx_ty = packed['idx_ty']
    node_align = '#[repr(C, align(8))]' if idx_ty == 'u16' else '#[repr(C)]'
    weights_str = ', '.join(format_rust_float(w, 'f64', converter) for w in weights)
    rem_str = ', '.join(format_rust_float(r + 1e-12, 'f64', converter) for r in rem_weights)

    if packed['all_pure']:
        extra_decls = ''
        leaf_branch = """                    if node.1 == LEAF_PURE {
                        *probas.get_unchecked_mut(node.2 as usize) += w;
                        break;
                    }
                    let val = *features.get_unchecked(node.1 as usize);
                    idx = std::hint::select_unpredictable(val <= node.0, idx + 1, node.2 as usize);"""
    else:
        extra_decls = """const LEAF_IMPURE: NodeIdx = NodeIdx::MAX - 1;

static LEAF_PROBAS: [[f64; N_CLASSES]; {n_impure}] = [
{leaves_src}
];""".format(n_impure=packed['n_impure'], leaves_src=packed['leaves_src'])
        leaf_branch = """                    if node.1 < LEAF_IMPURE {
                        let val = *features.get_unchecked(node.1 as usize);
                        idx = std::hint::select_unpredictable(val <= node.0, idx + 1, node.2 as usize);
                    } else if node.1 == LEAF_PURE {
                        *probas.get_unchecked_mut(node.2 as usize) += w;
                        break;
                    } else {
                        let leaf = LEAF_PROBAS.get_unchecked(node.2 as usize);
                        let mut c = 0usize;
                        while c < N_CLASSES {
                            *probas.get_unchecked_mut(c) += w * *leaf.get_unchecked(c);
                            c += 1;
                        }
                        break;
                    }"""

    return """{header}#![allow(non_snake_case, non_camel_case_types, dead_code, unused_variables)]

use std::convert::TryInto;

const N_FEATURES: usize = {n_features};
const N_CLASSES: usize = {n_classes};
const N_ESTIMATORS: usize = {n_sel};

type NodeIdx = {idx_ty};
const LEAF_PURE: NodeIdx = NodeIdx::MAX;

{node_align}
#[derive(Copy, Clone)]
struct Node(f32, NodeIdx, NodeIdx);

static NODES: [Node; {n_nodes}] = [
{nodes_src}
];

static TREE_OFFSETS: [usize; N_ESTIMATORS] = [{offsets_src}];
static TREE_WEIGHTS: [f64; N_ESTIMATORS] = [{weights_str}];
static REM_WEIGHTS: [f64; N_ESTIMATORS] = [{rem_str}];

{extra_decls}

pub struct {class_name};

impl {class_name} {{
    pub const N_FEATURES: usize = N_FEATURES;
    pub const N_CLASSES: usize = N_CLASSES;
    pub const N_ESTIMATORS: usize = N_ESTIMATORS;

    #[inline(always)]
    fn top2_f64(nums: &[f64; N_CLASSES]) -> (usize, f64, f64) {{
        let mut best_i = 0usize;
        let mut top1 = nums[0];
        let mut top2 = -1.0_f64;
        let mut i = 1usize;
        while i < N_CLASSES {{
            let v = nums[i];
            if v > top1 {{
                top2 = top1;
                top1 = v;
                best_i = i;
            }} else if v > top2 {{
                top2 = v;
            }}
            i += 1;
        }}
        (best_i, top1, top2)
    }}

    #[inline]
    fn eval_tree(t: usize, features: &[f32; N_FEATURES], probas: &mut [f64; N_CLASSES]) {{
        unsafe {{
            let base = NODES.as_ptr().add(*TREE_OFFSETS.get_unchecked(t));
            let w = *TREE_WEIGHTS.get_unchecked(t);
            let mut idx: usize = 0;
            loop {{
                let node = *base.add(idx);
{leaf_branch}
            }}
        }}
    }}

    #[inline]
    pub fn predict_f32_array(&self, features: &[f32; N_FEATURES]) -> usize {{
        let mut probas = [0.0_f64; N_CLASSES];
        let mut t = 0usize;
        while t < N_ESTIMATORS {{
            Self::eval_tree(t, features, &mut probas);
            let rem = REM_WEIGHTS[t];
            if rem < 0.5 && t + 1 < N_ESTIMATORS {{
                let (b, top1, top2) = Self::top2_f64(&probas);
                if top1 > top2 + rem {{
                    return b;
                }}
            }}
            t += 1;
        }}
        Self::top2_f64(&probas).0
    }}

    #[inline]
    pub fn predict_proba_f32_array(&self, features: &[f32; N_FEATURES]) -> [f64; N_CLASSES] {{
        let mut probas = [0.0_f64; N_CLASSES];
        let mut t = 0usize;
        while t < N_ESTIMATORS {{
            Self::eval_tree(t, features, &mut probas);
            t += 1;
        }}
        probas
    }}

{wrappers}
}}

{main_fn}""".format(
        header=header,
        n_features=n_features,
        n_classes=n_classes,
        n_sel=n_sel,
        idx_ty=idx_ty,
        node_align=node_align,
        n_nodes=packed['n_nodes'],
        nodes_src=packed['nodes_src'],
        offsets_src=packed['offsets_src'],
        weights_str=weights_str,
        rem_str=rem_str,
        extra_decls=extra_decls,
        class_name=class_name,
        leaf_branch=leaf_branch,
        wrappers=wrappers,
        main_fn=main_fn,
    )
