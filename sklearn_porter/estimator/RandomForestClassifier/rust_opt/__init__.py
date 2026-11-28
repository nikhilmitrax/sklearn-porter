"""Unified dispatcher for exact and approximate/distilled Rust Random Forest optimizations."""

from typing import Callable, Dict, List, Optional

import numpy as np

from sklearn_porter.estimator.RandomForestClassifier.rust_opt.distillation import (
    generate_distilled_auto,
    generate_distilled_mlp,
    generate_distilled_oblivious,
    generate_distilled_tree,
)
from sklearn_porter.estimator.RandomForestClassifier.rust_opt.exact import (
    can_use_eytzinger,
    can_use_quickscorer,
    generate_eytzinger,
    generate_quickscorer,
)
from sklearn_porter.estimator.RandomForestClassifier.rust_opt.pruning import (
    generate_pruned_weighted_forest,
    generate_statistical_early_exit,
)

EXACT_OPTIMIZATIONS = ('exact', 'quickscorer', 'eytzinger', 'standard')
APPROX_OPTIMIZATIONS = (
    'early_exit',
    'prune',
    'distill_auto',
    'distill_tree',
    'distill_oblivious',
    'distill_mlp',
)
ALL_RUST_OPTIMIZATIONS = EXACT_OPTIMIZATIONS + APPROX_OPTIMIZATIONS


def port_rust_optimized(
    estimator,
    estimators_data: List[Dict],
    meta_info: Dict,
    plas: Dict,
    converter: Callable[[object], str],
    template_value: str,
    optimization: Optional[str] = None,
    calibration_data: Optional[np.ndarray] = None,
    target_fidelity: Optional[float] = None,
    optimization_kwargs: Optional[Dict] = None,
    is_compiled_forest: bool = False,
) -> Optional[str]:
    """Generate optimized Rust code for RandomForestClassifier / ExtraTreesClassifier.

    Returns:
        Generated Rust source string, or `None` to fall back to the standard
        Jinja2 template (`attached` 6-way ILP, `combined`, or `exported`).
    """
    opt = 'exact' if optimization is None else str(optimization).strip().lower()
    if opt not in ALL_RUST_OPTIMIZATIONS:
        raise ValueError(
            'Invalid Rust optimization `{}`. Valid options are: {}.'.format(
                optimization, ', '.join('`{}`'.format(o) for o in ALL_RUST_OPTIMIZATIONS)
            )
        )

    if opt == 'standard':
        return None

    # Auto exact mode: upgrade `attached` transparently when eligible;
    # keep `combined` and `exported` using their dedicated templates.
    if opt == 'exact':
        if template_value != 'attached':
            return None
        ok_qs, _ = can_use_quickscorer(estimators_data, meta_info['n_classes'])
        if ok_qs:
            return generate_quickscorer(estimators_data, meta_info, plas, converter)
        ok_eytz, _ = can_use_eytzinger(
            estimators_data, meta_info['n_features'], meta_info['n_classes']
        )
        if ok_eytz:
            return generate_eytzinger(estimators_data, meta_info, plas, converter)
        return None

    if opt == 'quickscorer':
        if template_value == 'exported':
            raise ValueError(
                'Optimization `quickscorer` generates self-contained Rust code and is not supported '
                'with `template="exported"`; use `template="attached"` or `template="combined"`.'
            )
        max_bytes = int((optimization_kwargs or {}).get('max_table_bytes', 1_048_576))
        ok, reason = can_use_quickscorer(
            estimators_data, meta_info['n_classes'], max_table_bytes=max_bytes
        )
        if not ok:
            raise ValueError('Cannot use `quickscorer` optimization: {}'.format(reason))
        return generate_quickscorer(estimators_data, meta_info, plas, converter)

    if opt == 'eytzinger':
        if template_value == 'exported':
            raise ValueError(
                'Optimization `eytzinger` generates self-contained Rust code and is not supported '
                'with `template="exported"`; use `template="attached"` or `template="combined"`.'
            )
        ok, reason = can_use_eytzinger(
            estimators_data, meta_info['n_features'], meta_info['n_classes']
        )
        if not ok:
            raise ValueError('Cannot use `eytzinger` optimization: {}'.format(reason))
        hot_depth = (optimization_kwargs or {}).get('hot_depth')
        return generate_eytzinger(
            estimators_data, meta_info, plas, converter, hot_depth=hot_depth
        )

    if is_compiled_forest:
        raise ValueError(
            'Cannot combine `compile_mode` with approximate Rust optimization `{}`; '
            '`compile_mode` already compiles/compresses the ensemble.'.format(opt)
        )

    # Approximate / distilled modes require calibration_data (e.g. X_train)
    if calibration_data is None:
        raise ValueError(
            'Optimization `{}` requires `calibration_data` (e.g., `calibration_data=X_train`).'
            .format(opt)
        )
    if template_value == 'exported':
        raise ValueError(
            'Optimization `{}` generates self-contained Rust code and is not supported '
            'with `template="exported"`; use `template="attached"` or `template="combined"`.'
            .format(opt)
        )

    X_cal = np.asarray(calibration_data, dtype=np.float32)
    if X_cal.ndim != 2 or X_cal.shape[1] != meta_info['n_features']:
        raise ValueError(
            'Expected `calibration_data` with shape (n_samples, {}), got {}.'.format(
                meta_info['n_features'], X_cal.shape
            )
        )

    if opt == 'early_exit':
        fid = 0.99 if target_fidelity is None else float(target_fidelity)
        return generate_statistical_early_exit(
            estimator, estimators_data, meta_info, plas, converter,
            X_cal, target_fidelity=fid, opt_kwargs=optimization_kwargs,
        )

    if opt == 'prune':
        return generate_pruned_weighted_forest(
            estimator, estimators_data, meta_info, plas, converter,
            X_cal, opt_kwargs=optimization_kwargs,
        )

    if opt == 'distill_tree':
        return generate_distilled_tree(
            estimator, meta_info, plas, converter, X_cal, opt_kwargs=optimization_kwargs
        )

    if opt == 'distill_oblivious':
        return generate_distilled_oblivious(
            estimator, meta_info, plas, converter, X_cal, opt_kwargs=optimization_kwargs
        )

    if opt == 'distill_mlp':
        return generate_distilled_mlp(
            estimator, meta_info, plas, converter, X_cal, opt_kwargs=optimization_kwargs
        )

    if opt == 'distill_auto':
        fid = 0.97 if target_fidelity is None else float(target_fidelity)
        return generate_distilled_auto(
            estimator, meta_info, plas, converter, X_cal,
            target_fidelity=fid, opt_kwargs=optimization_kwargs,
        )

    return None
