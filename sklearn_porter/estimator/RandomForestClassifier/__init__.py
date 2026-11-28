from copy import deepcopy
from json import dumps, encoder
from textwrap import indent
from typing import Callable, Dict, Optional, Tuple, Union

import numpy as np
from loguru import logger as L

# scikit-learn
from jinja2 import Environment
from sklearn.ensemble import RandomForestClassifier as RandomForestClassifierClass
from sklearn.tree import DecisionTreeClassifier

# sklearn-porter
from sklearn_porter import enums as enum
from sklearn_porter import exceptions as exception
from sklearn_porter.estimator.EstimatorApiABC import EstimatorApiABC
from sklearn_porter.estimator.EstimatorBase import EstimatorBase
from sklearn_porter.estimator.RandomForestClassifier.rust_opt import (
    port_rust_optimized,
)


class RandomForestClassifier(EstimatorBase, EstimatorApiABC):
    """Extract model data and port a RandomForestClassifier classifier."""

    SKLEARN_URL = 'sklearn.ensemble.RandomForestClassifier.html'
    SUPPORTS_RUST_OPTIMIZATION = True

    DEFAULT_LANGUAGE = enum.Language.JAVA
    DEFAULT_TEMPLATE = enum.Template.COMBINED
    DEFAULT_METHOD = enum.Method.PREDICT

    SUPPORT = {
        enum.Language.C: {
            enum.Template.COMBINED: enum.ALL_METHODS,
            enum.Template.DAG_GOTO: enum.ALL_METHODS,
        },
        enum.Language.GO: {
            enum.Template.EXPORTED: enum.ALL_METHODS,
        },
        enum.Language.JAVA: {
            enum.Template.COMBINED: enum.ALL_METHODS,
            enum.Template.EXPORTED: enum.ALL_METHODS,
        },
        enum.Language.JS: {
            enum.Template.ATTACHED: enum.ALL_METHODS,
            enum.Template.COMBINED: enum.ALL_METHODS,
            enum.Template.EXPORTED: enum.ALL_METHODS,
        },
        enum.Language.PHP: {
            enum.Template.ATTACHED: enum.ALL_METHODS,
            enum.Template.EXPORTED: enum.ALL_METHODS,
        },
        enum.Language.RUST: {
            enum.Template.ATTACHED: enum.ALL_METHODS,
            enum.Template.COMBINED: enum.ALL_METHODS,
            enum.Template.EXPORTED: enum.ALL_METHODS,
        },
    }

    estimator = None  # type: RandomForestClassifierClass

    def __init__(self, estimator: RandomForestClassifierClass):
        super().__init__(estimator)
        L.info('Create specific estimator `%s`.', self.estimator_name)
        est = self.estimator  # alias

        # Ensure the forest has been fitted and uses supported base estimators:
        if not hasattr(est, 'estimators_') or not est.estimators_:
            raise exception.NotFittedEstimatorError(self.estimator_name)

        first_estimator = est.estimators_[0]
        if not isinstance(first_estimator, DecisionTreeClassifier):
            msg = 'The used base estimator `{}` is not supported yet.'
            msg = msg.format(first_estimator.__class__.__qualname__)
            raise exception.NotSupportedYetError(msg)

        # Cache estimator attributes:
        self.estimators = list(est.estimators_)
        self.n_estimators = len(self.estimators)
        self.n_features = getattr(first_estimator, 'n_features_in_', None)
        if self.n_features is None:
            self.n_features = getattr(first_estimator, 'n_features_', None)
        if self.n_features is None and hasattr(first_estimator, 'tree_'):
            self.n_features = getattr(first_estimator.tree_, 'n_features', None)
        if self.n_features is None:
            raise exception.NotSupportedYetError('Unable to determine number of input features.')
        self.n_classes = est.n_classes_

        # Extract and save meta information:
        self.meta_info = dict(
            n_estimators=est.n_estimators,
            n_classes=est.n_classes_,
            n_features=self.n_features,
        )
        L.info('Meta info (keys): {}'.format(self.meta_info.keys()))
        L.opt(lazy=True).debug('Meta info: {}'.format(self.meta_info))

        # Extract and save model data:
        self.model_data['estimators'] = []
        for e in est.estimators_:
            tree = e.tree_
            weights = tree.weighted_n_node_samples
            values = tree.value[:, 0, :]
            class_counts = np.rint(values * weights[:, None]).astype(int).tolist()
            self.model_data['estimators'].append(
                dict(
                    lefts=tree.children_left.tolist(),
                    rights=tree.children_right.tolist(),
                    thresholds=tree.threshold.tolist(),
                    classes=class_counts,
                    indices=tree.feature.tolist()
                )
            )
        self._is_compiled_forest = False
        L.info('Model data (keys): {}'.format(self.model_data.keys()))
        L.opt(lazy=True).debug('Model data: {}'.format(self.model_data))

    @classmethod
    def from_compiled_forest(cls, orig_estimator, fdag) -> 'RandomForestClassifier':
        """Create a RandomForestClassifier exporter directly from a compiled FactoredEnsembleDAG."""
        obj = cls.__new__(cls)
        obj.placeholders = deepcopy(cls.placeholders)
        EstimatorBase.__init__(obj, orig_estimator)
        obj.estimators = []
        obj.n_estimators = int(fdag.n_models)
        obj.n_features = int(fdag.n_features)
        obj.n_classes = int(fdag.n_classes)
        obj.meta_info = dict(
            n_estimators=obj.n_estimators,
            n_classes=obj.n_classes,
            n_features=obj.n_features,
        )
        obj.model_data = dict(estimators=fdag.to_porter_forest_dicts())
        obj._is_compiled_forest = True
        return obj

    def port(
        self,
        language: enum.Language,
        template: enum.Template,
        class_name: str,
        converter: Callable[[object], str],
        to_json: bool = False,
        optimization: Optional[str] = None,
        calibration_data: Optional[np.ndarray] = None,
        target_fidelity: Optional[float] = None,
        optimization_kwargs: Optional[Dict] = None,
    ) -> Union[str, Tuple[str, str]]:
        """
        Port an estimator.

        Parameters
        ----------
        language : Language
            The required language.
        template : Template
            The required template.
        class_name : str
            Change the default class name which will be used in the generated
            output. By default the class name of the passed estimator will be
            used, e.g. `DecisionTreeClassifier`.
        converter : Callable
            Change the default converter of all floating numbers from the model
            data. By default a simple string cast `str(value)` will be used.
        to_json : bool (default: False)
            Return the result as JSON string.
        optimization : Optional[str] (default: None)
            Optional Rust optimization strategy. Exact (100% lossless) modes:
            `'exact'` (default for Rust `attached`), `'quickscorer'`, `'eytzinger'`,
            `'standard'`. Approximate/distilled modes (require `calibration_data`):
            `'early_exit'`, `'prune'`, `'distill_auto'`, `'distill_tree'`,
            `'distill_oblivious'`, `'distill_mlp'`.
        calibration_data : Optional[np.ndarray] (default: None)
            Training/calibration feature matrix `(n_samples, n_features)` used by
            approximate/distilled Rust optimization modes.
        target_fidelity : Optional[float] (default: None)
            Target teacher-agreement fidelity (e.g. `0.97` or `0.99`) for
            `'distill_auto'` and `'early_exit'`.
        optimization_kwargs : Optional[Dict] (default: None)
            Fine-grained tuning parameters for the selected optimization mode.

        Returns
        -------
        The ported estimator.
        """
        # Placeholders:
        plas = deepcopy(self.placeholders)  # alias
        plas.update(dict(
            class_name=class_name,
            to_json=to_json,
        ))
        plas.update(self.meta_info)
        plas.setdefault('method_name', self.DEFAULT_METHOD.value)

        if language is enum.Language.RUST:
            optimized = port_rust_optimized(
                estimator=self.estimator,
                estimators_data=self.model_data.get('estimators'),
                meta_info=self.meta_info,
                plas=plas,
                converter=converter,
                template_value=template.value,
                optimization=optimization,
                calibration_data=calibration_data,
                target_fidelity=target_fidelity,
                optimization_kwargs=optimization_kwargs,
                is_compiled_forest=bool(getattr(self, '_is_compiled_forest', False)),
            )
            if optimized is not None:
                return optimized
        elif optimization is not None:
            raise exception.NotSupportedYetError(
                'The `optimization` option is only supported for Rust `RandomForestClassifier` / `ExtraTreesClassifier`.'
            )

        # Templates:
        tpls = self._load_templates(language.value.KEY)
        encoder.FLOAT_REPR = lambda o: converter(o)

        # Make 'exported' variant:
        if template == enum.Template.EXPORTED:
            tpl_class = tpls.get_template('exported.class')
            out_class = tpl_class.render(**plas)
            model_data = self.model_data.get('estimators')
            model_data = dumps(model_data, separators=(',', ':'))
            return out_class, model_data

        # Make 'attached' variant:
        if template == enum.Template.ATTACHED:
            tpl_class = tpls.get_template('attached.class')
            if language is enum.Language.RUST:
                plas.update(self._build_rust_attached_data(converter))
                return tpl_class.render(**plas)

            tpl_init = tpls.get_template('init')
            model_data = self.model_data.get('estimators')
            model_data = dumps(model_data, separators=(',', ':'))

            if language is enum.Language.PHP:
                model_data = "json_decode('" + model_data + "', true)"

            plas['model'] = tpl_init.render(name='model', value=model_data)
            out_class = tpl_class.render(**plas)
            return out_class

        # Make 'dag_goto' variant (zero-indirection C goto-label multi-DAG with noinline guard):
        if template == enum.Template.DAG_GOTO:
            return self._render_c_dag_goto(tpls, plas)

        # Make 'combined' variant:
        # Pick templates:
        tpl_indent = tpls.get_template('indent').render()
        rust_all_pure = (
            self._is_all_pure() if language is enum.Language.RUST else False
        )
        if language is enum.Language.RUST:
            plas['rust_all_pure'] = rust_all_pure

        # Generate functions:
        out_fns = []
        for idx, model_data in enumerate(self.model_data.get('estimators')):
            out_fn = self._create_method(
                templates=tpls,
                language=language.value.KEY,
                converter=converter,
                method_index=str(idx),
                class_name=plas.get('class_name'),
                model_data=model_data,
                rust_all_pure=rust_all_pure,
            )
            out_fns.append(out_fn)
        out_fns = '\n'.join(out_fns)

        # Generate function names:
        tpl_calls = tpls.get_template('combined.method_calls')
        out_calls = []
        for idx in range(self.meta_info.get('n_estimators')):
            plas_copy = deepcopy(plas)
            plas_copy.update(dict(method_index=idx))
            out_call = tpl_calls.render(**plas_copy)
            out_calls.append(out_call)
        out_calls = '\n'.join(out_calls)

        n_indents = 1
        out_calls = indent(out_calls, n_indents * tpl_indent)
        out_calls = out_calls[(n_indents * len(tpl_indent)):]

        # Make method:
        tpl_method = tpls.get_template('combined.method')
        plas_copy = deepcopy(plas)
        plas_copy.update(dict(methods=out_fns, method_calls=out_calls))
        out_method = tpl_method.render(**plas_copy)

        if language in (
            enum.Language.JAVA, enum.Language.JS, enum.Language.RUST
        ):
            n_indents = 1
            out_method = indent(out_method, n_indents * tpl_indent)
            out_method = out_method[(n_indents * len(tpl_indent)):]

        # Make class:
        tpl_class = tpls.get_template('combined.class')
        copy_plas = deepcopy(plas)
        copy_plas.update(dict(method=out_method))
        out_class = tpl_class.render(**copy_plas)
        return out_class

    @staticmethod
    def _floor_f32(val: float) -> float:
        """
        Return the largest finite float32 <= val so `(x: f32) <= threshold`
        matches scikit-learn's `(x as f64) <= threshold` comparison exactly.
        """
        if np.isnan(val):
            return float('nan')
        if val == float('inf'):
            return float('inf')
        if val == float('-inf'):
            return float('-inf')
        f32 = np.float32(val)
        if np.isinf(f32):
            return (
                float(np.finfo(np.float32).max) if val > 0 else float('-inf')
            )
        if float(f32) > val:
            f32 = np.nextafter(f32, np.float32(-np.inf))
        return float(f32)

    @staticmethod
    def _format_rust_float(
        val: float, suffix: str, converter: Callable[[object], str]
    ) -> str:
        """Format a float value as a valid Rust typed floating-point literal."""
        if np.isnan(val):
            return '{}::NAN'.format(suffix)
        if np.isinf(val):
            return (
                '{}::INFINITY'.format(suffix)
                if val > 0 else '{}::NEG_INFINITY'.format(suffix)
            )
        s = converter(val).strip()
        if s.endswith('.'):
            s += '0'
        return '{}_{}'.format(s, suffix)

    def _is_all_pure(self) -> bool:
        """Check whether every reachable leaf in the forest is pure."""
        for est_data in self.model_data.get('estimators'):
            thresholds = est_data['thresholds']
            classes = est_data['classes']
            for idx, thr in enumerate(thresholds):
                if thr == -2.0:
                    counts = classes[idx]
                    non_zero = sum(1 for c in counts if c > 0)
                    if non_zero != 1:
                        return False
        return True

    def _build_rust_attached_data(
        self, converter: Callable[[object], str]
    ) -> Dict[str, object]:
        """
        Pack all decision trees (or compiled BaDAGs) into a single flat Node array
        with deduplicated pre-normalized impure leaf probabilities for Rust.
        """
        from sklearn_porter.estimator.RandomForestClassifier.rust_opt.exact import (
            _has_shared_nodes,
        )

        estimators = self.model_data.get('estimators')
        is_dag = _has_shared_nodes(estimators)
        n_classes = self.meta_info['n_classes']
        n_features = self.meta_info['n_features']

        all_nodes = []
        tree_offsets = []
        impure_leaves = []
        impure_leaves_map = {}
        max_tree_len = 0

        for est_data in estimators:
            lefts = est_data['lefts']
            rights = est_data['rights']
            thresholds = est_data['thresholds']
            indices = est_data['indices']
            classes = est_data['classes']

            tree_start = len(all_nodes)
            tree_offsets.append(tree_start)

            if is_dag:
                # Pack DAG directly in O(n_nodes) preserving shared children.
                for u in range(len(thresholds)):
                    if thresholds[u] != -2.0:
                        thr_f32 = self._floor_f32(thresholds[u])
                        all_nodes.append(
                            ('internal', thr_f32, indices[u], int(rights[u]), int(lefts[u]))
                        )
                    else:
                        counts = classes[u]
                        total = float(sum(counts))
                        non_zero = [i for i, c in enumerate(counts) if c > 0]
                        if total > 0.0 and len(non_zero) == 1:
                            all_nodes.append(('pure', 0.0, None, non_zero[0], 0))
                        else:
                            if total == 0.0:
                                probs = tuple(
                                    1.0 / n_classes for _ in range(n_classes)
                                )
                            else:
                                probs = tuple(c / total for c in counts)
                            leaf_idx = impure_leaves_map.get(probs)
                            if leaf_idx is None:
                                leaf_idx = len(impure_leaves)
                                impure_leaves_map[probs] = leaf_idx
                                impure_leaves.append(probs)
                            all_nodes.append(('impure', 0.0, None, leaf_idx, 0))
            else:
                # Iterative pre-order DFS so left child is always at rel_idx + 1.
                stack = [(0, None)]
                while stack:
                    src_idx, parent_abs = stack.pop()
                    rel_dst = len(all_nodes) - tree_start
                    if parent_abs is not None:
                        kind, thr, feat, _, _ = all_nodes[parent_abs]
                        all_nodes[parent_abs] = (kind, thr, feat, rel_dst, 0)

                    if thresholds[src_idx] != -2.0:
                        parent_pos = len(all_nodes)
                        thr_f32 = self._floor_f32(thresholds[src_idx])
                        all_nodes.append(('internal', thr_f32, indices[src_idx], 0, 0))
                        # Push right first so left is popped immediately next.
                        stack.append((rights[src_idx], parent_pos))
                        stack.append((lefts[src_idx], None))
                    else:
                        counts = classes[src_idx]
                        total = float(sum(counts))
                        non_zero = [i for i, c in enumerate(counts) if c > 0]
                        if total > 0.0 and len(non_zero) == 1:
                            all_nodes.append(('pure', 0.0, None, non_zero[0], 0))
                        else:
                            if total == 0.0:
                                probs = tuple(
                                    1.0 / n_classes for _ in range(n_classes)
                                )
                            else:
                                probs = tuple(c / total for c in counts)
                            leaf_idx = impure_leaves_map.get(probs)
                            if leaf_idx is None:
                                leaf_idx = len(impure_leaves)
                                impure_leaves_map[probs] = leaf_idx
                                impure_leaves.append(probs)
                            all_nodes.append(('impure', 0.0, None, leaf_idx, 0))

            tree_len = len(all_nodes) - tree_start
            if tree_len > max_tree_len:
                max_tree_len = tree_len

        all_pure = len(impure_leaves) == 0
        fits_u16 = (
            n_features < 65534
            and max_tree_len <= 65535
            and n_classes <= 65535
            and len(impure_leaves) <= 65535
        )
        idx_type = 'u16' if fits_u16 else 'u32'

        node_lines = []
        for kind, thr, feat, right_or_leaf, left_child in all_nodes:
            if is_dag:
                if kind == 'internal':
                    thr_str = self._format_rust_float(thr, 'f32', converter)
                    node_lines.append(
                        '    Node({}, {}, {}, {}),'.format(
                            thr_str, feat, right_or_leaf, left_child
                        )
                    )
                elif kind == 'pure':
                    node_lines.append(
                        '    Node(0.0_f32, LEAF_PURE, {}, 0),'.format(right_or_leaf)
                    )
                else:
                    node_lines.append(
                        '    Node(0.0_f32, LEAF_IMPURE, {}, 0),'.format(right_or_leaf)
                    )
            else:
                if kind == 'internal':
                    thr_str = self._format_rust_float(thr, 'f32', converter)
                    node_lines.append(
                        '    Node({}, {}, {}),'.format(thr_str, feat, right_or_leaf)
                    )
                elif kind == 'pure':
                    node_lines.append(
                        '    Node(0.0_f32, LEAF_PURE, {}),'.format(right_or_leaf)
                    )
                else:
                    node_lines.append(
                        '    Node(0.0_f32, LEAF_IMPURE, {}),'.format(right_or_leaf)
                    )

        leaf_lines = []
        for probs in impure_leaves:
            vals = ', '.join(
                self._format_rust_float(p, 'f64', converter) for p in probs
            )
            leaf_lines.append('    [{}],'.format(vals))

        return dict(
            rust_is_dag=is_dag,
            rust_idx_type=idx_type,
            rust_all_pure=all_pure,
            rust_n_nodes=len(all_nodes),
            rust_nodes='\n'.join(node_lines),
            rust_tree_offsets=', '.join(str(o) for o in tree_offsets),
            rust_n_impure_leaves=len(impure_leaves),
            rust_leaf_probas='\n'.join(leaf_lines),
        )

    def _create_rust_tree(
        self,
        converter: Callable[[object], str],
        left_nodes: list,
        right_nodes: list,
        thresholds: list,
        values: list,
        features: list,
        node: int,
        depth: int,
        all_pure: bool,
    ) -> str:
        """Render a single decision tree as optimized Rust if/else statements."""
        ind = '    ' * depth
        if thresholds[node] != -2.0:
            thr = self._format_rust_float(
                self._floor_f32(thresholds[node]), 'f32', converter
            )
            left_body = self._create_rust_tree(
                converter, left_nodes, right_nodes, thresholds, values,
                features, left_nodes[node], depth + 1, all_pure
            )
            right_node = right_nodes[node]
            if thresholds[right_node] != -2.0:
                right_branch = self._create_rust_tree(
                    converter, left_nodes, right_nodes, thresholds, values,
                    features, right_node, depth, all_pure
                )
                return (
                    '{ind}if features[{feat}] <= {thr} {{\n'
                    '{left_body}\n'
                    '{ind}}} else {right_branch}'
                ).format(
                    ind=ind,
                    feat=features[node],
                    thr=thr,
                    left_body=left_body,
                    right_branch=right_branch.lstrip(),
                )
            right_body = self._create_rust_tree(
                converter, left_nodes, right_nodes, thresholds, values,
                features, right_node, depth + 1, all_pure
            )
            return (
                '{ind}if features[{feat}] <= {thr} {{\n'
                '{left_body}\n'
                '{ind}}} else {{\n'
                '{right_body}\n'
                '{ind}}}'
            ).format(
                ind=ind,
                feat=features[node],
                thr=thr,
                left_body=left_body,
                right_body=right_body,
            )

        counts = values[node]
        total = float(sum(counts))
        n_classes = len(counts)
        if all_pure:
            cls_idx = next(i for i, c in enumerate(counts) if c > 0)
            return '{ind}counts[{cls_idx}] += 1;'.format(
                ind=ind, cls_idx=cls_idx
            )

        lines = []
        if total == 0.0:
            val_str = self._format_rust_float(1.0 / n_classes, 'f64', converter)
            for i in range(n_classes):
                lines.append(
                    '{ind}probas[{i}] += {val};'.format(
                        ind=ind, i=i, val=val_str
                    )
                )
        else:
            non_zero = [(i, c) for i, c in enumerate(counts) if c > 0]
            if len(non_zero) == 1:
                lines.append(
                    '{ind}probas[{i}] += 1.0;'.format(
                        ind=ind, i=non_zero[0][0]
                    )
                )
            else:
                for i, c in non_zero:
                    val_str = self._format_rust_float(
                        c / total, 'f64', converter
                    )
                    lines.append(
                        '{ind}probas[{i}] += {val};'.format(
                            ind=ind, i=i, val=val_str
                        )
                    )
        return '\n'.join(lines)

    def _create_rust_dag(
        self,
        converter: Callable[[object], str],
        left_nodes: list,
        right_nodes: list,
        thresholds: list,
        values: list,
        features: list,
        all_pure: bool,
    ) -> str:
        """Render a DAG with shared children as an O(n_nodes) Rust match loop."""
        lines = [
            '    let mut node: usize = 0;',
            '    loop {',
            '        match node {',
        ]
        for u in range(len(thresholds)):
            if thresholds[u] != -2.0:
                thr = self._format_rust_float(
                    self._floor_f32(thresholds[u]), 'f32', converter
                )
                lines.append(
                    '            {u} => node = if features[{feat}] <= {thr} {{ {l} }} else {{ {r} }},'.format(
                        u=u,
                        feat=int(features[u]),
                        thr=thr,
                        l=int(left_nodes[u]),
                        r=int(right_nodes[u]),
                    )
                )
            else:
                leaf_body = self._create_rust_tree(
                    converter, left_nodes, right_nodes, thresholds, values,
                    features, u, 4, all_pure
                )
                lines.append('            {} => {{'.format(u))
                lines.append(leaf_body)
                lines.append('                break;')
                lines.append('            }')
        lines.append('            _ => unreachable!(),')
        lines.append('        }')
        lines.append('    }')
        return '\n'.join(lines)

    def _create_method(
        self,
        templates: Environment,
        language: str,
        converter: Callable[[object], str],
        method_index: str,
        class_name: str,
        model_data: dict,
        rust_all_pure: bool = False,
    ):
        """
        Port a method for a single tree.

        Parameters
        ----------
        templates : Dict[str, str]
            All relevant templates.
        language
            The required language.
        converter
            The number converter.
        method_index : str
            The index of a single decision tree.
        class_name : str
            The class name.
        model_data : dict
            The model data of the single decision tree.

        Returns
        -------
        out_tree : str
            The created method as string.
        """
        if language == enum.Language.RUST.value.KEY:
            from sklearn_porter.estimator.RandomForestClassifier.rust_opt.exact import (
                _has_shared_nodes,
            )

            if _has_shared_nodes([model_data]):
                tree = self._create_rust_dag(
                    converter, model_data.get('lefts'), model_data.get('rights'),
                    model_data.get('thresholds'), model_data.get('classes'),
                    model_data.get('indices'), rust_all_pure
                )
            else:
                tree = self._create_rust_tree(
                    converter, model_data.get('lefts'), model_data.get('rights'),
                    model_data.get('thresholds'), model_data.get('classes'),
                    model_data.get('indices'), 0, 1, rust_all_pure
                )
        else:
            tree = self._create_tree(
                templates, language, converter, model_data.get('lefts'),
                model_data.get('rights'), model_data.get('thresholds'),
                model_data.get('classes'), model_data.get('indices'), 0, 1
            )

        tpl_tree = templates.get_template('combined.tree')
        rust_inline_never = (
            language == enum.Language.RUST.value.KEY
            and len(model_data.get('thresholds', [])) > 31
        )
        out_tree = tpl_tree.render(
            tree=tree,
            n_classes=self.meta_info.get('n_classes'),
            n_estimators=self.meta_info.get('n_estimators'),
            method_index=method_index,
            class_name=class_name,
            rust_all_pure=rust_all_pure,
            rust_inline_never=rust_inline_never,
        )
        return out_tree

    def _create_tree(
        self, tpls: Environment, language: str,
        converter: Callable[[object], str], left_nodes: list, right_nodes: list,
        threshold: list, value: list, features: list, node: int, depth: int
    ):
        """
        The ported single tree as function or method.

        Parameters
        ----------
        tpls : Environment
            All relevant templates.
        language
            The required language.
        converter
            The number converter.
        left_nodes : list
            The left children node.
        right_nodes : list
            The left children node.
        threshold : list
            The decision thresholds.
        value : list
            The label or class.
        features : list
            The feature values.
        node : list
            The current node.
        depth : list
            The tree depth.

        Returns
        -------
        A single branch of a DecisionTreeClassifier.
        """
        out = ''
        out_indent = tpls.get_template('indent').render()
        if threshold[node] != -2.0:
            if node != 0:
                out += '\n'

            val_a = 'features[{}]'.format(features[node])
            if language is enum.Language.PHP:
                val_a = '$' + val_a
            val_b = converter(threshold[node])
            tpl_if = tpls.get_template('if')
            out_if = tpl_if.render(a=val_a, op='<=', b=val_b)
            if node != 0:
                out_if = indent(out_if, depth * out_indent)
            out += out_if

            if left_nodes[node] != -1.0:
                out += self._create_tree(
                    tpls,
                    language,
                    converter,
                    left_nodes,
                    right_nodes,
                    threshold,
                    value,
                    features,
                    left_nodes[node],
                    depth + 1,
                )

            out += '\n'
            out_else = tpls.get_template('else').render()
            out_else = indent(out_else, depth * out_indent)
            out += out_else

            if right_nodes[node] != -1.0:
                out += self._create_tree(
                    tpls,
                    language,
                    converter,
                    left_nodes,
                    right_nodes,
                    threshold,
                    value,
                    features,
                    right_nodes[node],
                    depth + 1,
                )

            out += '\n'
            out_endif = tpls.get_template('endif').render()
            out_endif = indent(out_endif, depth * out_indent)
            out += out_endif
        else:
            clazzes = []
            tpl = 'classes[{0}] = {1}'
            if language is enum.Language.PHP:
                tpl = '$' + tpl
            tpl = indent(tpl, depth * out_indent)

            for i, rate in enumerate(value[node]):
                if int(rate) > 0:
                    clazz = tpl.format(i, rate)
                    clazz = '\n' + clazz
                    clazzes.append(clazz)

            out_join = tpls.get_template('join').render()
            out += out_join.join(clazzes) + out_join
        return out

    def _render_c_dag_goto(self, tpls: Environment, plas: dict) -> str:
        estimators_data = self.model_data.get('estimators', [])
        n_estimators = max(len(estimators_data), 1)
        n_classes = int(self.meta_info['n_classes'])
        total_nodes = sum(len(ed['lefts']) for ed in estimators_data)

        # Guard against GCC -O3 block-duplication blowup when inlining large multi-DAGs
        fn_qual = 'static PORTER_NOINLINE void' if (n_estimators > 1 and total_nodes > 300) else 'static inline void'

        fn_blocks = []
        call_lines = []
        inv_n = 1.0 / float(n_estimators)

        for m_idx, ed in enumerate(estimators_data):
            lefts = ed['lefts']
            rights = ed['rights']
            thresholds = ed['thresholds']
            indices = ed['indices']
            classes = ed['classes']
            n_nodes = len(lefts)

            lines = ['{} dag_{}(const float features[N_FEATURES], double *output) {{'.format(fn_qual, m_idx)]
            if lefts[0] == -1:
                row = classes[0]
                s = float(sum(row))
                for c in range(n_classes):
                    p = (1.0 / n_classes) if s <= 0.0 else (float(row[c]) / s)
                    v = p * inv_n
                    if v != 0.0:
                        lines.append('    output[{}] += {:.17g};'.format(c, v))
                lines.append('}')
            else:
                for u in range(n_nodes):
                    lines.append('L_{}_{}:'.format(m_idx, u))
                    if lefts[u] == -1:
                        row = classes[u]
                        s = float(sum(row))
                        for c in range(n_classes):
                            p = (1.0 / n_classes) if s <= 0.0 else (float(row[c]) / s)
                            v = p * inv_n
                            if v != 0.0:
                                lines.append('    output[{}] += {:.17g};'.format(c, v))
                        lines.append('    return;')
                    else:
                        lines.append(
                            '    if (features[{}] <= {:.17g}) goto L_{}_{}; else goto L_{}_{};'.format(
                                int(indices[u]), float(thresholds[u]),
                                m_idx, int(lefts[u]), m_idx, int(rights[u])
                            )
                        )
                lines.append('}')

            fn_blocks.append('\n'.join(lines))
            call_lines.append('    dag_{}(features, result);'.format(m_idx))

        tpl_class = tpls.get_template('dag_goto.class')
        plas_copy = deepcopy(plas)
        plas_copy.update(dict(
            dag_functions='\n\n'.join(fn_blocks),
            dag_calls='\n'.join(call_lines),
        ))
        return tpl_class.render(**plas_copy)
