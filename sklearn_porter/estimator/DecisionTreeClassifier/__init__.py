from copy import deepcopy
from json import dumps, encoder
from textwrap import indent
from typing import Callable, Tuple, Union

import numpy as np
from jinja2 import Environment
from loguru import logger as L

# scikit-learn
from sklearn.tree import DecisionTreeClassifier as DecisionTreeClassifierClass

# sklearn-porter
from sklearn_porter import enums as enum
from sklearn_porter import exceptions as exception
from sklearn_porter.estimator.EstimatorApiABC import EstimatorApiABC
from sklearn_porter.estimator.EstimatorBase import EstimatorBase


class DecisionTreeClassifier(EstimatorBase, EstimatorApiABC):
    """Extract model data and port a DecisionTreeClassifier classifier."""

    SKLEARN_URL = 'sklearn.tree.DecisionTreeClassifier.html'

    DEFAULT_LANGUAGE = enum.Language.JAVA
    DEFAULT_TEMPLATE = enum.Template.ATTACHED
    DEFAULT_METHOD = enum.Method.PREDICT

    SUPPORT = {
        enum.Language.C: {
            enum.Template.ATTACHED: enum.ALL_METHODS,
            enum.Template.COMBINED: enum.ALL_METHODS,
            enum.Template.DAG_GOTO: enum.ALL_METHODS,
            enum.Template.PACKED: enum.ALL_METHODS,
        },
        enum.Language.GO: {
            enum.Template.ATTACHED: enum.ALL_METHODS,
            enum.Template.COMBINED: enum.ALL_METHODS,
            enum.Template.EXPORTED: enum.ALL_METHODS,
        },
        enum.Language.JAVA: {
            enum.Template.ATTACHED: enum.ALL_METHODS,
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
            enum.Template.COMBINED: enum.ALL_METHODS,
            enum.Template.EXPORTED: enum.ALL_METHODS,
        },
        enum.Language.RUBY: {
            enum.Template.ATTACHED: enum.ALL_METHODS,
            enum.Template.COMBINED: enum.ALL_METHODS,
            enum.Template.EXPORTED: enum.ALL_METHODS,
        },
        enum.Language.RUST: {
            enum.Template.ATTACHED: enum.ALL_METHODS,
            enum.Template.COMBINED: enum.ALL_METHODS,
            enum.Template.EXPORTED: enum.ALL_METHODS,
        },
    }

    estimator = None  # type: DecisionTreeClassifierClass

    def __init__(self, estimator: DecisionTreeClassifierClass):
        super().__init__(estimator)
        L.info('Create specific estimator `%s`.', self.estimator_name)
        est = self.estimator  # alias

        # Is the estimator fitted?
        if not hasattr(est, 'tree_') or not hasattr(est.tree_, 'value'):
            raise exception.NotFittedEstimatorError(self.estimator_name)

        n_features = getattr(est, 'n_features_in_', None)
        if n_features is None:
            n_features = getattr(est, 'n_features_', None)
        if n_features is None:
            n_features = getattr(est.tree_, 'n_features', None)
        if n_features is None:
            raise exception.NotFittedEstimatorError(self.estimator_name)

        # Extract and save meta information:
        tree = est.tree_
        self.meta_info = dict(
            n_features=int(n_features),
            n_classes=int(tree.value.shape[2]),
        )
        L.info('Meta info (keys): {}'.format(self.meta_info.keys()))
        L.opt(lazy=True).debug('Meta info: {}'.format(self.meta_info))

        # Extract and save model data (supports both pre-1.4 raw counts and >=1.4 proportions):
        raw_values = tree.value[:, 0, :]
        if hasattr(tree, 'weighted_n_node_samples') and np.allclose(raw_values.sum(axis=1), 1.0, atol=1e-5):
            class_counts = np.rint(raw_values * tree.weighted_n_node_samples[:, None]).astype(int).tolist()
        else:
            class_counts = np.rint(raw_values).astype(int).tolist()

        self.model_data = dict(
            lefts=tree.children_left.tolist(),
            rights=tree.children_right.tolist(),
            thresholds=tree.threshold.tolist(),
            indices=tree.feature.tolist(),
            classes=class_counts,
        )
        self._compiled_dag = None
        L.info('Model data (keys): {}'.format(self.model_data.keys()))
        L.opt(lazy=True).debug('Model data: {}'.format(self.model_data))

    @classmethod
    def from_compiled_dag(cls, orig_estimator, dag) -> 'DecisionTreeClassifier':
        """Create a DecisionTreeClassifier exporter directly from a compiled BaT/BaDAG."""
        obj = cls.__new__(cls)
        obj.placeholders = deepcopy(cls.placeholders)
        EstimatorBase.__init__(obj, orig_estimator)
        obj.meta_info = dict(
            n_features=int(dag.n_features),
            n_classes=int(dag.n_classes),
        )
        obj.model_data = dag.to_porter_dict()
        obj._compiled_dag = dag
        return obj

    def port(
        self,
        language: enum.Language,
        template: enum.Template,
        class_name: str,
        converter: Callable[[object], str],
        to_json: bool = False,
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

        Returns
        -------
        out_class : str
            The ported estimator.
        """
        # Placeholders:
        plas = deepcopy(self.placeholders)  # alias
        plas.update(dict(
            class_name=class_name,
            to_json=to_json,
        ))
        plas.update(self.meta_info)

        # Templates:
        tpls = self._load_templates(language.value.KEY)

        # Make 'exported' variant:
        if template == enum.Template.EXPORTED:
            tpl_class = tpls.get_template('exported.class')
            out_class = tpl_class.render(**plas)
            # converter = kwargs.get('converter')
            encoder.FLOAT_REPR = lambda o: converter(o)
            model_data = dumps(self.model_data, separators=(',', ':'))
            return out_class, model_data

        # Make 'dag_goto' variant (zero-indirection C goto-label BaDAG):
        if template == enum.Template.DAG_GOTO:
            return self._render_c_dag_goto(tpls, plas)

        # Make 'packed' variant (8-byte cache-packed C BaDAG with wide fallback):
        if template == enum.Template.PACKED:
            return self._render_c_packed(tpls, plas)

        # Make Rust 'attached' or 'combined' variant (DAG-native):
        if language == enum.Language.RUST:
            if template == enum.Template.ATTACHED:
                return self._render_rust_attached(tpls, plas, converter)
            if template == enum.Template.COMBINED:
                return self._render_rust_combined(tpls, plas, converter)

        # Make 'atatched' or 'combined' variant:
        # Pick templates:
        tpl_int = tpls.get_template('int').render()
        tpl_double = tpls.get_template('double').render()
        tpl_arr_1 = tpls.get_template('arr[]')
        tpl_arr_2 = tpls.get_template('arr[][]')
        tpl_in_brackets = tpls.get_template('in_brackets')

        # Make contents:
        lefts_val = list(map(str, self.model_data.get('lefts')))
        lefts_str = tpl_arr_1.render(
            type=tpl_int,
            name='lefts',
            values=', '.join(lefts_val),
            n=len(lefts_val),
        )

        rights_val = list(map(str, self.model_data.get('rights')))
        rights_str = tpl_arr_1.render(
            type=tpl_int,
            name='rights',
            values=', '.join(rights_val),
            n=len(rights_val),
        )

        thresholds_val = list(map(converter, self.model_data.get('thresholds')))
        thresholds_str = tpl_arr_1.render(
            type=tpl_double,
            name='thresholds',
            values=', '.join(thresholds_val),
            n=len(thresholds_val),
        )

        indices_val = list(map(str, self.model_data.get('indices')))
        indices_str = tpl_arr_1.render(
            type=tpl_int,
            name='indices',
            values=', '.join(indices_val),
            n=len(indices_val),
        )

        classes_val = [
            list(map(str, e)) for e in self.model_data.get('classes')
        ]
        classes_str = [', '.join(e) for e in classes_val]
        classes_str = ', '.join(
            [tpl_in_brackets.render(value=e) for e in classes_str]
        )
        classes_str = tpl_arr_2.render(
            type=tpl_int,
            name='classes',
            values=classes_str,
            n=len(classes_val),
            m=len(classes_val[0]),
        )

        plas.update(
            dict(
                lefts=lefts_str,
                rights=rights_str,
                thresholds=thresholds_str,
                indices=indices_str,
                classes=classes_str,
            )
        )

        # Make 'attached' variant:
        if template == enum.Template.ATTACHED:
            tpl_class = tpls.get_template('attached.class')
            out_class = tpl_class.render(**plas)
            return out_class

        # Make 'combined' variant:
        if template == enum.Template.COMBINED:
            dag = getattr(self, '_compiled_dag', None)
            if dag is not None and dag.is_dag and dag.n_tree_leaves > 2000:
                L.warning(
                    'Unrolling a large compiled BaDAG ({} unique nodes, {} tree paths) '
                    'into `combined` if/else code; consider `attached` or `exported` '
                    'templates to preserve DAG compactness.',
                    dag.n_nodes,
                    dag.n_tree_leaves,
                )
            tpl_class = tpls.get_template('combined.class')
            out_tree = self._create_tree(tpls, language, converter)
            plas.update(dict(tree=out_tree))
            out_class = tpl_class.render(**plas)
            return out_class

    def _create_tree(
        self,
        tpls: Environment,
        language: enum.Language,
        converter: Callable[[object], str],
    ):
        """
        Build a decision tree.

        Parameters
        ----------
        tpls : Environment
            All relevant templates.
        language : str
            The required language.
        converter : Callable[[object], str]
            The number converter.

        Returns
        -------
        A tree of a DecisionTreeClassifier.
        """
        n_indents = (
            1 if language in {
                enum.Language.JAVA, enum.Language.JS, enum.Language.PHP,
                enum.Language.RUBY
            } else 0
        )
        return self._create_branch(
            tpls,
            language,
            converter,
            self.model_data.get('lefts'),
            self.model_data.get('rights'),
            self.model_data.get('thresholds'),
            self.model_data.get('classes'),
            self.model_data.get('indices'),
            0,
            n_indents,
        )

    def _create_branch(
        self,
        tpls: Environment,
        language: enum.Language,
        converter: Callable[[object], str],
        left_nodes: list,
        right_nodes: list,
        threshold: list,
        value: list,
        features: list,
        node: int,
        depth: int,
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
            out += '\n'
            val_a = 'features[{}]'.format(features[node])
            if language is enum.Language.PHP:
                val_a = '$' + val_a
            val_b = converter(threshold[node])
            tpl_if = tpls.get_template('if')
            out_if = tpl_if.render(a=val_a, op='<=', b=val_b)
            out_if = indent(out_if, depth * out_indent)
            out += out_if

            if left_nodes[node] != -1.0:
                out += self._create_branch(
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
                out += self._create_branch(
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

    @staticmethod
    def _c_float_literal(val: float) -> str:
        s = '{:.9g}'.format(float(val))
        if '.' not in s and 'e' not in s and 'E' not in s:
            s += '.0'
        return s + 'f'

    @staticmethod
    def _floor_float32(val: float) -> float:
        """Largest float32 <= val so `(float32)x <= (float64)val` is bit-exact in float32."""
        f32 = np.float32(val)
        if float(f32) > float(val):
            f32 = np.nextafter(f32, np.float32(-np.inf))
        return float(f32)

    @staticmethod
    def _leaf_argmax_and_proba(row):
        total = float(sum(row))
        n_c = len(row)
        best = 0
        for c in range(1, n_c):
            if row[c] > row[best]:
                best = c
        if total <= 0.0:
            probs = [1.0 / n_c] * n_c
        else:
            probs = [float(v) / total for v in row]
        return best, probs

    def _render_c_dag_goto(self, tpls: Environment, plas: dict) -> str:
        lefts = self.model_data['lefts']
        rights = self.model_data['rights']
        thresholds = self.model_data['thresholds']
        indices = self.model_data['indices']
        classes = self.model_data['classes']
        n_nodes = len(lefts)
        n_classes = int(self.meta_info['n_classes'])

        # 1. predict() body
        pred_lines = []
        if lefts[0] == -1:
            best, _ = self._leaf_argmax_and_proba(classes[0])
            pred_lines.append('    return {};'.format(best))
        else:
            for u in range(n_nodes):
                if lefts[u] == -1:
                    continue
                l_id, r_id = int(lefts[u]), int(rights[u])
                if lefts[l_id] == -1:
                    l_best, _ = self._leaf_argmax_and_proba(classes[l_id])
                    l_stmt = 'return {};'.format(l_best)
                else:
                    l_stmt = 'goto L_{};'.format(l_id)
                if lefts[r_id] == -1:
                    r_best, _ = self._leaf_argmax_and_proba(classes[r_id])
                    r_stmt = 'return {};'.format(r_best)
                else:
                    r_stmt = 'goto L_{};'.format(r_id)
                pred_lines.append('L_{}:'.format(u))
                pred_lines.append(
                    '    if (features[{}] <= {:.17g}) {{ {} }} else {{ {} }}'.format(
                        int(indices[u]), float(thresholds[u]), l_stmt, r_stmt
                    )
                )

        # 2. predict_proba() body
        proba_lines = []
        if lefts[0] == -1:
            _, probs = self._leaf_argmax_and_proba(classes[0])
            for c in range(n_classes):
                proba_lines.append('    result[{}] = {:.17g};'.format(c, probs[c]))
        else:
            for u in range(n_nodes):
                proba_lines.append('P_{}:'.format(u))
                if lefts[u] == -1:
                    _, probs = self._leaf_argmax_and_proba(classes[u])
                    for c in range(n_classes):
                        proba_lines.append('    result[{}] = {:.17g};'.format(c, probs[c]))
                    proba_lines.append('    return;')
                else:
                    proba_lines.append(
                        '    if (features[{}] <= {:.17g}) goto P_{}; else goto P_{};'.format(
                            int(indices[u]), float(thresholds[u]), int(lefts[u]), int(rights[u])
                        )
                    )

        tpl_class = tpls.get_template('dag_goto.class')
        plas_copy = deepcopy(plas)
        plas_copy.update(dict(
            predict_body='\n'.join(pred_lines),
            predict_proba_body='\n'.join(proba_lines),
        ))
        return tpl_class.render(**plas_copy)

    def _render_c_packed(self, tpls: Environment, plas: dict) -> str:
        lefts = self.model_data['lefts']
        rights = self.model_data['rights']
        thresholds = self.model_data['thresholds']
        indices = self.model_data['indices']
        classes = self.model_data['classes']
        n_nodes = len(lefts)
        n_features = int(self.meta_info['n_features'])
        n_classes = int(self.meta_info['n_classes'])

        # Build compact leaf probability table (16-bit quantized simplex probabilities)
        leaf_map = {}
        leaf_rows = []
        for u in range(n_nodes):
            if lefts[u] == -1:
                leaf_map[u] = len(leaf_rows)
                best, probs = self._leaf_argmax_and_proba(classes[u])
                qrow = [int(round(p * 65535.0)) for p in probs]
                if sum(qrow) <= 0:
                    qrow[best] = 65535
                leaf_rows.append((best, qrow))

        n_leaves = len(leaf_rows)
        is_compact = (
            n_nodes < 4096
            and n_features < 128
            and n_classes < 256
            and n_leaves < 4096
        )

        node_lines = []
        if is_compact:
            for u in range(n_nodes):
                if lefts[u] == -1:
                    l_idx = leaf_map[u]
                    best = leaf_rows[l_idx][0]
                    meta = (1 << 31) | ((l_idx & 0xFFF) << 8) | (best & 0xFF)
                    node_lines.append('    {{{}u, 0.0f}},'.format(meta))
                else:
                    meta = (
                        ((int(indices[u]) & 0x7F) << 24)
                        | ((int(rights[u]) & 0xFFF) << 12)
                        | (int(lefts[u]) & 0xFFF)
                    )
                    thr32 = self._floor_float32(float(thresholds[u]))
                    node_lines.append(
                        '    {{{}u, {}}},'.format(meta, self._c_float_literal(thr32))
                    )
        else:
            for u in range(n_nodes):
                if lefts[u] == -1:
                    l_idx = leaf_map[u]
                    best = leaf_rows[l_idx][0]
                    node_lines.append(
                        '    {{-1, -1, {}, {}, -2.0}},'.format(best, l_idx)
                    )
                else:
                    node_lines.append(
                        '    {{{}, {}, {}, 0, {:.17g}}},'.format(
                            int(lefts[u]), int(rights[u]), int(indices[u]), float(thresholds[u])
                        )
                    )

        leaf_proba_lines = [
            '    {{{}}},'.format(', '.join(str(v) for v in qrow))
            for _, qrow in leaf_rows
        ]

        tpl_class = tpls.get_template('packed.class')
        plas_copy = deepcopy(plas)
        plas_copy.update(dict(
            is_compact=is_compact,
            n_nodes=n_nodes,
            n_leaves=n_leaves,
            packed_nodes='\n'.join(node_lines),
            leaf_probas='\n'.join(leaf_proba_lines),
        ))
        return tpl_class.render(**plas_copy)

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

    @staticmethod
    def _has_shared_dag_nodes(lefts: list, rights: list) -> bool:
        """Return True if any reachable node has in-degree > 1 (shared DAG node)."""
        if not lefts:
            return False
        visited = {0}
        stack = [0]
        while stack:
            u = stack.pop()
            for child in (int(lefts[u]), int(rights[u])):
                if child >= 0:
                    if child in visited:
                        return True
                    visited.add(child)
                    stack.append(child)
        return False

    def _render_rust_attached(
        self,
        tpls: Environment,
        plas: dict,
        converter: Callable[[object], str],
    ) -> str:
        """Render a DAG-native flat-array Rust DecisionTreeClassifier."""
        lefts = self.model_data['lefts']
        rights = self.model_data['rights']
        thresholds = self.model_data['thresholds']
        indices = self.model_data['indices']
        classes = self.model_data['classes']

        n_nodes = len(lefts)
        n_features = int(self.meta_info['n_features'])
        n_classes = int(self.meta_info['n_classes'])

        impure_leaves = []
        impure_leaves_map = {}
        raw_nodes = []

        for u in range(n_nodes):
            if lefts[u] != -1 and thresholds[u] != -2.0:
                thr_f32 = self._floor_float32(float(thresholds[u]))
                raw_nodes.append(
                    ('internal', thr_f32, int(indices[u]), int(rights[u]), int(lefts[u]))
                )
            else:
                counts = classes[u]
                total = float(sum(counts))
                non_zero = [i for i, c in enumerate(counts) if c > 0]
                if total > 0.0 and len(non_zero) == 1:
                    raw_nodes.append(('pure', 0.0, None, non_zero[0], 0))
                else:
                    if total == 0.0:
                        probs = tuple(1.0 / n_classes for _ in range(n_classes))
                    else:
                        probs = tuple(float(c) / total for c in counts)
                    leaf_idx = impure_leaves_map.get(probs)
                    if leaf_idx is None:
                        leaf_idx = len(impure_leaves)
                        impure_leaves_map[probs] = leaf_idx
                        impure_leaves.append(probs)
                    raw_nodes.append(('impure', 0.0, None, leaf_idx, 0))

        all_pure = len(impure_leaves) == 0
        fits_u16 = (
            n_features < 65534
            and n_nodes <= 65535
            and n_classes <= 65535
            and len(impure_leaves) <= 65535
        )
        idx_type = 'u16' if fits_u16 else 'u32'

        node_lines = []
        for kind, thr, feat, right_or_leaf, left_child in raw_nodes:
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

        leaf_lines = []
        for probs in impure_leaves:
            vals = ', '.join(
                self._format_rust_float(p, 'f64', converter) for p in probs
            )
            leaf_lines.append('    [{}],'.format(vals))

        tpl_class = tpls.get_template('attached.class')
        plas_copy = deepcopy(plas)
        plas_copy.update(dict(
            rust_idx_type=idx_type,
            rust_all_pure=all_pure,
            rust_n_nodes=n_nodes,
            rust_nodes='\n'.join(node_lines),
            rust_n_impure_leaves=len(impure_leaves),
            rust_leaf_probas='\n'.join(leaf_lines),
        ))
        return tpl_class.render(**plas_copy)

    def _render_rust_combined(
        self,
        tpls: Environment,
        plas: dict,
        converter: Callable[[object], str],
    ) -> str:
        """Render a Rust combined DecisionTreeClassifier (if/else for trees, O(n_nodes) match-loop for DAGs)."""
        lefts = self.model_data['lefts']
        rights = self.model_data['rights']
        thresholds = self.model_data['thresholds']
        indices = self.model_data['indices']
        classes = self.model_data['classes']
        n_classes = int(self.meta_info['n_classes'])
        is_dag = self._has_shared_dag_nodes(lefts, rights)

        def _leaf_proba_expr(u: int) -> str:
            counts = classes[u]
            total = float(sum(counts))
            if total <= 0.0:
                probs = [1.0 / n_classes for _ in range(n_classes)]
            else:
                probs = [float(c) / total for c in counts]
            vals = ', '.join(
                self._format_rust_float(p, 'f64', converter) for p in probs
            )
            return '[{}]'.format(vals)

        def _leaf_class_idx(u: int) -> int:
            counts = classes[u]
            return int(max(range(n_classes), key=lambda c: counts[c]))

        if is_dag:
            def _build_dag_body(return_proba: bool) -> str:
                lines = [
                    '        let mut node: usize = 0;',
                    '        loop {',
                    '            match node {',
                ]
                for u in range(len(lefts)):
                    if lefts[u] != -1 and thresholds[u] != -2.0:
                        thr = self._format_rust_float(
                            self._floor_float32(float(thresholds[u])),
                            'f32',
                            converter,
                        )
                        lines.append(
                            '                {u} => node = if features[{f}] <= {thr} {{ {l} }} else {{ {r} }},'.format(
                                u=u,
                                f=int(indices[u]),
                                thr=thr,
                                l=int(lefts[u]),
                                r=int(rights[u]),
                            )
                        )
                    else:
                        ret_val = _leaf_proba_expr(u) if return_proba else str(_leaf_class_idx(u))
                        lines.append('                {} => return {},'.format(u, ret_val))
                lines.append('                _ => unreachable!(),')
                lines.append('            }')
                lines.append('        }')
                return '\n'.join(lines)

            proba_body = _build_dag_body(return_proba=True)
            predict_body = _build_dag_body(return_proba=False)
        else:
            def _build_tree_expr(u: int, depth: int, return_proba: bool) -> str:
                ind = '    ' * depth
                if lefts[u] != -1 and thresholds[u] != -2.0:
                    thr = self._format_rust_float(
                        self._floor_float32(float(thresholds[u])),
                        'f32',
                        converter,
                    )
                    l_body = _build_tree_expr(int(lefts[u]), depth + 1, return_proba)
                    r_node = int(rights[u])
                    if lefts[r_node] != -1 and thresholds[r_node] != -2.0:
                        r_branch = _build_tree_expr(r_node, depth, return_proba).lstrip()
                        return (
                            '{ind}if features[{f}] <= {thr} {{\n'
                            '{l_body}\n'
                            '{ind}}} else {r_branch}'
                        ).format(ind=ind, f=int(indices[u]), thr=thr, l_body=l_body, r_branch=r_branch)
                    r_body = _build_tree_expr(r_node, depth + 1, return_proba)
                    return (
                        '{ind}if features[{f}] <= {thr} {{\n'
                        '{l_body}\n'
                        '{ind}}} else {{\n'
                        '{r_body}\n'
                        '{ind}}}'
                    ).format(ind=ind, f=int(indices[u]), thr=thr, l_body=l_body, r_body=r_body)
                ret_val = _leaf_proba_expr(u) if return_proba else str(_leaf_class_idx(u))
                return '{}{}'.format(ind, ret_val)

            proba_body = _build_tree_expr(0, 2, return_proba=True)
            predict_body = _build_tree_expr(0, 2, return_proba=False)

        tpl_class = tpls.get_template('combined.class')
        plas_copy = deepcopy(plas)
        plas_copy.update(dict(
            rust_proba_body=proba_body,
            rust_predict_body=predict_body,
        ))
        return tpl_class.render(**plas_copy)
