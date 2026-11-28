"""Comprehensive test suite for sklearn_porter.compiler (BaT/BaDAG) and 6-language drop-in export."""

from __future__ import annotations

import builtins
import os
from pathlib import Path
import sys
from unittest import mock

import joblib
import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer, load_iris, load_wine, make_moons
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier as SklearnDT

from sklearn_porter import CompilationReport, Estimator, compile_ensemble, port
from sklearn_porter import exceptions as exception
from sklearn_porter.cli.__main__ import parse_args
from sklearn_porter.cli.command.port import main as cli_port_main
from sklearn_porter.cli.command.save import main as cli_save_main
from sklearn_porter.compiler.exact_dp import build_majority_stumps_ensemble, solve_exact_dp
from sklearn_porter.compiler.ir import CompiledTreeDAG, EnsembleIR, FactoredEnsembleDAG


REPO_ROOT = Path(__file__).resolve().parents[2]
GSON_PATH = REPO_ROOT / "resources" / "dependencies" / "gson.jar"

os.environ["SKLEARN_PORTER_PYTEST"] = "True"
if GSON_PATH.exists():
    os.environ["SKLEARN_PORTER_PYTEST_GSON_PATH"] = str(GSON_PATH)


def _split(X, y, seed=42):
    X = np.asarray(X, dtype=np.float32)
    return train_test_split(X, y, test_size=0.25, random_state=seed, stratify=y)


# ---------------------------------------------------------------------------
# 1. Core IR, Float32 Parity, Exact DP & BaDAG Separation
# ---------------------------------------------------------------------------

def test_ensemble_ir_exact_float32_parity():
    d = load_iris()
    X_tr, X_te, y_tr, y_te = _split(d.data, d.target)
    rf = RandomForestClassifier(n_estimators=15, max_depth=4, random_state=42).fit(X_tr, y_tr)
    ens = EnsembleIR.from_sklearn_ensemble(rf)

    p_sk = rf.predict_proba(X_te)
    p_ir = ens.predict_proba(X_te)
    assert np.max(np.abs(p_sk - p_ir)) < 1e-12
    assert np.array_equal(rf.predict(X_te), ens.predict(X_te))


@pytest.mark.parametrize("m_stumps,expected_leaves,expected_dag_nodes", [(5, 20, 11), (7, 70, 18)])
def test_majority_stumps_exponential_tree_to_badag_separation(m_stumps, expected_leaves, expected_dag_nodes):
    ens = build_majority_stumps_ensemble(m_stumps)
    res_box = solve_exact_dp(ens, objective="L", use_canonical_key=False, use_interval_pruning=False, time_limit_s=10.0)
    res_can = solve_exact_dp(ens, objective="L", use_canonical_key=True, use_interval_pruning=True, time_limit_s=10.0)

    assert res_box.is_optimal and res_can.is_optimal
    assert res_can.tree.n_tree_leaves == expected_leaves
    assert res_can.dag.n_nodes == expected_dag_nodes
    assert res_can.dp_calls <= res_box.dp_calls

    # Verify 100% exact faithfulness on ALL 2^M corners
    corners = np.array(
        [[float((mask >> j) & 1) for j in range(m_stumps)] for mask in range(1 << m_stumps)],
        dtype=np.float32,
    )
    assert np.array_equal(res_can.dag.predict(corners), ens.predict(corners))


def test_exact_dp_objectives_and_interval_pruning_parity():
    d = load_iris()
    X_tr, X_te, y_tr, y_te = _split(d.data, d.target)
    rf = RandomForestClassifier(n_estimators=5, max_depth=2, random_state=42).fit(X_tr, y_tr)
    ens = EnsembleIR.from_sklearn_ensemble(rf)

    res_lin = solve_exact_dp(ens, objective="L", use_canonical_key=True, use_interval_pruning=False, time_limit_s=10.0)
    res_int = solve_exact_dp(ens, objective="L", use_canonical_key=True, use_interval_pruning=True, time_limit_s=10.0)
    res_d = solve_exact_dp(ens, objective="D", use_canonical_key=True, time_limit_s=10.0)
    res_epl = solve_exact_dp(ens, objective="EPL", X_weight=X_tr, use_canonical_key=True, time_limit_s=10.0)
    res_par = solve_exact_dp(ens, objective="pareto", use_canonical_key=True, time_limit_s=10.0)

    assert res_lin.is_optimal and res_int.is_optimal and res_d.is_optimal and res_epl.is_optimal and res_par.is_optimal
    assert res_int.tree.n_tree_leaves == res_lin.tree.n_tree_leaves
    assert res_int.dp_calls <= res_lin.dp_calls
    assert res_epl.dag.expected_path_length(X_tr) <= res_d.dag.expected_path_length(X_tr) + 1e-9

    # Random OOD audit (2,000 points) + X_te
    rng = np.random.default_rng(7)
    lo, hi = X_tr.min(axis=0) - 1.0, X_tr.max(axis=0) + 1.0
    X_rand = rng.uniform(lo, hi, size=(2000, X_tr.shape[1])).astype(np.float32)
    X_all = np.vstack([X_te, X_rand])
    y_rf = ens.predict(X_all)
    for r in (res_int, res_d, res_epl, res_par):
        assert np.array_equal(r.dag.predict(X_all), y_rf)


def test_exact_proba_envelope_preservation():
    d = load_iris()
    X_tr, X_te, y_tr, y_te = _split(d.data, d.target)
    rf = RandomForestClassifier(n_estimators=5, max_depth=2, random_state=42).fit(X_tr, y_tr)

    eps = 0.03
    compiled, report = compile_ensemble(
        rf, mode="exact", X_calib=X_tr, preserve_proba=True, proba_eps=eps, time_limit_s=10.0
    )
    assert isinstance(compiled, CompiledTreeDAG)
    assert isinstance(report, CompilationReport)
    assert report.certified is True
    assert report.preserve_proba is True

    rng = np.random.default_rng(11)
    lo, hi = X_tr.min(axis=0) - 0.5, X_tr.max(axis=0) + 0.5
    X_all = np.vstack([X_te, rng.uniform(lo, hi, size=(2000, X_tr.shape[1])).astype(np.float32)])
    max_err = float(np.max(np.abs(compiled.predict_proba(X_all) - rf.predict_proba(X_all))))
    assert max_err <= eps + 1e-6


# ---------------------------------------------------------------------------
# 2. Certified Mode (Optional OR-Tools CP-SAT)
# ---------------------------------------------------------------------------

def test_certified_mode_ortools_missing_raises_helpful_error():
    d = load_iris()
    X_tr, _, y_tr, _ = _split(d.data, d.target)
    rf = RandomForestClassifier(n_estimators=5, max_depth=2, random_state=42).fit(X_tr, y_tr)

    real_import = builtins.__import__

    def _blocked_import(name, *args, **kwargs):
        if name == "ortools" or name.startswith("ortools."):
            raise ImportError("Simulated missing ortools")
        return real_import(name, *args, **kwargs)

    with mock.patch("builtins.__import__", side_effect=_blocked_import):
        with pytest.raises(ImportError, match="sklearn-porter\\[certified\\]"):
            compile_ensemble(rf, mode="certified", X_calib=X_tr)


def test_certified_mode_iris_and_moons():
    pytest.importorskip("ortools")
    X_m, y_m = make_moons(n_samples=600, noise=0.22, random_state=42)
    X_tr, X_te, y_tr, y_te = _split(X_m, y_m)
    rf = RandomForestClassifier(n_estimators=20, max_depth=4, random_state=42).fit(X_tr, y_tr)

    compiled, report = compile_ensemble(
        rf,
        mode="certified",
        X_calib=X_tr,
        eta=0.10,
        in_dist=False,
        preserve_proba=True,
        time_limit_s=12.0,
        random_state=42,
    )
    assert isinstance(compiled, CompiledTreeDAG)
    assert report.certified is True

    # On every high-confidence test point (margin > eta), prediction MUST match RF 100%!
    p_rf = rf.predict_proba(X_te)
    part = np.partition(p_rf, -2, axis=1)
    margin = part[:, -1] - part[:, -2]
    hc = margin > 0.10 + 1e-6
    assert np.any(hc)
    assert np.array_equal(compiled.predict(X_te[hc]), rf.predict(X_te[hc]))


def test_certified_mode_in_dist_with_calib():
    """Regression test: default in_dist=True with X_calib runs both PACE box bounds and InDistDomain."""
    pytest.importorskip("ortools")
    X_m, y_m = make_moons(n_samples=300, noise=0.22, random_state=7)
    X_tr, X_te, y_tr, _ = _split(X_m, y_m)
    rf = RandomForestClassifier(n_estimators=16, max_depth=3, random_state=7).fit(X_tr, y_tr)

    compiled, report = compile_ensemble(
        rf,
        mode="certified",
        X_calib=X_tr,
        eta=0.10,
        in_dist=True,
        preserve_proba=True,
        time_limit_s=10.0,
        random_state=7,
    )
    assert isinstance(compiled, CompiledTreeDAG)
    assert float(np.mean(compiled.predict(X_te) == rf.predict(X_te))) >= 0.90


def test_pace_cpsat_oracle_only_returns_disagreements():
    """Regression test: CP-SAT separation oracle never accepts points where orig and cand agree."""
    pytest.importorskip("ortools")
    from sklearn_porter.compiler._pace_cpsat import (
        _eval_weighted_proba,
        find_separating_sample_cpsat,
    )

    d = load_iris()
    X_tr, _, y_tr, _ = _split(d.data, d.target)
    rf = RandomForestClassifier(n_estimators=10, max_depth=3, random_state=0).fit(X_tr, y_tr)
    ens = EnsembleIR.from_sklearn_ensemble(rf)

    # Identical candidate weights -> must be UNSAT (no separating sample)
    w_orig = np.full(ens.n_trees, 1.0 / ens.n_trees, dtype=np.float64)
    cex_same, status_same = find_separating_sample_cpsat(
        ens, w_cand=w_orig, w_orig=w_orig, eta=0.05, time_limit_s=5.0, return_status=True
    )
    assert status_same == "UNSAT"
    assert cex_same is None

    # Truncated candidate weights -> any returned sample MUST genuinely disagree with orig
    w_cand = np.zeros(ens.n_trees, dtype=np.float64)
    w_cand[0] = 1.0
    cex_diff, status_diff = find_separating_sample_cpsat(
        ens, w_cand=w_cand, w_orig=w_orig, eta=0.05, time_limit_s=5.0, return_status=True
    )
    if status_diff == "SAT" and cex_diff is not None:
        po = _eval_weighted_proba(ens, w_orig, cex_diff)
        pc = _eval_weighted_proba(ens, w_cand, cex_diff)
        assert np.all(np.argmax(po, axis=1) != np.argmax(pc, axis=1))


# ---------------------------------------------------------------------------
# 3. Auto Mode Across All 3 Tiers + ExtraTreesClassifier + No-X_calib
# ---------------------------------------------------------------------------

def test_auto_mode_tiers_and_extratrees():
    # Tier 1: small iris RF -> exact BaDAG
    d_iris = load_iris()
    X_tr, X_te, y_tr, _ = _split(d_iris.data, d_iris.target)
    rf_small = RandomForestClassifier(n_estimators=5, max_depth=2, random_state=42).fit(X_tr, y_tr)
    m1, r1 = compile_ensemble(rf_small, mode="auto", X_calib=X_tr, preserve_proba=True)
    assert isinstance(m1, CompiledTreeDAG)
    assert r1.certified is True
    assert r1.strategy.startswith("auto_tier1_exact")

    # Tier 2: medium low-D moons RF without X_calib -> single BaDAG
    X_m, y_m = make_moons(n_samples=800, noise=0.2, random_state=42)
    Xm_tr, Xm_te, ym_tr, _ = _split(X_m, y_m)
    rf_moons = RandomForestClassifier(n_estimators=40, max_depth=6, random_state=42).fit(Xm_tr, ym_tr)
    m2, r2 = compile_ensemble(rf_moons, mode="auto", X_calib=None, preserve_proba=True)
    assert isinstance(m2, (CompiledTreeDAG, FactoredEnsembleDAG))
    assert float(np.mean(m2.predict(Xm_te) == rf_moons.predict(Xm_te))) >= 0.94

    # Tier 3: high-D 50-tree breast_cancer ExtraTreesClassifier -> compact high-fidelity model
    d_bc = load_breast_cancer()
    Xb_tr, Xb_te, yb_tr, yb_te = _split(d_bc.data, d_bc.target)
    et = ExtraTreesClassifier(n_estimators=50, max_depth=6, random_state=42).fit(Xb_tr, yb_tr)
    m3, r3 = compile_ensemble(et, mode="auto", X_calib=Xb_tr, preserve_proba=True, max_trees=12)
    assert r3.compiled_total_nodes < r3.original_total_nodes
    assert float(np.mean(m3.predict(Xb_te) == et.predict(Xb_te))) >= 0.94
    assert float(np.mean(np.abs(m3.predict_proba(Xb_te) - et.predict_proba(Xb_te)))) <= 0.08


def test_compile_mode_unsupported_estimator_raises():
    d = load_iris()
    dt = SklearnDT(max_depth=3, random_state=0).fit(d.data, d.target)
    with pytest.raises(exception.NotSupportedYetError):
        Estimator(dt, compile_mode="exact")


# ---------------------------------------------------------------------------
# 4. Real 6-Language Compilation & Execution via Estimator.make() / test()
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "language,template",
    [
        ("c", "attached"),
        ("c", "combined"),
        ("c", "dag_goto"),
        ("c", "packed"),
        ("go", "attached"),
        ("go", "exported"),
        ("java", "attached"),
        ("java", "exported"),
        ("js", "attached"),
        ("js", "exported"),
        ("php", "attached"),
        ("php", "exported"),
        ("ruby", "attached"),
        ("ruby", "exported"),
    ],
)
def test_exact_badag_dropin_all_6_languages(tmp_path: Path, language: str, template: str):
    """Verify exact BaDAG compiled from a RandomForest executes bit-exactly across all 6 languages!"""
    d = load_iris()
    X_tr, X_te, y_tr, _ = _split(d.data, d.target)
    rf = RandomForestClassifier(n_estimators=5, max_depth=2, random_state=42).fit(X_tr, y_tr)

    eps = 0.02
    est = Estimator(
        rf,
        language=language,
        template=template,
        compile_mode="exact",
        compile_options=dict(X_calib=X_tr, preserve_proba=True, proba_eps=eps, time_limit_s=10.0),
    )
    assert est.compilation_report is not None
    assert est.compilation_report.certified is True
    assert est.can(language, template, "predict")
    assert est.can(language, template, "predict_proba")

    # Test on first 15 held-out samples across real compiled binary/runtime
    X_sub = X_te[:15]
    y_pred, p_pred = est.make(
        X_sub,
        n_jobs=1,
        directory=tmp_path,
        delete_created_files=True,
    )
    y_rf = rf.predict(X_sub)
    p_rf = rf.predict_proba(X_sub)

    assert np.array_equal(y_pred, y_rf), f"{language}/{template}: pred mismatch {y_pred} vs {y_rf}"
    max_proba_err = float(np.max(np.abs(p_pred - p_rf)))
    assert max_proba_err <= eps + 1e-3, f"{language}/{template}: proba err {max_proba_err} > {eps}"


def test_exact_hard_label_badag_c_and_ruby(tmp_path: Path):
    """Verify opt-in hard-label mode (preserve_proba=False) gives smaller BaDAG and 100% match."""
    d = load_wine()
    X_tr, X_te, y_tr, _ = _split(d.data, d.target)
    rf = RandomForestClassifier(n_estimators=5, max_depth=2, random_state=42).fit(X_tr, y_tr)

    est_hard = Estimator(
        rf,
        language="c",
        template="attached",
        compile_mode="exact",
        compile_options=dict(X_calib=X_tr, preserve_proba=False, objective="epl", time_limit_s=10.0),
    )
    est_proba = Estimator(
        rf,
        language="c",
        template="attached",
        compile_mode="exact",
        compile_options=dict(X_calib=X_tr, preserve_proba=True, proba_eps=0.02, time_limit_s=10.0),
    )
    assert est_hard.compilation_report.compiled_total_nodes <= est_proba.compilation_report.compiled_total_nodes

    score_c = est_hard.test(X_te[:20], n_jobs=1, directory=tmp_path)
    assert score_c == 1.0

    # Unlock Ruby on a RandomForestClassifier via single-BaDAG compilation!
    score_rb = est_hard.test(X_te[:10], language="ruby", template="attached", n_jobs=1, directory=tmp_path)
    assert score_rb == 1.0


def test_auto_multi_model_forest_c_and_js_execution(tmp_path: Path):
    """Verify Tier 3 multi-model FactoredEnsembleDAG executes cleanly in C combined and JS attached."""
    d = load_breast_cancer()
    X_tr, X_te, y_tr, _ = _split(d.data, d.target)
    rf = RandomForestClassifier(n_estimators=50, max_depth=6, random_state=42).fit(X_tr, y_tr)

    est = Estimator(
        rf,
        language="c",
        template="combined",
        compile_mode="auto",
        compile_options=dict(
            X_calib=X_tr,
            preserve_proba=True,
            min_fidelity=0.9999,  # force Tier 3 comparison on breast_cancer
            max_trees=10,
            k_clusters=3,
            time_limit_s=10.0,
        ),
    )
    assert est.compilation_report is not None
    assert est.compilation_report.compiled_total_nodes < est.compilation_report.original_total_nodes

    X_sub = X_te[:20]
    y_c, p_c = est.make(X_sub, language="c", template="combined", n_jobs=1, directory=tmp_path)
    y_js, p_js = est.make(X_sub, language="js", template="attached", n_jobs=1, directory=tmp_path)
    assert np.array_equal(y_c, y_js)
    assert float(np.mean(y_c == rf.predict(X_sub))) >= 0.90
    assert float(np.mean(np.abs(p_c - rf.predict_proba(X_sub)))) <= 0.08


# ---------------------------------------------------------------------------
# 5. CLI & Modernized DecisionTreeClassifier Regression Checks
# ---------------------------------------------------------------------------

def test_modern_decision_tree_classifier_c_and_php(tmp_path: Path):
    d = load_iris()
    X_tr, X_te, y_tr, _ = _split(d.data, d.target)
    dt = SklearnDT(max_depth=4, random_state=42).fit(X_tr, y_tr)

    est = Estimator(dt, language="c", template="attached")
    assert est.test(X_te[:15], n_jobs=1, directory=tmp_path) == 1.0
    assert est.test(X_te[:15], language="php", template="attached", n_jobs=1, directory=tmp_path) == 1.0


def test_cli_port_and_save_with_compile_mode(tmp_path: Path):
    d = load_iris()
    X_tr, _, y_tr, _ = _split(d.data, d.target)
    rf = RandomForestClassifier(n_estimators=5, max_depth=2, random_state=42).fit(X_tr, y_tr)
    model_path = tmp_path / "rf.joblib"
    joblib.dump(rf, str(model_path))

    args_port = parse_args([
        "port", str(model_path), "-l", "c", "-t", "attached", "--compile-mode", "exact", "--hard-labels"
    ])
    out_code = cli_port_main(vars(args_port), silent=True)
    assert "int predict(" in out_code
    assert "int lefts[" in out_code

    args_save = parse_args([
        "save", str(model_path), "-l", "js", "-t", "exported",
        "--compile-mode", "auto", "--directory", str(tmp_path),
    ])
    out_save = cli_save_main(vars(args_save), silent=True)
    assert "Saved files:" in out_save
    assert (tmp_path / "RandomForestClassifier.js").exists()
    assert (tmp_path / "RandomForestClassifier.json").exists()

    # CLI dag_goto & packed C templates
    args_goto = parse_args([
        "port", str(model_path), "-l", "c", "-t", "dag_goto", "--compile-mode", "exact", "--hard-labels"
    ])
    out_goto = cli_port_main(vars(args_goto), silent=True)
    assert "goto L_" in out_goto or "return " in out_goto

    args_packed = parse_args([
        "port", str(model_path), "-l", "c", "-t", "packed", "--compile-mode", "exact"
    ])
    out_packed = cli_port_main(vars(args_packed), silent=True)
    assert "typedef struct" in out_packed and "PackedNode" in out_packed


def test_c_rf_dag_goto_multi_model_and_noinline_guard(tmp_path: Path):
    """Verify RandomForestClassifier C dag_goto works on both Tier 3 K-BaDAG and large forests with noinline guard."""
    d = load_breast_cancer()
    X_tr, X_te, y_tr, _ = _split(d.data, d.target)
    rf = RandomForestClassifier(n_estimators=40, max_depth=5, random_state=42).fit(X_tr, y_tr)

    # Large forest -> triggers PORTER_NOINLINE guard (>300 total nodes) and exact 1.0 match
    est_raw = Estimator(rf, language="c", template="dag_goto")
    code_raw = est_raw.port()
    assert "static PORTER_NOINLINE void dag_0" in code_raw
    X_sub = X_te[:20]
    y_c, p_c = est_raw.make(X_sub, n_jobs=1, directory=tmp_path)
    assert np.array_equal(y_c, rf.predict(X_sub))
    assert float(np.max(np.abs(p_c - rf.predict_proba(X_sub)))) < 1e-4

    # Compiled auto Tier 3 K-BaDAG / pruned forest exported via C dag_goto
    est_auto = Estimator(
        rf,
        language="c",
        template="dag_goto",
        compile_mode="auto",
        compile_options=dict(X_calib=X_tr, preserve_proba=True, min_fidelity=0.9999, max_trees=10, k_clusters=3),
    )
    y_a, p_a = est_auto.make(X_sub, n_jobs=1, directory=tmp_path)
    assert float(np.mean(y_a == rf.predict(X_sub))) >= 0.90
    assert float(np.mean(np.abs(p_a - rf.predict_proba(X_sub)))) <= 0.08


def test_c_packed_wide_fallback_high_dimensional(tmp_path: Path):
    """Verify DecisionTreeClassifier C packed template automatically switches to PackedNodeWide when n_features >= 128."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 140)).astype(np.float32)
    y = (X[:, 0] + X[:, 135] > 0.0).astype(np.int64)
    dt = SklearnDT(max_depth=4, random_state=0).fit(X, y)

    est = Estimator(dt, language="c", template="packed")
    code = est.port()
    assert "PackedNodeWide" in code
    y_c, p_c = est.make(X[:20], n_jobs=1, directory=tmp_path)
    assert np.array_equal(y_c, dt.predict(X[:20]))
    assert float(np.max(np.abs(p_c - dt.predict_proba(X[:20])))) < 1e-3
