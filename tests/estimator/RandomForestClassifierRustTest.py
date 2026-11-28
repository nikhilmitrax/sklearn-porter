import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from joblib import dump
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, make_classification
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

from sklearn_porter import Estimator
from sklearn_porter import enums as enum
from sklearn_porter.cli.command.port import main as port_main
from sklearn_porter.cli.command.save import main as save_main
from sklearn_porter.cli.command.show import main as show_main


TEMPLATES = ['attached', 'combined', 'exported']


def _compile_rust_strict(src_path: Path, bin_path: Path) -> None:
    """Compile Rust source with -D warnings to verify zero compiler warnings."""
    res = subprocess.run(
        ['rustc', '-D', 'warnings', '-C', 'opt-level=3', str(src_path), '-o', str(bin_path)],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, (
        f'rustc failed or emitted warnings:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}'
    )


@pytest.mark.parametrize('template', TEMPLATES)
@pytest.mark.parametrize('clf_cls', [RandomForestClassifier, ExtraTreesClassifier])
@pytest.mark.parametrize('max_depth', [2, None])
def test_rust_predict_and_proba_exactness(tmp_path: Path, template: str, clf_cls, max_depth):
    """Verify Rust predict and predict_proba match scikit-learn to machine precision."""
    dataset = load_breast_cancer()
    x, y = dataset.data, dataset.target
    clf = clf_cls(n_estimators=25, max_depth=max_depth, random_state=7).fit(x, y)

    # Include training points (which often sit near split thresholds) and random samples:
    rng = np.random.RandomState(0)
    rand_x = rng.uniform(x.min(axis=0), x.max(axis=0), size=(15, x.shape[1]))
    test_x = np.vstack((x[:15], rand_x))

    est = Estimator(clf, language='rust', template=template)
    y_pred, y_proba = est.make(
        test_x, directory=tmp_path, n_jobs=False, delete_created_files=True
    )

    y_true = clf.predict(test_x)
    proba_true = clf.predict_proba(test_x)

    assert np.array_equal(y_pred, y_true)
    assert np.allclose(y_proba, proba_true, atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize('template', TEMPLATES)
@pytest.mark.parametrize('max_depth', [2, None])
@pytest.mark.parametrize('to_json', [True, False])
def test_rust_compiles_with_zero_warnings(tmp_path: Path, template: str, max_depth, to_json: bool):
    """Ensure generated Rust code compiles cleanly under `rustc -D warnings`."""
    iris = load_iris()
    clf = RandomForestClassifier(
        n_estimators=10, max_depth=max_depth, random_state=3
    ).fit(iris.data, iris.target)

    est = Estimator(clf, language='rust', template=template)
    saved = est.save(directory=tmp_path, to_json=to_json)
    src_path = Path(saved[0] if isinstance(saved, tuple) else saved)
    bin_path = tmp_path / 'bin_strict'
    _compile_rust_strict(src_path, bin_path)

    args = [str(bin_path)]
    if isinstance(saved, tuple):
        args.append(str(saved[1]))
    args.extend(str(v) for v in iris.data[0])

    out = subprocess.check_output(args, text=True).strip()
    if not to_json:
        # Note: SKLEARN_PORTER_PYTEST env may force JSON when set by other tests
        assert out != ''


@pytest.mark.parametrize('template', TEMPLATES)
def test_rust_exact_threshold_boundaries(tmp_path: Path, template: str):
    """Test samples right on split thresholds and +/-1 float32 ULP boundaries."""
    cancer = load_breast_cancer()
    x, y = cancer.data, cancer.target
    clf = RandomForestClassifier(n_estimators=20, max_depth=8, random_state=11).fit(x, y)

    # Craft adversarial samples directly around actual tree split thresholds:
    probe_rows = []
    base = x[0].copy()
    for tree_est in clf.estimators_[:5]:
        tree = tree_est.tree_
        for node_idx in range(min(15, tree.node_count)):
            feat = tree.feature[node_idx]
            thr = tree.threshold[node_idx]
            if feat < 0 or thr == -2.0:
                continue
            f32_thr = np.float32(thr)
            for val in (
                float(np.nextafter(f32_thr, np.float32(-np.inf))),
                float(f32_thr),
                float(thr),
                float(np.nextafter(f32_thr, np.float32(np.inf))),
            ):
                row = base.copy()
                row[feat] = val
                probe_rows.append(row)
                if len(probe_rows) >= 40:
                    break
            if len(probe_rows) >= 40:
                break
        if len(probe_rows) >= 40:
            break

    test_x = np.array(probe_rows, dtype=np.float64)
    est = Estimator(clf, language='rust', template=template)
    y_pred, y_proba = est.make(
        test_x, directory=tmp_path, n_jobs=False, delete_created_files=True
    )

    assert np.array_equal(y_pred, clf.predict(test_x))
    assert np.allclose(y_proba, clf.predict_proba(test_x), atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize('template', TEMPLATES)
def test_rust_single_node_and_negative_extreme_features(tmp_path: Path, template: str):
    """Test single-node (root-leaf) trees and negative/zero/extreme feature values."""
    # Dataset with a tiny class distribution where some bootstrap trees may be stumps/roots
    x = np.array([
        [-1e6, 0.0, -1e-6, 1e6],
        [-1e6, 0.0, -1e-6, 1e6],
        [1e6, -0.0, 1e-6, -1e6],
        [1e6, 1.0, 1e-6, -1e6],
        [0.0, -5.5, 0.0, 0.0],
        [0.0, -5.5, 0.0, 0.0],
    ])
    y = np.array([0, 0, 1, 1, 0, 0])

    clf = RandomForestClassifier(
        n_estimators=12, max_depth=1, random_state=0
    ).fit(x, y)

    est = Estimator(clf, language='rust', template=template)
    y_pred, y_proba = est.make(
        x, directory=tmp_path, n_jobs=False, delete_created_files=True
    )
    assert np.array_equal(y_pred, clf.predict(x))
    assert np.allclose(y_proba, clf.predict_proba(x), atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize('template', TEMPLATES)
def test_rust_high_classes_and_high_features(tmp_path: Path, template: str):
    """Test >64 classes and >256 features to exercise dynamic buffer paths in exported."""
    x, y = make_classification(
        n_samples=350,
        n_features=280,
        n_informative=80,
        n_redundant=20,
        n_classes=70,
        n_clusters_per_class=1,
        random_state=42,
    )
    clf = RandomForestClassifier(
        n_estimators=8, max_depth=6, random_state=42
    ).fit(x, y)

    test_x = x[:10]
    est = Estimator(clf, language='rust', template=template)
    y_pred, y_proba = est.make(
        test_x, directory=tmp_path, n_jobs=False, delete_created_files=True
    )
    assert np.array_equal(y_pred, clf.predict(test_x))
    assert np.allclose(y_proba, clf.predict_proba(test_x), atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize('template', TEMPLATES)
@pytest.mark.parametrize('class_name', ['MyForest', 'my_snake_forest'])
def test_rust_custom_class_name_and_converter(tmp_path: Path, template: str, class_name: str):
    """Test custom class_name and custom float converter."""
    iris = load_iris()
    clf = RandomForestClassifier(n_estimators=5, max_depth=3, random_state=1).fit(
        iris.data, iris.target
    )
    est = Estimator(
        clf,
        language='rust',
        template=template,
        class_name=class_name,
        converter=lambda v: '{:.6f}'.format(v),
    )
    score = est.test(
        iris.data[:15], directory=tmp_path, n_jobs=False, delete_created_files=True
    )
    assert score == 1.0


@pytest.mark.parametrize('template', TEMPLATES)
def test_rust_file_handling(tmp_path: Path, template: str):
    """Verify delete_created_files=True/False cleans up or retains expected Rust files."""
    iris = load_iris()
    clf = RandomForestClassifier(n_estimators=4, max_depth=3, random_state=0).fit(
        iris.data, iris.target
    )
    est = Estimator(clf, language='rust', template=template)

    dir_del = tmp_path / 'del'
    dir_del.mkdir()
    est.make(iris.data[:2], directory=dir_del, n_jobs=False, delete_created_files=True)
    assert os.listdir(str(dir_del)) == []

    dir_keep = tmp_path / 'keep'
    dir_keep.mkdir()
    est.make(iris.data[:2], directory=dir_keep, n_jobs=False, delete_created_files=False)
    expected_count = 3 if template == 'exported' else 2  # .rs, binary (+ .json for exported)
    assert len(os.listdir(str(dir_keep))) == expected_count


@pytest.mark.parametrize('template', TEMPLATES)
def test_rust_library_api_and_exported_validation(tmp_path: Path, template: str):
    """Test direct Rust library methods (predict, predict_proba, f32 variants, error handling)."""
    digits = load_digits()
    clf = RandomForestClassifier(n_estimators=15, max_depth=10, random_state=5).fit(
        digits.data, digits.target
    )
    est = Estimator(clf, language='rust', template=template)
    ported = est.port(to_json=True)
    if isinstance(ported, tuple):
        rs_code, json_data = ported
        json_path = tmp_path / 'model.json'
        json_path.write_text(json_data, encoding='utf-8')
    else:
        rs_code = ported
        json_path = None

    rs_lib = rs_code[:rs_code.index('fn main()')]
    sample = digits.data[0]
    expected_pred = int(clf.predict(sample.reshape(1, -1))[0])
    expected_proba = clf.predict_proba(sample.reshape(1, -1))[0]

    feat_f64 = ', '.join(repr(float(v)) for v in sample)
    feat_f32 = ', '.join(f'{float(np.float32(v))}_f32' for v in sample)
    exp_proba_str = ', '.join(repr(float(v)) for v in expected_proba)

    if template == 'exported':
        harness = rs_lib + f"""
fn main() {{
    let clf = RandomForestClassifier::from_json_file("{json_path}").expect("load model");
    let x64: [f64; 64] = [{feat_f64}];
    let x32: [f32; 64] = [{feat_f32}];
    let exp_proba: [f64; 10] = [{exp_proba_str}];

    assert_eq!(clf.predict(&x64), {expected_pred});
    assert_eq!(clf.predict_f32(&x32), {expected_pred});

    let p64 = clf.predict_proba(&x64);
    let p32 = clf.predict_proba_f32(&x32);
    let mut pout = [0.0_f64; 10];
    clf.predict_proba_into(&x64, &mut pout);
    for i in 0..10 {{
        assert!((p64[i] - exp_proba[i]).abs() < 1e-12);
        assert!((p32[i] - exp_proba[i]).abs() < 1e-12);
        assert!((pout[i] - exp_proba[i]).abs() < 1e-12);
    }}

    // Malformed / cyclic / out-of-bounds JSON must return Err cleanly:
    assert!(RandomForestClassifier::from_json_str("not json").is_err());
    assert!(RandomForestClassifier::from_json_str("[]").is_err());
    assert!(RandomForestClassifier::from_json_str(
        r#"[{{"lefts":[0],"rights":[0],"thresholds":[0.5],"indices":[0],"classes":[[1,0]]}}]"#
    ).is_err());
    assert!(RandomForestClassifier::from_json_str(
        r#"[{{"lefts":[99],"rights":[1],"thresholds":[0.5],"indices":[0],"classes":[[1,0]]}}]"#
    ).is_err());
}}
"""
    else:
        harness = rs_lib + f"""
fn main() {{
    let clf = RandomForestClassifier;
    let x64: [f64; 64] = [{feat_f64}];
    let x32: [f32; 64] = [{feat_f32}];
    let exp_proba: [f64; 10] = [{exp_proba_str}];

    assert_eq!(clf.predict(&x64), {expected_pred});
    assert_eq!(clf.predict_f32(&x32), {expected_pred});
    assert_eq!(clf.predict_f32_array(&x32), {expected_pred});

    let p64 = clf.predict_proba(&x64);
    let p32 = clf.predict_proba_f32(&x32);
    let parr = clf.predict_proba_f32_array(&x32);
    for i in 0..10 {{
        assert!((p64[i] - exp_proba[i]).abs() < 1e-12);
        assert!((p32[i] - exp_proba[i]).abs() < 1e-12);
        assert!((parr[i] - exp_proba[i]).abs() < 1e-12);
    }}
}}
"""
    src_path = tmp_path / f'lib_test_{template}.rs'
    bin_path = tmp_path / f'lib_test_{template}'
    src_path.write_text(harness, encoding='utf-8')
    _compile_rust_strict(src_path, bin_path)
    subprocess.run([str(bin_path)], check=True)


def test_rust_cli_subcommands(tmp_path: Path):
    """Test CLI show/port/save subcommands with --language rust."""
    out = show_main(dict(language='rust'), silent=True)
    assert 'Rust' in out
    assert 'RandomForestClassifier' in out
    assert 'ExtraTreesClassifier' in out

    iris = load_iris()
    clf = RandomForestClassifier(n_estimators=5, max_depth=3, random_state=0).fit(
        iris.data, iris.target
    )
    model_path = tmp_path / 'rf.joblib'
    dump(clf, str(model_path), compress=0)

    for tpl in TEMPLATES:
        ported = port_main(
            dict(
                model=str(model_path),
                language='rust',
                template=tpl,
                skip_warnings=True,
            ),
            silent=True,
        )
        code = ported[0] if isinstance(ported, tuple) else ported
        assert 'rustc -C opt-level=3' in code
        assert 'pub struct RandomForestClassifier' in code

        save_dir = tmp_path / f'save_{tpl}'
        save_dir.mkdir()
        saved_out = save_main(
            dict(
                model=str(model_path),
                language='rust',
                template=tpl,
                directory=str(save_dir),
                skip_warnings=True,
            ),
            silent=True,
        )
        assert 'Saved files:' in saved_out
        assert (save_dir / 'RandomForestClassifier.rs').exists()
        if tpl == 'exported':
            assert (save_dir / 'RandomForestClassifier.json').exists()

    # Verify CLI --optimization flag for exact modes:
    for opt in ('exact', 'quickscorer', 'eytzinger', 'standard'):
        if opt in ('quickscorer', 'eytzinger'):
            # Fit a pure forest so explicit quickscorer/eytzinger are eligible
            clf_pure = RandomForestClassifier(n_estimators=6, random_state=0).fit(
                iris.data, iris.target
            )
            pure_path = tmp_path / f'rf_pure_{opt}.joblib'
            dump(clf_pure, str(pure_path), compress=0)
            mpath = pure_path
        else:
            mpath = model_path
        ported_opt = port_main(
            dict(
                model=str(mpath),
                language='rust',
                template='attached',
                optimization=opt,
                skip_warnings=True,
            ),
            silent=True,
        )
        assert 'pub struct RandomForestClassifier' in ported_opt
        save_opt_dir = tmp_path / f'save_opt_{opt}'
        save_opt_dir.mkdir()
        save_main(
            dict(
                model=str(mpath),
                language='rust',
                template='attached',
                optimization=opt,
                directory=str(save_opt_dir),
                skip_warnings=True,
            ),
            silent=True,
        )
        assert (save_opt_dir / 'RandomForestClassifier.rs').exists()


def _run_batch_and_strict_compile(
    src_code: str,
    test_x: np.ndarray,
    tmp_path: Path,
    tag: str,
    class_name: str = 'RandomForestClassifier',
    extra_rustc_flags=None,
):
    """Compile generated Rust code with `-D warnings` and evaluate predict/proba/batch on test_x."""
    rs_lib = src_code[:src_code.index('fn main()')]
    n_samples, n_features = test_x.shape

    flat_f32 = ', '.join(
        f'{float(np.float32(v))}_f32' for row in test_x for v in row
    )
    harness = rs_lib + f"""
fn main() {{
    let clf = {class_name};
    let data: [f32; {n_samples * n_features}] = [{flat_f32}];
    let batch_preds = clf.predict_batch_f32(&data);
    assert_eq!(batch_preds.len(), {n_samples});
    for i in 0..{n_samples} {{
        let row = &data[i * {n_features}..(i + 1) * {n_features}];
        let p = clf.predict_f32(row);
        assert_eq!(p, batch_preds[i]);
        let probs = clf.predict_proba_f32(row);
        print!("{{}}", p);
        for &pr in &probs {{
            print!(" {{:.15}}", pr);
        }}
        println!();
    }}
}}
"""
    src_path = tmp_path / f'{tag}.rs'
    bin_path = tmp_path / f'{tag}_bin'
    src_path.write_text(harness, encoding='utf-8')
    cmd = ['rustc', '-D', 'warnings', '-C', 'opt-level=3']
    if extra_rustc_flags:
        cmd.extend(extra_rustc_flags)
    cmd.extend([str(src_path), '-o', str(bin_path)])
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, (
        f'rustc failed for {tag}:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}'
    )
    out = subprocess.check_output([str(bin_path)], text=True).strip().splitlines()
    assert len(out) == n_samples
    preds = []
    probas = []
    for line in out:
        parts = line.split()
        preds.append(int(parts[0]))
        probas.append([float(v) for v in parts[1:]])
    return np.array(preds, dtype=np.int64), np.array(probas, dtype=np.float64)


@pytest.mark.parametrize('optimization', ['exact', 'quickscorer', 'eytzinger', 'standard'])
def test_rust_exact_optimizations_all_lane_widths(tmp_path: Path, optimization: str):
    """Verify 100% lossless exactness across u16 (iris), u32 (cancer), and u64 (33..64 leaves) QuickScorer + Eytzinger."""
    from sklearn.datasets import load_wine

    # 1) u16 lane width (iris, 3 classes, <=16 leaves, pure)
    iris = load_iris()
    clf_iris = RandomForestClassifier(n_estimators=20, random_state=42).fit(
        iris.data, iris.target
    )
    # 2) u32 lane width (breast_cancer, 2 classes, 17..32 leaves, pure)
    cancer = load_breast_cancer()
    clf_cancer = RandomForestClassifier(n_estimators=20, random_state=42).fit(
        cancer.data, cancer.target
    )
    max_leaves_bc = max(
        int(np.sum(e.tree_.threshold == -2.0)) for e in clf_cancer.estimators_
    )
    assert 17 <= max_leaves_bc <= 32

    # 3) u64 lane width (synthetic 4-class, 33..64 pure leaves, hits exact bit-63 boundary!)
    # Explicitly exercises pure SSE2 64-bit equality emulation AND AVX2 path.
    x_syn, y_syn = make_classification(
        n_samples=400,
        n_features=10,
        n_informative=8,
        n_redundant=2,
        n_classes=4,
        n_clusters_per_class=1,
        random_state=7,
    )
    clf_u64 = RandomForestClassifier(n_estimators=16, random_state=7).fit(x_syn, y_syn)
    max_leaves_u64 = max(
        int(np.sum(e.tree_.threshold == -2.0)) for e in clf_u64.estimators_
    )
    assert 33 <= max_leaves_u64 <= 64

    # 4) wine (3 classes, pure)
    wine = load_wine()
    clf_wine = RandomForestClassifier(n_estimators=20, random_state=42).fit(
        wine.data, wine.target
    )

    cases = [
        ('iris', clf_iris, iris.data[:30]),
        ('cancer', clf_cancer, cancer.data[:30]),
        ('u64_4cls', clf_u64, x_syn[:30]),
        ('wine', clf_wine, wine.data[:30]),
    ]

    for name, clf, test_x in cases:
        est = Estimator(
            clf, language='rust', template='attached', optimization=optimization
        )
        code_json = est.port(to_json=True)
        code_text = est.port(to_json=False)
        # Verify both JSON and plain text CLI mains compile with -D warnings:
        for suffix, code in (('json', code_json), ('text', code_text)):
            src = tmp_path / f'{optimization}_{name}_{suffix}.rs'
            binp = tmp_path / f'{optimization}_{name}_{suffix}'
            src.write_text(code, encoding='utf-8')
            _compile_rust_strict(src, binp)

        # Verify exact predictions, probabilities, and predict_batch_f32 (baseline SSE2):
        preds, probas = _run_batch_and_strict_compile(
            code_json, test_x, tmp_path, f'{optimization}_{name}_sse2'
        )
        assert np.array_equal(preds, clf.predict(test_x)), f'{optimization} {name} predict mismatch'
        assert np.allclose(probas, clf.predict_proba(test_x), atol=1e-12, rtol=1e-12), (
            f'{optimization} {name} proba mismatch'
        )

        # Also test AVX2 codegen path explicitly for quickscorer on u64_4cls and iris:
        if optimization == 'quickscorer' and name in ('iris', 'u64_4cls'):
            preds_avx, probas_avx = _run_batch_and_strict_compile(
                code_json,
                test_x,
                tmp_path,
                f'{optimization}_{name}_avx2',
                extra_rustc_flags=['-C', 'target-feature=+avx2'],
            )
            assert np.array_equal(preds_avx, clf.predict(test_x))
            assert np.allclose(probas_avx, clf.predict_proba(test_x), atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize('clf_cls', [RandomForestClassifier, ExtraTreesClassifier])
@pytest.mark.parametrize('optimization', ['exact', 'eytzinger', 'standard'])
def test_rust_exact_digits_multiclass(tmp_path: Path, clf_cls, optimization: str):
    """Verify exact modes on 64D 10-class digits (where QuickScorer is ineligible -> Eytzinger)."""
    digits = load_digits()
    clf = clf_cls(n_estimators=25, random_state=42).fit(digits.data, digits.target)
    est = Estimator(clf, language='rust', template='attached', optimization=optimization)
    code = est.port(to_json=True)
    if optimization in ('exact', 'eytzinger'):
        assert 'Hot-Root Eytzinger' in code

    test_x = digits.data[:40]
    preds, probas = _run_batch_and_strict_compile(
        code,
        test_x,
        tmp_path,
        f'digits_{clf_cls.__name__}_{optimization}',
        class_name=clf_cls.__name__,
    )
    assert np.array_equal(preds, clf.predict(test_x))
    assert np.allclose(probas, clf.predict_proba(test_x), atol=1e-12, rtol=1e-12)


def test_rust_exact_impure_fallback_and_ineligible_errors(tmp_path: Path):
    """Impure forests fall back cleanly under `exact` and raise ValueError under explicit `quickscorer`/`eytzinger`."""
    cancer = load_breast_cancer()
    clf_impure = RandomForestClassifier(
        n_estimators=10, max_depth=2, random_state=0
    ).fit(cancer.data, cancer.target)

    # `exact` gracefully falls back to standard attached (100% lossless)
    est_exact = Estimator(
        clf_impure, language='rust', template='attached', optimization='exact'
    )
    preds, probas = _run_batch_and_strict_compile(
        est_exact.port(to_json=True), cancer.data[:20], tmp_path, 'impure_exact'
    )
    assert np.array_equal(preds, clf_impure.predict(cancer.data[:20]))
    assert np.allclose(probas, clf_impure.predict_proba(cancer.data[:20]), atol=1e-12)

    # Explicit quickscorer/eytzinger report clear eligibility error
    with pytest.raises(ValueError, match='quickscorer'):
        Estimator(
            clf_impure, language='rust', template='attached', optimization='quickscorer'
        ).port()
    with pytest.raises(ValueError, match='eytzinger'):
        Estimator(
            clf_impure, language='rust', template='attached', optimization='eytzinger'
        ).port()

    # 10-class pure forest is ineligible for quickscorer (2 <= n_classes <= 4)
    digits = load_digits()
    clf_digits = RandomForestClassifier(n_estimators=5, random_state=0).fit(
        digits.data, digits.target
    )
    with pytest.raises(ValueError, match='quickscorer'):
        Estimator(
            clf_digits, language='rust', template='attached', optimization='quickscorer'
        ).port()


APPROX_MODES = [
    'early_exit',
    'prune',
    'distill_auto',
    'distill_tree',
    'distill_oblivious',
    'distill_mlp',
]


@pytest.mark.parametrize('optimization', APPROX_MODES)
def test_rust_approximate_and_distilled_breast_cancer(tmp_path: Path, optimization: str):
    """Verify all approximate/distilled Rust modes on held-out breast_cancer split."""
    from sklearn.model_selection import train_test_split

    cancer = load_breast_cancer()
    X_tr, X_te, y_tr, _ = train_test_split(
        cancer.data, cancer.target, test_size=0.3, stratify=cancer.target, random_state=42
    )
    clf = RandomForestClassifier(n_estimators=40, random_state=42).fit(X_tr, y_tr)

    est = Estimator(
        clf,
        language='rust',
        template='attached',
        optimization=optimization,
        calibration_data=X_tr,
        target_fidelity=0.97 if optimization != 'early_exit' else 0.99,
    )
    code_json = est.port(to_json=True)
    code_text = est.port(to_json=False)

    # Both JSON and non-JSON mains compile with zero warnings:
    for suffix, code in (('json', code_json), ('text', code_text)):
        src = tmp_path / f'bc_{optimization}_{suffix}.rs'
        binp = tmp_path / f'bc_{optimization}_{suffix}'
        src.write_text(code, encoding='utf-8')
        _compile_rust_strict(src, binp)

    preds, probas = _run_batch_and_strict_compile(
        code_json, X_te, tmp_path, f'bc_eval_{optimization}'
    )
    teacher_preds = clf.predict(X_te)
    agreement = float(np.mean(preds == teacher_preds))

    min_fid = 0.96 if optimization in ('early_exit', 'prune') else 0.93
    assert agreement >= min_fid, (
        f'{optimization} agreement on breast_cancer {agreement:.4f} < {min_fid}'
    )
    assert np.all(probas >= -1e-9) and np.all(probas <= 1.0 + 1e-9)
    assert np.allclose(probas.sum(axis=1), 1.0, atol=1e-4)


@pytest.mark.parametrize('optimization', APPROX_MODES)
def test_rust_approximate_and_distilled_digits(tmp_path: Path, optimization: str):
    """Verify all approximate/distilled Rust modes on held-out 64D 10-class digits split."""
    from sklearn.model_selection import train_test_split

    digits = load_digits()
    X_tr, X_te, y_tr, _ = train_test_split(
        digits.data, digits.target, test_size=0.2, stratify=digits.target, random_state=42
    )
    clf = RandomForestClassifier(n_estimators=50, random_state=42).fit(X_tr, y_tr)

    est = Estimator(
        clf,
        language='rust',
        template='attached',
        optimization=optimization,
        calibration_data=X_tr,
        target_fidelity=0.95 if optimization != 'early_exit' else 0.99,
    )
    code = est.port(to_json=True)
    if optimization == 'distill_auto':
        # On 64D 10-class digits, single tree cannot hit 95% fidelity -> picks Oblivious Trees
        assert 'distill_oblivious' in code

    preds, probas = _run_batch_and_strict_compile(
        code, X_te, tmp_path, f'digits_eval_{optimization}'
    )
    teacher_preds = clf.predict(X_te)
    agreement = float(np.mean(preds == teacher_preds))

    min_fids = {
        'early_exit': 0.96,
        'prune': 0.93,
        'distill_auto': 0.93,
        'distill_oblivious': 0.92,
        'distill_mlp': 0.92,
        'distill_tree': 0.84,
    }
    assert agreement >= min_fids[optimization], (
        f'{optimization} agreement on digits {agreement:.4f} < {min_fids[optimization]}'
    )
    assert np.all(probas >= -1e-9) and np.all(probas <= 1.0 + 1e-9)
    assert np.allclose(probas.sum(axis=1), 1.0, atol=1e-4)


def test_rust_distill_auto_picks_single_tree_on_iris(tmp_path: Path):
    """On simple datasets like iris, distill_auto should select Born-Again Single Tree."""
    from sklearn.model_selection import train_test_split

    iris = load_iris()
    X_tr, X_te, y_tr, _ = train_test_split(
        iris.data, iris.target, test_size=0.3, stratify=iris.target, random_state=42
    )
    clf = RandomForestClassifier(n_estimators=30, random_state=42).fit(X_tr, y_tr)
    code = Estimator(
        clf,
        language='rust',
        template='attached',
        optimization='distill_auto',
        calibration_data=X_tr,
        target_fidelity=0.97,
    ).port(to_json=True)
    assert 'distill_tree' in code
    preds, _ = _run_batch_and_strict_compile(code, X_te, tmp_path, 'iris_auto_tree')
    assert float(np.mean(preds == clf.predict(X_te))) >= 0.95


def test_rust_distill_auto_adaptive_oblivious_sizing(tmp_path: Path):
    """Verify distill_auto adaptively varies oblivious n_trees with target_fidelity and honors explicit n_trees."""
    import re
    from sklearn.model_selection import train_test_split

    digits = load_digits()
    X_tr, X_te, y_tr, _ = train_test_split(
        digits.data, digits.target, test_size=0.25, stratify=digits.target, random_state=42
    )
    clf = RandomForestClassifier(n_estimators=50, random_state=42).fit(X_tr, y_tr)

    code_lo = Estimator(
        clf,
        language='rust',
        template='attached',
        optimization='distill_auto',
        calibration_data=X_tr,
        target_fidelity=0.94,
        optimization_kwargs={'n_samples': 6000, 'max_trees': 40},
    ).port(to_json=True)
    code_hi = Estimator(
        clf,
        language='rust',
        template='attached',
        optimization='distill_auto',
        calibration_data=X_tr,
        target_fidelity=0.97,
        optimization_kwargs={'n_samples': 6000, 'max_trees': 40},
    ).port(to_json=True)

    m_lo = re.search(r'const N_TREES: usize = (\d+);', code_lo)
    m_hi = re.search(r'const N_TREES: usize = (\d+);', code_hi)
    assert m_lo is not None and m_hi is not None
    t_lo, t_hi = int(m_lo.group(1)), int(m_hi.group(1))
    assert t_lo % 4 == 0 and t_hi % 4 == 0
    assert 8 <= t_lo < t_hi <= 40

    # Explicit n_trees override must be respected:
    code_pinned = Estimator(
        clf,
        language='rust',
        template='attached',
        optimization='distill_auto',
        calibration_data=X_tr,
        target_fidelity=0.97,
        optimization_kwargs={'n_trees': 12, 'n_samples': 4000},
    ).port(to_json=True)
    assert 'const N_TREES: usize = 12;' in code_pinned

    preds_hi, _ = _run_batch_and_strict_compile(code_hi, X_te, tmp_path, 'digits_auto_hi')
    assert float(np.mean(preds_hi == clf.predict(X_te))) >= 0.93


def test_rust_optimization_error_handling_and_module_helpers(tmp_path: Path):
    """Validate error messages for invalid options and verify module-level helper API."""
    from sklearn.svm import SVC

    from sklearn_porter import exceptions as exception
    from sklearn_porter import port as porter_port

    iris = load_iris()
    clf = RandomForestClassifier(n_estimators=10, random_state=0).fit(
        iris.data, iris.target
    )

    # Invalid optimization name
    with pytest.raises(ValueError, match='Invalid Rust optimization'):
        Estimator(clf, language='rust', template='attached', optimization='magic').port()

    # Approximate mode without calibration_data
    with pytest.raises(ValueError, match='calibration_data'):
        Estimator(
            clf, language='rust', template='attached', optimization='distill_auto'
        ).port()

    # Bad calibration_data shape
    with pytest.raises(ValueError, match='shape'):
        Estimator(
            clf,
            language='rust',
            template='attached',
            optimization='distill_tree',
            calibration_data=np.zeros((10, 2)),
        ).port()

    # Approximate mode with template='exported'
    with pytest.raises(ValueError, match='exported'):
        Estimator(
            clf,
            language='rust',
            template='exported',
            optimization='prune',
            calibration_data=iris.data,
        ).port()

    # Optimization passed for non-Rust language
    with pytest.raises(exception.NotSupportedYetError):
        Estimator(
            clf, language='c', template='combined', optimization='quickscorer'
        ).port()

    # Optimization passed for unsupported estimator
    svc = SVC(kernel='rbf').fit(iris.data, iris.target)
    with pytest.raises(exception.NotSupportedYetError):
        Estimator(svc, language='c', template='combined', optimization='exact').port()

    # Module-level port() forwards optimization cleanly
    code = porter_port(
        clf, language='rust', template='attached', optimization='eytzinger'
    )
    assert 'Hot-Root Eytzinger' in code

    # Explicit quickscorer/eytzinger must reject template='exported'
    for exact_opt in ('quickscorer', 'eytzinger'):
        with pytest.raises(ValueError, match='exported'):
            Estimator(
                clf, language='rust', template='exported', optimization=exact_opt
            ).port()


@pytest.mark.parametrize('label_map', [
    {0: 10, 1: 20, 2: 30},
    {0: 'setosa', 1: 'versicolor', 2: 'virginica'},
])
def test_rust_distill_auto_non_zero_based_and_string_labels(tmp_path: Path, label_map):
    """Regression test: distill_auto handles non-zero-based and string teacher labels."""
    from sklearn.model_selection import train_test_split

    digits = load_digits()
    mask = digits.target < 3
    X_all = digits.data[mask]
    y_idx = digits.target[mask]
    y_lbl = np.array([label_map[int(v)] for v in y_idx])

    X_tr, X_te, y_tr, y_te_lbl = train_test_split(
        X_all, y_lbl, test_size=0.3, random_state=0, stratify=y_idx
    )
    clf = RandomForestClassifier(n_estimators=25, max_depth=8, random_state=0).fit(
        X_tr, y_tr
    )
    # High target_fidelity forces Tier 2 adaptive oblivious sizing on 64-feature data
    code = Estimator(
        clf,
        language='rust',
        template='attached',
        optimization='distill_auto',
        calibration_data=X_tr,
        target_fidelity=0.99,
        optimization_kwargs={'n_samples': 3000, 'max_trees': 24},
    ).port(to_json=True)
    preds, _ = _run_batch_and_strict_compile(
        code, X_te, tmp_path, f'distill_auto_lbl_{type(next(iter(label_map.values()))).__name__}'
    )
    expected_idx = np.argmax(clf.predict_proba(X_te), axis=1)
    assert float(np.mean(preds == expected_idx)) >= 0.90


@pytest.mark.parametrize('template', ['attached', 'combined', 'exported'])
def test_rust_decision_tree_classifier_all_templates(tmp_path: Path, template: str):
    """Verify DecisionTreeClassifier supports Rust attached/combined/exported with zero warnings."""
    from sklearn.tree import DecisionTreeClassifier as SklearnDT

    iris = load_iris()
    dt = SklearnDT(max_depth=4, random_state=42).fit(iris.data, iris.target)
    est = Estimator(dt, language='rust', template=template)

    ported = est.port(to_json=True)
    rs_code = ported[0] if isinstance(ported, tuple) else ported
    src_path = tmp_path / f'dt_{template}.rs'
    bin_path = tmp_path / f'dt_{template}'
    src_path.write_text(rs_code, encoding='utf-8')
    _compile_rust_strict(src_path, bin_path)

    X_sub = iris.data[::5]
    y_rs, p_rs = est.make(X_sub, n_jobs=1, directory=tmp_path, delete_created_files=True)
    assert np.array_equal(y_rs, dt.predict(X_sub))
    assert float(np.max(np.abs(p_rs - dt.predict_proba(X_sub)))) < 1e-12


@pytest.mark.parametrize('template', ['attached', 'combined', 'exported'])
def test_rust_compiled_single_badag_bridge(tmp_path: Path, template: str):
    """End-to-end bridge: RandomForestClassifier compiled to single BaDAG exported to Rust."""
    iris = load_iris()
    rf = RandomForestClassifier(n_estimators=5, max_depth=2, random_state=42).fit(
        iris.data, iris.target
    )

    # Verify unified calibration_data / target_fidelity forwarding with compile_mode
    eps = 0.02
    est = Estimator(
        rf,
        language='rust',
        template=template,
        compile_mode='exact',
        calibration_data=iris.data,
        compile_options=dict(preserve_proba=True, proba_eps=eps, time_limit_s=10.0),
    )
    assert est.compilation_report is not None
    assert est.compilation_report.certified is True
    assert est.can('rust', template, 'predict')
    assert est.can('rust', template, 'predict_proba')

    ported = est.port(to_json=True)
    rs_code = ported[0] if isinstance(ported, tuple) else ported
    src_path = tmp_path / f'badag_{template}.rs'
    bin_path = tmp_path / f'badag_{template}'
    src_path.write_text(rs_code, encoding='utf-8')
    _compile_rust_strict(src_path, bin_path)

    X_sub = iris.data[::6]
    y_rs, p_rs = est.make(X_sub, n_jobs=1, directory=tmp_path, delete_created_files=True)
    assert np.array_equal(y_rs, rf.predict(X_sub))
    assert float(np.max(np.abs(p_rs - rf.predict_proba(X_sub)))) <= eps + 1e-3


@pytest.mark.parametrize('template', ['attached', 'combined', 'exported'])
def test_rust_compiled_factored_kdag_bridge(tmp_path: Path, template: str):
    """End-to-end bridge: FactoredEnsembleDAG (shared DAG nodes) exported to Rust across all templates."""
    from sklearn.model_selection import train_test_split

    bc = load_breast_cancer()
    X_tr, X_te, y_tr, _ = train_test_split(
        bc.data, bc.target, test_size=0.25, random_state=42, stratify=bc.target
    )
    rf = RandomForestClassifier(n_estimators=40, max_depth=6, random_state=42).fit(
        X_tr, y_tr
    )

    est = Estimator(
        rf,
        language='rust',
        template=template,
        compile_mode='auto',
        calibration_data=X_tr,
        target_fidelity=0.9999,  # force Tier 3 Factored K-BaDAG / pruned forest
        compile_options=dict(preserve_proba=True, max_trees=10, k_clusters=3, time_limit_s=10.0),
    )
    assert est.compilation_report is not None
    assert est.compilation_report.compiled_total_nodes < est.compilation_report.original_total_nodes

    ported = est.port(to_json=True)
    rs_code = ported[0] if isinstance(ported, tuple) else ported
    src_path = tmp_path / f'kdag_{template}.rs'
    bin_path = tmp_path / f'kdag_{template}'
    src_path.write_text(rs_code, encoding='utf-8')
    _compile_rust_strict(src_path, bin_path)

    X_sub = X_te[:20]
    y_rs, p_rs = est.make(X_sub, n_jobs=1, directory=tmp_path, delete_created_files=True)
    assert float(np.mean(y_rs == rf.predict(X_sub))) >= 0.90
    assert float(np.mean(np.abs(p_rs - rf.predict_proba(X_sub)))) <= 0.08


def test_rust_dag_guards_and_unified_options(tmp_path: Path):
    """Verify DAG guards on QuickScorer/Eytzinger, compile_mode+optimization guards, and cross-language calibration_data."""
    from sklearn_porter.compiler import CompiledTreeDAG, FactoredEnsembleDAG
    from sklearn_porter.estimator.RandomForestClassifier.rust_opt.exact import (
        _has_shared_nodes,
        can_use_eytzinger,
        can_use_quickscorer,
    )

    # Construct a minimal shared-node diamond DAG (root 0 -> 1, 2; both 1 and 2 -> shared leaf 3)
    diamond = dict(
        lefts=[1, 3, 3, -1, -1],
        rights=[2, 4, 4, -1, -1],
        thresholds=[0.5, 0.2, 0.8, -2.0, -2.0],
        indices=[0, 1, 1, -2, -2],
        classes=[[0, 0], [0, 0], [0, 0], [10, 0], [0, 10]],
    )
    assert _has_shared_nodes([diamond]) is True
    ok_qs, reason_qs = can_use_quickscorer([diamond], n_classes=2)
    assert not ok_qs and 'DAG' in reason_qs
    ok_ey, reason_ey = can_use_eytzinger([diamond], n_features=2, n_classes=2)
    assert not ok_ey and 'DAG' in reason_ey

    # Verify diamond DAG compiles and executes cleanly in RF Rust attached/combined/exported
    iris = load_iris()
    rf_small = RandomForestClassifier(n_estimators=5, max_depth=2, random_state=42).fit(
        iris.data, iris.target
    )
    dag_ir = CompiledTreeDAG(
        lefts=np.array(diamond['lefts'], dtype=np.int32),
        rights=np.array(diamond['rights'], dtype=np.int32),
        features=np.array(diamond['indices'], dtype=np.int32),
        thresholds=np.array(diamond['thresholds'], dtype=np.float32),
        classes=np.array([[0, 0], [0, 0], [0, 0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float64),
        pred_classes=np.array([-1, -1, -1, 0, 1], dtype=np.int32),
        n_features=2,
        n_classes=2,
        is_dag=True,
    )
    fdag = FactoredEnsembleDAG(models=[dag_ir, dag_ir], n_classes=2)
    from sklearn_porter.estimator.RandomForestClassifier import (
        RandomForestClassifier as PorterRF,
    )
    porter_rf = PorterRF.from_compiled_forest(rf_small, fdag)
    for tpl in ('attached', 'combined', 'exported'):
        ported = porter_rf.port(
            language=enum.Language.RUST,
            template=enum.Template.convert(tpl),
            class_name='DiamondRF',
            converter=str,
            to_json=True,
        )
        rs_code = ported[0] if isinstance(ported, tuple) else ported
        src_p = tmp_path / f'diamond_{tpl}.rs'
        bin_p = tmp_path / f'diamond_{tpl}'
        src_p.write_text(rs_code, encoding='utf-8')
        _compile_rust_strict(src_p, bin_p)
        if tpl == 'exported':
            json_p = tmp_path / 'diamond.json'
            json_p.write_text(ported[1], encoding='utf-8')
            out = subprocess.check_output([str(bin_p), str(json_p), '0.1', '0.1'], text=True)
        else:
            out = subprocess.check_output([str(bin_p), '0.1', '0.1'], text=True)
        assert '"predict": 0' in out

    # Combining compile_mode with approximate optimization must raise ValueError
    with pytest.raises(ValueError, match='Cannot combine'):
        Estimator(
            rf_small,
            language='rust',
            template='attached',
            compile_mode='exact',
            optimization='prune',
            calibration_data=iris.data,
        ).port()

    # Exact/standard optimization is accepted as a safe no-op on a single compiled BaDAG
    code_noop = Estimator(
        rf_small,
        language='rust',
        template='attached',
        compile_mode='exact',
        optimization='exact',
        calibration_data=iris.data,
    ).port()
    assert 'pub struct RandomForestClassifier' in code_noop

    # Unified calibration_data / target_fidelity works with compile_mode on non-Rust languages (e.g. C)
    est_c = Estimator(
        rf_small,
        language='c',
        template='attached',
        compile_mode='auto',
        calibration_data=iris.data,
        target_fidelity=0.98,
    )
    assert est_c.compilation_report is not None
    assert 'int predict(' in est_c.port()


