import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
from joblib import dump
from sklearn.datasets import load_breast_cancer, load_digits, load_iris, make_classification
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

from sklearn_porter import Estimator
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
